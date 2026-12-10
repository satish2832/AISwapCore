using System.Diagnostics;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using OpenCvSharp;

namespace HyperSwapStudio.Application.Orchestration;

/// <summary>
/// Camera -> latest-frame queue -> [fast loop: detect/track, composite, publish] with [slow worker: HyperSwap inference].
/// In "smooth" mode (ReuseSwappedFace) the slow worker's newest swapped crop is re-projected onto each new frame using that frame's
/// fresh face alignment, so the output FPS is decoupled from the (CPU-bound) inference rate. Expressions refresh at the inference rate.
/// Otherwise every output frame waits for its own inference.
/// </summary>
public sealed class VideoPipeline : IVideoPipeline
{
    private const int MaxConsecutiveErrors = 10;
    private readonly ICameraService _camera;
    private readonly IFaceSwapEngine _engine;
    private readonly IPerformanceMonitor _perf;
    private readonly ISettingsService _settings;
    private readonly ILogger _log;
    private readonly object _stateGate = new();

    private CancellationTokenSource? _cts;
    private FrameQueue<VideoFrame>? _frames;
    private FrameQueue<SwapJob>? _jobs;
    private Task? _fastLoop, _slowLoop;
    private readonly CropStore _crops = new();
    private long _lastDropped;
    private long _frameCounter;
    private long _lastPublish;
    private PipelineState _state = PipelineState.Stopped;

    public VideoPipeline(ICameraService camera, IFaceSwapEngine engine, IPerformanceMonitor perf, ISettingsService settings, ILogger<VideoPipeline>? logger = null)
    {
        _camera = camera; _engine = engine; _perf = perf; _settings = settings;
        _log = (ILogger?)logger ?? NullLogger.Instance;
    }

    public PipelineState State => _state;
    public string? LastError { get; private set; }
    public bool EnableProcessing { get; set; } = true;
    public event Action<PipelineState, string?>? StateChanged;
    public event Action<VideoFrame>? RawFrameReady;
    public event Action<VideoFrame>? ProcessedFrameReady;

    private void SetState(PipelineState s, string? error = null)
    {
        _state = s; LastError = error;
        try { StateChanged?.Invoke(s, error); } catch (Exception ex) { _log.LogError(ex, "StateChanged handler failed"); }
    }

    public async Task StartAsync(CancellationToken ct = default)
    {
        lock (_stateGate)
        {
            if (_state is PipelineState.Running or PipelineState.Starting) return;
            _state = PipelineState.Starting;
        }
        SetState(PipelineState.Starting);
        _perf.Reset(); _lastDropped = 0; _frameCounter = 0; _lastPublish = 0;
        var cts = new CancellationTokenSource(); _cts = cts;
        if (EnableProcessing)
        {
            _frames = new FrameQueue<VideoFrame>(1);
            _jobs = new FrameQueue<SwapJob>(1);
            _fastLoop = Task.Factory.StartNew(() => FastLoop(cts.Token), cts.Token, TaskCreationOptions.LongRunning, TaskScheduler.Default).Unwrap();
            _slowLoop = Task.Factory.StartNew(() => SlowLoop(cts.Token), cts.Token, TaskCreationOptions.LongRunning, TaskScheduler.Default).Unwrap();
        }
        _camera.FrameCaptured += OnFrame;
        try
        {
            var s = _settings.Current;
            await _camera.StartAsync(new CameraSettings(s.CameraIndex, s.InputWidth, s.InputHeight, s.InputFps, s.CameraFilePath), ct).ConfigureAwait(false);
            SetState(PipelineState.Running);
        }
        catch (Exception ex)
        {
            _camera.FrameCaptured -= OnFrame;
            await TearDownAsync().ConfigureAwait(false);
            SetState(PipelineState.Faulted, ex.Message);
            throw;
        }
    }

    private void OnFrame(VideoFrame frame)
    {
        _perf.RecordCapture();
        Raise(RawFrameReady, frame);
        var q = _frames;
        if (q is null) return;
        q.Offer(frame.Retain());
        var dropped = q.Dropped;
        if (dropped > _lastDropped) { _perf.RecordDropped((int)(dropped - _lastDropped)); _lastDropped = dropped; }
    }

    /// <summary>Gives every subscriber its own reference so each can Dispose independently.</summary>
    private static void Raise(Action<VideoFrame>? ev, VideoFrame frame)
    {
        if (ev is null) return;
        foreach (var d in ev.GetInvocationList()) ((Action<VideoFrame>)d)(frame.Retain());
    }

    private async Task FastLoop(CancellationToken ct)
    {
        int errors = 0;
        var queue = _frames!;
        try
        {
            while (!ct.IsCancellationRequested)
            {
                using var frame = await queue.TakeAsync(ct).ConfigureAwait(false);
                if (frame is null) break;
                try { var t0 = Stopwatch.GetTimestamp(); ProcessOne(frame, ct); errors = 0; _perf.RecordFrameProcessing((Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency); }
                catch (OperationCanceledException) { throw; }
                catch (Exception ex)
                {
                    _log.LogError(ex, "Frame processing failed");
                    if (++errors >= MaxConsecutiveErrors) { Fault($"Processing stopped after {errors} consecutive errors: {ex.Message}"); return; }
                }
            }
        }
        catch (OperationCanceledException) { }
    }

    private void ProcessOne(VideoFrame frame, CancellationToken ct)
    {
        var s = _settings.Current;
        using var work = PrepareWork(frame.Image, EngineOptionsFactory.ProcessingWidth(s));
        bool detect = _frameCounter++ % Math.Max(1, s.DetectionInterval) == 0 || _engine.NeedsDetection;

        if (s.ReuseSwappedFace)
        {
            var faces = _engine.DetectFaces(work, detect);
            bool live = s.LiveMouth && _engine.ExpressionAvailable && faces.Any(f => f.Landmarks68 is not null);
            using var original = faces.Count > 0 ? work.Clone() : null; // untouched current frame: source of the live mouth, and the snapshot for the swap worker
            if (faces.Count > 0) _jobs!.Offer(new SwapJob(original!.Clone(), faces));
            foreach (var face in faces)
            {
                using var crop = _crops.Acquire(face.TrackId, allowFallback: s.FaceSelection != FaceSelectionMode.All);
                if (crop is not null)
                {
                    _engine.Composite(work, crop.Value, face);
                    if (live) _engine.ApplyLiveMouth(work, original!, crop.Value, face);
                    _perf.RecordSwapAge((Stopwatch.GetTimestamp() - crop.Value.CreatedTimestamp) * 1000.0 / Stopwatch.Frequency);
                }
                else FrameFormatter.Pixelate(work, face.Box); // never show an unswapped face while the first inference is pending
                if (face.Mouth is { } mouth) _perf.RecordMouthOpen(mouth.Open);
            }
            _crops.Prune(TimeSpan.FromSeconds(3));
        }
        else
        {
            var faces = _engine.DetectFaces(work, true);
            using var pristine = faces.Count > 1 ? work.Clone() : null;
            foreach (var face in faces)
            {
                ct.ThrowIfCancellationRequested();
                using var crop = _engine.SwapFace(pristine ?? work, face);
                _perf.RecordInference(crop.InferenceMs);
                _engine.Composite(work, crop, face);
                if (face.Mouth is { } mouth) _perf.RecordMouthOpen(mouth.Open);
            }
        }
        Publish(work, frame, s);
    }

    private static Mat PrepareWork(Mat src, int maxWidth)
    {
        if (src.Width <= maxWidth) return src.Clone();
        var dst = new Mat();
        Cv2.Resize(src, dst, new Size(maxWidth, (int)Math.Round(src.Height * (double)maxWidth / src.Width)), 0, 0, InterpolationFlags.Area);
        return dst;
    }

    private void Publish(Mat work, VideoFrame source, AppSettings s)
    {
        long now = Stopwatch.GetTimestamp();
        long minInterval = Stopwatch.Frequency / Math.Max(1, s.OutputFps);
        if (_lastPublish != 0 && now - _lastPublish < minInterval) return;
        _lastPublish = now;
        using var output = new VideoFrame(FrameFormatter.Fit(work, s.OutputWidth, s.OutputHeight, s.MirrorOutput), source.Id, source.CaptureTimestamp);
        Raise(ProcessedFrameReady, output);
        _perf.RecordOutput(source.CaptureTimestamp);
    }

    private async Task SlowLoop(CancellationToken ct)
    {
        var queue = _jobs!;
        int errors = 0;
        try
        {
            while (!ct.IsCancellationRequested)
            {
                using var job = await queue.TakeAsync(ct).ConfigureAwait(false);
                if (job is null) break;
                if (!_settings.Current.ReuseSwappedFace) continue;
                foreach (var face in job.Faces)
                {
                    try
                    {
                        var crop = _engine.SwapFace(job.Frame, face);
                        _perf.RecordInference(crop.InferenceMs);
                        _crops.Set(face.TrackId, crop);
                        errors = 0;
                    }
                    catch (OperationCanceledException) { throw; }
                    catch (Exception ex)
                    {
                        _log.LogError(ex, "Swap inference failed");
                        if (++errors >= MaxConsecutiveErrors) { Fault($"Inference stopped after {errors} consecutive errors: {ex.Message}"); return; }
                    }
                }
            }
        }
        catch (OperationCanceledException) { }
    }

    private void Fault(string message)
    {
        _log.LogError("Pipeline fault: {Message}", message);
        SetState(PipelineState.Faulted, message);
        _ = Task.Run(StopAsync);
    }

    public async Task StopAsync()
    {
        lock (_stateGate)
        {
            if (_state == PipelineState.Stopped || _state == PipelineState.Stopping) return;
        }
        var faulted = _state == PipelineState.Faulted ? LastError : null;
        if (faulted is null) SetState(PipelineState.Stopping);
        _camera.FrameCaptured -= OnFrame;
        await _camera.StopAsync().ConfigureAwait(false);
        await TearDownAsync().ConfigureAwait(false);
        if (faulted is not null) { _state = PipelineState.Faulted; StateChanged?.Invoke(PipelineState.Faulted, faulted); }
        else SetState(PipelineState.Stopped);
    }

    private async Task TearDownAsync()
    {
        var cts = _cts; _cts = null;
        cts?.Cancel();
        _frames?.Complete(); _jobs?.Complete();
        var tasks = new[] { _fastLoop, _slowLoop }.Where(t => t is not null).Select(t => t!).ToArray();
        try { await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(10)).ConfigureAwait(false); }
        catch (Exception ex) when (ex is TimeoutException or OperationCanceledException) { _log.LogWarning("Pipeline loops did not finish promptly: {Type}", ex.GetType().Name); }
        catch (Exception ex) { _log.LogError(ex, "Pipeline loop ended with an error"); }
        _fastLoop = _slowLoop = null;
        _frames?.Dispose(); _jobs?.Dispose(); _frames = null; _jobs = null;
        _crops.Clear();
        cts?.Dispose();
    }

    public async ValueTask DisposeAsync() => await StopAsync().ConfigureAwait(false);

    // ---- helpers --------------------------------------------------------------------------------------------------------------

    private sealed class SwapJob : IDisposable
    {
        public Mat Frame { get; }
        public IReadOnlyList<TrackedFace> Faces { get; }
        public SwapJob(Mat frame, IReadOnlyList<TrackedFace> faces) { Frame = frame; Faces = faces; }
        public void Dispose() => Frame.Dispose();
    }

    /// <summary>Reference-counted swapped crop shared between the slow worker (producer) and the fast loop (consumer).</summary>
    private sealed class CropStore
    {
        public sealed class Entry { public SwappedCrop Crop = null!; public int Refs = 1; public long Touched; }
        public sealed class Lease : IDisposable
        {
            private readonly Entry _e; private readonly CropStore _owner;
            public Lease(Entry e, CropStore owner) { _e = e; _owner = owner; }
            public SwappedCrop Value => _e.Crop;
            public void Dispose() => _owner.Release(_e);
        }

        private readonly object _gate = new();
        private readonly Dictionary<int, Entry> _map = new();

        public void Set(int trackId, SwappedCrop crop)
        {
            Entry? old;
            lock (_gate) { _map.TryGetValue(trackId, out old); _map[trackId] = new Entry { Crop = crop, Touched = Stopwatch.GetTimestamp() }; }
            if (old is not null) Release(old);
        }

        public Lease? Acquire(int trackId, bool allowFallback = false)
        {
            lock (_gate)
            {
                if (!_map.TryGetValue(trackId, out var e))
                {
                    // Avoid flashing a pixelated block during brief track-ID re-acquisition in single-face mode if a recent swap already exists.
                    if (!allowFallback || _map.Count == 0) return null;
                    long cutoff = Stopwatch.GetTimestamp() - (long)(1.5 * Stopwatch.Frequency);
                    e = _map.Values.OrderByDescending(v => v.Crop.CreatedTimestamp).FirstOrDefault(v => v.Crop.CreatedTimestamp >= cutoff);
                    if (e is null) return null;
                }
                e.Refs++; e.Touched = Stopwatch.GetTimestamp();
                return new Lease(e, this);
            }
        }

        public void Prune(TimeSpan maxIdle)
        {
            var cutoff = Stopwatch.GetTimestamp() - (long)(maxIdle.TotalSeconds * Stopwatch.Frequency);
            List<Entry> stale = new();
            lock (_gate)
                foreach (var kv in _map.Where(k => k.Value.Touched < cutoff).ToList()) { stale.Add(kv.Value); _map.Remove(kv.Key); }
            foreach (var e in stale) Release(e);
        }

        public void Clear()
        {
            List<Entry> all;
            lock (_gate) { all = _map.Values.ToList(); _map.Clear(); }
            foreach (var e in all) Release(e);
        }

        private void Release(Entry e) { if (Interlocked.Decrement(ref e.Refs) == 0) e.Crop.Dispose(); }
    }
}




