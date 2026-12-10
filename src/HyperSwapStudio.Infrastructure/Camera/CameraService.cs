using System.Diagnostics;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using OpenCvSharp;

namespace HyperSwapStudio.Infrastructure.Camera;

/// <summary>
/// OpenCvSharp capture on a dedicated thread, independent of AI inference. Recovers from camera loss by re-opening with back-off.
/// A video file can be used instead of a webcam (CameraSettings.FilePath) for testing; it loops at the requested FPS.
/// </summary>
public sealed class CameraService : ICameraService
{
    private const int FailedReadsBeforeRecovery = 20;
    private readonly ILogger _log;
    private readonly object _gate = new();
    private CancellationTokenSource? _cts;
    private Thread? _thread;
    private long _frameId;
    private double _fps;
    private CameraState _state = CameraState.Disconnected;

    public CameraService(ILogger<CameraService>? logger = null) { _log = (ILogger?)logger ?? NullLogger.Instance; }

    public CameraState State => _state;
    public string? LastError { get; private set; }
    public double CaptureFps => Volatile.Read(ref _fps);
    public event Action<CameraState, string?>? StateChanged;
    public event Action<VideoFrame>? FrameCaptured;

    private void SetState(CameraState s, string? error = null)
    {
        _state = s; LastError = error;
        try { StateChanged?.Invoke(s, error); } catch (Exception ex) { _log.LogError(ex, "StateChanged handler failed"); }
    }

    public Task<IReadOnlyList<CameraInfo>> EnumerateAsync(int maxIndex, CancellationToken ct = default) => Task.Run<IReadOnlyList<CameraInfo>>(() =>
    {
        var found = new List<CameraInfo>();
        for (int i = 0; i < maxIndex; i++)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                using var cap = new VideoCapture(i, VideoCaptureAPIs.DSHOW);
                if (cap.IsOpened()) found.Add(new CameraInfo(i, $"Camera {i}"));
            }
            catch (Exception ex) { _log.LogDebug(ex, "Probe of camera {Index} failed", i); }
        }
        return found;
    }, ct);

    public async Task StartAsync(CameraSettings settings, CancellationToken ct = default)
    {
        await StopAsync().ConfigureAwait(false);
        SetState(CameraState.Connecting);
        VideoCapture? cap;
        try { cap = await Task.Run(() => Open(settings), ct).ConfigureAwait(false); }
        catch (Exception ex) { SetState(CameraState.Failed, ex.Message); throw; }

        var cts = new CancellationTokenSource();
        lock (_gate)
        {
            _cts = cts;
            _thread = new Thread(() => CaptureLoop(cap, settings, cts.Token)) { IsBackground = true, Name = "HyperSwap.Capture", Priority = ThreadPriority.AboveNormal };
            _thread.Start();
        }
        SetState(CameraState.Streaming);
    }

    private VideoCapture Open(CameraSettings s)
    {
        VideoCapture cap = string.IsNullOrEmpty(s.FilePath) ? new VideoCapture(s.Index, VideoCaptureAPIs.DSHOW) : new VideoCapture(s.FilePath);
        if (!cap.IsOpened())
        {
            cap.Dispose();
            throw new HyperSwapException(string.IsNullOrEmpty(s.FilePath)
                ? $"Camera {s.Index} could not be opened. It may be disconnected, in use by another application, or blocked by Windows camera privacy settings."
                : $"Video file '{s.FilePath}' could not be opened.");
        }
        if (string.IsNullOrEmpty(s.FilePath))
        {
            cap.Set(VideoCaptureProperties.FrameWidth, s.Width);
            cap.Set(VideoCaptureProperties.FrameHeight, s.Height);
            cap.Set(VideoCaptureProperties.Fps, s.Fps);
            cap.Set(VideoCaptureProperties.BufferSize, 1); // small driver buffer keeps latency low where supported
        }
        return cap;
    }

    private void CaptureLoop(VideoCapture cap, CameraSettings settings, CancellationToken ct)
    {
        var capture = cap;
        int failures = 0;
        long last = Stopwatch.GetTimestamp();
        bool isFile = !string.IsNullOrEmpty(settings.FilePath);
        double frameInterval = 1000.0 / Math.Max(1, settings.Fps);
        var pace = Stopwatch.StartNew();
        try
        {
            while (!ct.IsCancellationRequested)
            {
                var mat = new Mat();
                bool ok;
                try { ok = capture.Read(mat) && !mat.Empty(); }
                catch (Exception ex) { _log.LogWarning(ex, "Camera read threw"); ok = false; }

                if (!ok)
                {
                    mat.Dispose();
                    if (isFile) { capture.Set(VideoCaptureProperties.PosFrames, 0); if (++failures > 5) { Fail("Video file cannot be read."); return; } continue; }
                    if (++failures < FailedReadsBeforeRecovery) { Thread.Sleep(10); continue; }
                    capture.Dispose();
                    capture = Recover(settings, ct);
                    if (capture is null) return;
                    failures = 0; continue;
                }
                failures = 0;
                if (isFile) { var wait = frameInterval - pace.Elapsed.TotalMilliseconds; if (wait > 1) Thread.Sleep((int)wait); pace.Restart(); }

                long now = Stopwatch.GetTimestamp();
                double inst = Stopwatch.Frequency / (double)Math.Max(1, now - last);
                last = now;
                Volatile.Write(ref _fps, _fps <= 0 ? inst : _fps * 0.9 + inst * 0.1);

                using var frame = new VideoFrame(mat, Interlocked.Increment(ref _frameId), now);
                try { FrameCaptured?.Invoke(frame); }
                catch (Exception ex) { _log.LogError(ex, "FrameCaptured handler failed"); }
            }
        }
        finally { capture?.Dispose(); }
    }

    private VideoCapture? Recover(CameraSettings settings, CancellationToken ct)
    {
        SetState(CameraState.Recovering, "Camera stopped delivering frames; trying to reconnect.");
        _log.LogWarning("Camera lost; entering recovery");
        int delay = 500;
        while (!ct.IsCancellationRequested)
        {
            try { var cap = Open(settings); SetState(CameraState.Streaming); _log.LogInformation("Camera recovered"); return cap; }
            catch (Exception ex) { _log.LogDebug(ex, "Recovery attempt failed"); }
            if (ct.WaitHandle.WaitOne(delay)) break;
            delay = Math.Min(delay * 2, 5000);
        }
        return null;
    }

    private void Fail(string message) { _log.LogError("Camera failed: {Message}", message); SetState(CameraState.Failed, message); }

    public Task StopAsync()
    {
        CancellationTokenSource? cts; Thread? thread;
        lock (_gate) { cts = _cts; thread = _thread; _cts = null; _thread = null; }
        if (cts is null) return Task.CompletedTask;
        cts.Cancel();
        return Task.Run(() =>
        {
            if (thread is not null && !thread.Join(5000)) _log.LogWarning("Capture thread did not stop within 5 s");
            cts.Dispose();
            Volatile.Write(ref _fps, 0);
            SetState(CameraState.Disconnected);
        });
    }

    public async ValueTask DisposeAsync() => await StopAsync().ConfigureAwait(false);
}
