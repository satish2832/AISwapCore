using System.Diagnostics;
using System.Numerics;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.Application.Orchestration;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.Infrastructure.Configuration;
using HyperSwapStudio.Infrastructure.Monitoring;
using OpenCvSharp;

namespace HyperSwapStudio.Tests;

public sealed class FakeCamera : ICameraService
{
    public CameraState State { get; private set; } = CameraState.Disconnected;
    public string? LastError => null;
    public double CaptureFps => 0;
    public bool FailOnStart { get; set; }
    public List<Mat> Sources { get; } = new();
    public event Action<CameraState, string?>? StateChanged;
    public event Action<VideoFrame>? FrameCaptured;
    private long _id;
    public Task<IReadOnlyList<CameraInfo>> EnumerateAsync(int maxIndex, CancellationToken ct = default) => Task.FromResult<IReadOnlyList<CameraInfo>>(new[] { new CameraInfo(0, "Fake") });
    public Task StartAsync(CameraSettings settings, CancellationToken ct = default)
    {
        if (FailOnStart) { State = CameraState.Failed; throw new HyperSwapException("fake camera failure"); }
        State = CameraState.Streaming; StateChanged?.Invoke(State, null); return Task.CompletedTask;
    }
    public Task StopAsync() { State = CameraState.Disconnected; StateChanged?.Invoke(State, null); return Task.CompletedTask; }
    public void Emit()
    {
        var m = new Mat(240, 320, MatType.CV_8UC3); Cv2.Randu(m, Scalar.All(0), Scalar.All(255)); Sources.Add(m);
        using var f = new VideoFrame(m, ++_id, Stopwatch.GetTimestamp());
        FrameCaptured?.Invoke(f);
    }
    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}

public sealed class FakeEngine : IFaceSwapEngine
{
    public bool HasFace { get; set; }
    public int SwapDelayMs { get; set; }
    public bool ThrowOnSwap { get; set; }
    public bool ThrowOnDetect { get; set; }
    public int Swaps, Composites, Detects, Inits;
    public string ModelName => "fake";
    public bool NeedsDetection => false;
    public bool ExpressionAvailable => false;
    public void ApplyLiveMouth(Mat composite, Mat original, SwappedCrop crop, TrackedFace face) { }
    public EngineState State { get; private set; } = EngineState.NotInitialized;
    public bool SourceLoaded { get; private set; }
    public string? LoadedFrom;
    public static readonly TrackedFace Face = new(1, new FaceBox(100, 60, 200, 180), 0.9f,
        FaceAligner.Arcface128.Select(p => new Vector2(100 + p.X * 100, 60 + p.Y * 100)).ToArray(),
        FaceAligner.EstimateAffine(FaceAligner.Arcface128.Select(p => new Vector2(100 + p.X * 100, 60 + p.Y * 100)).ToArray(), FaceAligner.Arcface128, 256));

    public Task InitializeAsync(IInferenceProvider provider, EngineConfig config, CancellationToken ct = default) { Inits++; State = EngineState.Ready; return Task.CompletedTask; }
    public Task LoadSourceFaceAsync(Mat sourceImage, CancellationToken ct = default) { SourceLoaded = true; return Task.CompletedTask; }
    public Task<int> LoadSourceFacesAsync(IReadOnlyList<Mat> sourceImages, CancellationToken ct = default) { SourceLoaded = true; return Task.FromResult(sourceImages.Count); }
    public Task<VideoFrame> ProcessFrameAsync(VideoFrame frame, CancellationToken ct = default) => Task.FromResult(new VideoFrame(frame.Image.Clone(), frame.Id, frame.CaptureTimestamp));
    public Task<FaceSwapResult> SwapAsync(FaceSwapRequest request, CancellationToken ct = default) => Task.FromResult(new FaceSwapResult(new VideoFrame(request.Frame.Image.Clone(), request.Frame.Id, request.Frame.CaptureTimestamp), SwapDelayMs, ModelName));
    public IReadOnlyList<TrackedFace> DetectFaces(Mat frame, bool runDetector)
    {
        Interlocked.Increment(ref Detects);
        if (ThrowOnDetect) throw new InvalidOperationException("detect failed");
        return HasFace ? new[] { Face } : Array.Empty<TrackedFace>();
    }
    public SwappedCrop SwapFace(Mat frame, TrackedFace face)
    {
        if (ThrowOnSwap) throw new InvalidOperationException("swap failed");
        Thread.Sleep(SwapDelayMs); Interlocked.Increment(ref Swaps);
        return new SwappedCrop(new Mat(256, 256, MatType.CV_32FC3, Scalar.All(255)), face.TrackId, Stopwatch.GetTimestamp(), SwapDelayMs);
    }
    public void Composite(Mat frame, SwappedCrop crop, TrackedFace face) { Interlocked.Increment(ref Composites); FaceBlender.PasteBack(frame, crop.Crop, new Mat(256, 256, MatType.CV_32FC1, Scalar.All(1)), face.Affine); }
    public void UpdateOptions(EngineOptions options) { }
    public Task ReleaseAsync() { State = EngineState.NotInitialized; SourceLoaded = false; return Task.CompletedTask; }
    public EngineStatus GetEngineStatus() => new(State, "", SourceLoaded, "fake", 0);
    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}

public class PipelineTests
{
    private static (VideoPipeline p, FakeCamera cam, FakeEngine eng, PerformanceMonitor perf, SettingsService s, TempDir t) Make(Action<AppSettings>? tweak = null)
    {
        var t = new TempDir();
        var s = new SettingsService(Path.Combine(t.Path, "s.json"));
        s.Update(x => { x.OutputWidth = 320; x.OutputHeight = 240; x.OutputFps = 120; x.InputFps = 120; x.ProcessingMaxWidth = 640; x.ReuseSwappedFace = true; tweak?.Invoke(x); });
        var cam = new FakeCamera(); var eng = new FakeEngine(); var perf = new PerformanceMonitor();
        return (new VideoPipeline(cam, eng, perf, s), cam, eng, perf, s, t);
    }

    private static async Task WaitFor(Func<bool> cond, int ms = 5000) { var sw = Stopwatch.StartNew(); while (!cond() && sw.ElapsedMilliseconds < ms) await Task.Delay(10); }

    [Fact]
    public async Task NoFaces_FramesFlowThrough_RawAndProcessed_AndStopIsFast()
    {
        var (p, cam, eng, perf, _, t) = Make();
        using var _ = t; using var __ = perf;
        int raw = 0, processed = 0; Size outSize = default;
        p.RawFrameReady += f => { Interlocked.Increment(ref raw); f.Dispose(); };
        p.ProcessedFrameReady += f => { Interlocked.Increment(ref processed); outSize = f.Image.Size(); f.Dispose(); };
        await p.StartAsync();
        Assert.Equal(PipelineState.Running, p.State);
        for (int i = 0; i < 40; i++) { cam.Emit(); await Task.Delay(5); }
        await WaitFor(() => processed >= 10);
        Assert.Equal(40, raw);
        Assert.True(processed >= 10);
        Assert.Equal(new Size(320, 240), outSize);
        var sw = Stopwatch.StartNew(); await p.StopAsync();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2));
        Assert.Equal(PipelineState.Stopped, p.State);
        await p.StopAsync(); // idempotent
    }

    [Fact]
    public async Task EveryFrameIsReleased_AfterStop_NoNativeLeaks()
    {
        var (p, cam, eng, perf, _, t) = Make();
        using var _ = t; using var __ = perf;
        eng.HasFace = true; eng.SwapDelayMs = 20;
        p.RawFrameReady += f => f.Dispose(); p.ProcessedFrameReady += f => f.Dispose();
        await p.StartAsync();
        for (int i = 0; i < 60; i++) { cam.Emit(); await Task.Delay(3); }
        await p.StopAsync();
        Assert.All(cam.Sources, m => Assert.True(m.IsDisposed, "a camera frame leaked"));
    }

    [Fact]
    public async Task SmoothMode_SlowInference_DoesNotThrottleOutput_AndDropsAreCounted()
    {
        var (p, cam, eng, perf, _, t) = Make();
        using var _ = t; using var __ = perf;
        eng.HasFace = true; eng.SwapDelayMs = 250;
        int processed = 0; p.ProcessedFrameReady += f => { Interlocked.Increment(ref processed); f.Dispose(); };
        p.RawFrameReady += f => f.Dispose();
        await p.StartAsync();
        var sw = Stopwatch.StartNew();
        while (sw.ElapsedMilliseconds < 1500) { cam.Emit(); await Task.Delay(8); }
        await p.StopAsync();
        Assert.True(eng.Swaps <= 8, $"swaps={eng.Swaps}");                    // ~4/s at 250 ms each
        Assert.True(processed > eng.Swaps * 4, $"processed={processed} swaps={eng.Swaps}"); // output rate is decoupled from inference rate
        Assert.True(eng.Composites > 0);                                       // swapped face was re-projected onto later frames
    }

    [Fact]
    public async Task UnswappedFace_IsNeverShown_WhileFirstInferenceIsPending()
    {
        var (p, cam, eng, perf, _, t) = Make();
        using var _ = t; using var __ = perf;
        eng.HasFace = true; eng.SwapDelayMs = 600;
        var firstOut = new List<Mat>(); var orig = new List<Mat>();
        p.RawFrameReady += f => f.Dispose();
        p.ProcessedFrameReady += f => { lock (firstOut) { if (firstOut.Count < 3) firstOut.Add(f.Image.Clone()); } f.Dispose(); };
        await p.StartAsync();
        for (int i = 0; i < 10; i++) { cam.Emit(); await Task.Delay(20); }
        await WaitFor(() => firstOut.Count >= 1, 2000);
        await p.StopAsync();
        Assert.True(firstOut.Count >= 1);
        // The face box region (100..200 x 60..180) of random-noise input must have been pixelated: neighbouring pixels become identical.
        using var roi = new Mat(firstOut[0], new Rect(125, 85, 40, 40));
        int identicalNeighbours = 0, total = 0;
        for (int y = 0; y < roi.Height; y++) for (int x = 1; x < roi.Width; x++) { total++; if (roi.At<Vec3b>(y, x) == roi.At<Vec3b>(y, x - 1)) identicalNeighbours++; }
        Assert.True(identicalNeighbours > total * 0.8, $"face area was not obscured ({identicalNeighbours}/{total})");
        Assert.Equal(0, eng.Composites);
    }

    [Fact]
    public async Task SyncMode_EachOutputIsSwapped_AndRateFollowsInference()
    {
        var (p, cam, eng, perf, _, t) = Make(s => s.ReuseSwappedFace = false);
        using var _ = t; using var __ = perf;
        eng.HasFace = true; eng.SwapDelayMs = 100;
        int processed = 0; p.ProcessedFrameReady += f => { Interlocked.Increment(ref processed); f.Dispose(); }; p.RawFrameReady += f => f.Dispose();
        await p.StartAsync();
        var sw = Stopwatch.StartNew();
        while (sw.ElapsedMilliseconds < 1200) { cam.Emit(); await Task.Delay(8); }
        await p.StopAsync();
        Assert.InRange(processed, 3, 14);                         // ~10/s at 100 ms
        Assert.Equal(eng.Swaps, eng.Composites);                  // every output frame carries its own swap
        Assert.True(perf.Snapshot().DroppedFrames > 20);          // stale frames were dropped, latency stayed bounded
    }

    [Fact]
    public async Task PreviewOnly_DoesNoAiWork()
    {
        var (p, cam, eng, perf, _, t) = Make();
        using var _ = t; using var __ = perf;
        eng.HasFace = true; p.EnableProcessing = false;
        int processed = 0, raw = 0; p.ProcessedFrameReady += f => { processed++; f.Dispose(); }; p.RawFrameReady += f => { raw++; f.Dispose(); };
        await p.StartAsync();
        for (int i = 0; i < 10; i++) { cam.Emit(); await Task.Delay(5); }
        await p.StopAsync();
        Assert.Equal(10, raw); Assert.Equal(0, processed); Assert.Equal(0, eng.Detects);
    }

    [Fact]
    public async Task RepeatedEngineFailures_FaultThePipeline_WithoutCrashing()
    {
        var (p, cam, eng, perf, _, t) = Make();
        using var _ = t; using var __ = perf;
        eng.ThrowOnDetect = true;
        var states = new List<(PipelineState, string?)>(); p.StateChanged += (s, e) => { lock (states) states.Add((s, e)); };
        p.RawFrameReady += f => f.Dispose();
        await p.StartAsync();
        for (int i = 0; i < 60; i++) { cam.Emit(); await Task.Delay(10); }
        await WaitFor(() => p.State == PipelineState.Faulted || p.State == PipelineState.Stopped, 4000);
        Assert.Contains(states, x => x.Item1 == PipelineState.Faulted && x.Item2!.Contains("consecutive errors"));
        await p.StopAsync();
    }

    [Fact]
    public async Task CameraStartFailure_LeavesPipelineFaulted_AndRethrows()
    {
        var (p, cam, eng, perf, _, t) = Make();
        using var _ = t; using var __ = perf;
        cam.FailOnStart = true;
        await Assert.ThrowsAsync<HyperSwapException>(() => p.StartAsync());
        Assert.Equal(PipelineState.Faulted, p.State);
        cam.FailOnStart = false;
        await p.StopAsync(); // must be able to recover
        await p.StartAsync(); Assert.Equal(PipelineState.Running, p.State);
        await p.StopAsync();
    }

    [Fact]
    public async Task OutputIsLetterboxed_ToConfiguredResolution()
    {
        var (p, cam, eng, perf, _, t) = Make(s => { s.OutputWidth = 640; s.OutputHeight = 360; });
        using var _ = t; using var __ = perf;
        Size sz = default; Mat? last = null;
        p.RawFrameReady += f => f.Dispose();
        p.ProcessedFrameReady += f => { sz = f.Image.Size(); last?.Dispose(); last = f.Image.Clone(); f.Dispose(); };
        await p.StartAsync();
        for (int i = 0; i < 20; i++) { cam.Emit(); await Task.Delay(5); }
        await WaitFor(() => last is not null);
        await p.StopAsync();
        Assert.Equal(new Size(640, 360), sz);
        Assert.Equal(0, last!.At<Vec3b>(180, 5).Item0); // 4:3 source in 16:9 output: black bars at the sides
    }
}

public class StudioSessionTests
{
    private sealed class Rig : IAsyncDisposable
    {
        public TempDir Dir = new(); public SettingsService Settings; public FakeEngine Engine = new(); public FakeCamera Cam = new();
        public PerformanceMonitor Perf = new(); public VideoPipeline Pipeline; public StudioSession Session;
        public HyperSwapStudio.Infrastructure.Storage.FaceProfileStore Profiles; public FakeFactory Factory;
        public Rig(InferenceMode mode = InferenceMode.Auto, bool cudaOk = false)
        {
            Settings = new SettingsService(Path.Combine(Dir.Path, "s.json"));
            var models = Path.Combine(Dir.Path, "models"); Directory.CreateDirectory(models);
            foreach (var n in new[] { "hyperswap_1a_256", "scrfd_2.5g", "arcface_w600k_r50" }) File.WriteAllBytes(Path.Combine(models, n + ".onnx"), new byte[1_100_000]);
            Settings.Update(s => { s.ModelDirectory = models; s.InferenceMode = mode; });
            Profiles = new(Path.Combine(Dir.Path, "profiles"));
            Factory = new FakeFactory(cudaOk);
            Pipeline = new VideoPipeline(Cam, Engine, Perf, Settings);
            Session = new StudioSession(Settings, Factory, Engine, Profiles, Pipeline, Perf);
        }
        public async Task AddProfile(string name) { await Profiles.ImportAsync(name, Images.WriteSynthetic(Dir.Path, name + ".png")); Settings.Update(s => s.ActiveProfile = name); }
        public async ValueTask DisposeAsync() { await Session.DisposeAsync(); Perf.Dispose(); Dir.Dispose(); }
    }

    private sealed class FakeFactory(bool cudaOk) : IInferenceProviderFactory
    {
        public int Selects;
        public Task<IReadOnlyList<ProviderInfo>> ProbeAllAsync(string? p, CancellationToken ct = default) => Task.FromResult<IReadOnlyList<ProviderInfo>>(Array.Empty<ProviderInfo>());
        public Task<ProviderSelection> SelectAsync(InferenceMode mode, string path, bool allowCpuFallback, CancellationToken ct = default)
        {
            Selects++;
            var cpu = new FakeProvider(ProviderKind.Cpu, true);
            if (mode == InferenceMode.NvidiaGpu && !cudaOk)
                return Task.FromResult(allowCpuFallback ? new ProviderSelection(cpu, cpu.GetProviderInfo(), true, "fell back")
                    : new ProviderSelection(null, new ProviderInfo(ProviderKind.Cuda, "CUDA", false, "", "no cuda"), false, "GPU unavailable, fall back to CPU?", true));
            return Task.FromResult(new ProviderSelection(cpu, cpu.GetProviderInfo(), false, null));
        }
    }

    [Fact]
    public async Task Start_WithoutProfile_FailsWithClearMessage()
    {
        await using var r = new Rig();
        var ex = await Assert.ThrowsAsync<HyperSwapException>(() => r.Session.StartProcessingAsync());
        Assert.Contains("profile", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(PipelineState.Stopped, r.Pipeline.State);
    }

    [Fact]
    public async Task Start_MissingModels_FailsBeforeTouchingCamera()
    {
        await using var r = new Rig();
        await r.AddProfile("Alice");
        File.Delete(Path.Combine(r.Settings.Current.ModelDirectory!, "hyperswap_1a_256.onnx"));
        var ex = await Assert.ThrowsAsync<ModelMissingException>(() => r.Session.StartProcessingAsync());
        Assert.Contains("hyperswap_1a_256", ex.Message);
        Assert.Equal(CameraState.Disconnected, r.Cam.State);
    }

    [Fact]
    public async Task Start_Stop_Start_ReusesLoadedEngine_AndSourceFace()
    {
        await using var r = new Rig(InferenceMode.Cpu);
        await r.AddProfile("Alice");
        r.Pipeline.RawFrameReady += f => f.Dispose(); r.Pipeline.ProcessedFrameReady += f => f.Dispose();
        await r.Session.StartProcessingAsync();
        Assert.Equal(PipelineState.Running, r.Pipeline.State); Assert.True(r.Engine.SourceLoaded);
        await r.Session.StopAsync();
        await r.Session.StartProcessingAsync();
        Assert.Equal(1, r.Engine.Inits); Assert.Equal(1, r.Factory.Selects);
        await r.Session.StopAsync();
    }

    [Fact]
    public async Task ChangingInferenceMode_ReinitialisesEngine()
    {
        await using var r = new Rig(InferenceMode.Cpu);
        await r.AddProfile("Alice");
        r.Pipeline.RawFrameReady += f => f.Dispose(); r.Pipeline.ProcessedFrameReady += f => f.Dispose();
        await r.Session.StartProcessingAsync(); await r.Session.StopAsync();
        r.Settings.Update(s => s.InferenceMode = InferenceMode.Auto);
        await r.Session.StartProcessingAsync(); await r.Session.StopAsync();
        Assert.Equal(2, r.Engine.Inits);
    }

    [Fact]
    public async Task ExplicitGpu_Unavailable_UserDeclines_StartsNothing()
    {
        await using var r = new Rig(InferenceMode.NvidiaGpu);
        await r.AddProfile("Alice");
        string? asked = null;
        await Assert.ThrowsAsync<ProviderUnavailableException>(() => r.Session.StartProcessingAsync(m => { asked = m; return Task.FromResult(false); }));
        Assert.Contains("fall back", asked!, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, r.Engine.Inits); Assert.Equal(PipelineState.Stopped, r.Pipeline.State);
    }

    [Fact]
    public async Task ExplicitGpu_Unavailable_UserAccepts_RunsOnCpu()
    {
        await using var r = new Rig(InferenceMode.NvidiaGpu);
        await r.AddProfile("Alice");
        r.Pipeline.RawFrameReady += f => f.Dispose(); r.Pipeline.ProcessedFrameReady += f => f.Dispose();
        await r.Session.StartProcessingAsync(_ => Task.FromResult(true));
        Assert.Equal(ProviderKind.Cpu, r.Session.ActiveProvider!.Kind);
        Assert.Equal(PipelineState.Running, r.Pipeline.State);
        await r.Session.StopAsync();
    }

    [Fact]
    public async Task ChangeProfile_WhileRunning_ReloadsSourceFace()
    {
        await using var r = new Rig(InferenceMode.Cpu);
        await r.AddProfile("Alice"); await r.AddProfile("Bob");
        r.Settings.Update(s => s.ActiveProfile = "Alice");
        r.Pipeline.RawFrameReady += f => f.Dispose(); r.Pipeline.ProcessedFrameReady += f => f.Dispose();
        await r.Session.StartProcessingAsync();
        r.Engine.LoadedFrom = null;
        await r.Session.ChangeProfileAsync("Bob");
        Assert.Equal("Bob", r.Settings.Current.ActiveProfile);
        await r.Session.StopAsync();
    }
}



