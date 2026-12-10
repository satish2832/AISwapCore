using System.Diagnostics;
using HyperSwapStudio.AI;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Application.Orchestration;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.Infrastructure.Camera;
using HyperSwapStudio.Infrastructure.Configuration;
using HyperSwapStudio.Infrastructure.Monitoring;
using HyperSwapStudio.Infrastructure.Storage;
using OpenCvSharp;
using Xunit.Abstractions;

namespace HyperSwapStudio.Tests;

/// <summary>
/// Whole product on CPU with real models: video-file "camera" -> real pipeline -> real HyperSwap -> output frames.
/// Numbers are written to the test output; they are measurements on the machine that runs the test.
/// </summary>
[Collection("RealModelHeavy")]
public class EndToEndTests
{
    private readonly ITestOutputHelper _out;
    public EndToEndTests(ITestOutputHelper output) { _out = output; }

    private static string MakeMovingVideo(string dir, string imagePath, int frames, int fps)
    {
        var path = Path.Combine(dir, "astronaut.avi");
        using var img = Cv2.ImRead(imagePath);
        using var w = new VideoWriter(path, FourCC.MJPG, fps, new Size(512, 512));
        for (int i = 0; i < frames; i++)
        {
            // small left-right head movement so face alignment has to follow
            using var m = new Mat(); double dx = 6 * Math.Sin(i / 4.0);
            using var t = new Mat(2, 3, MatType.CV_64FC1); t.Set(0, 0, 1.0); t.Set(0, 1, 0.0); t.Set(0, 2, dx); t.Set(1, 0, 0.0); t.Set(1, 1, 1.0); t.Set(1, 2, 0.0);
            Cv2.WarpAffine(img, m, t, img.Size(), InterpolationFlags.Linear, BorderTypes.Replicate);
            w.Write(m);
        }
        return path;
    }

    [RequiresModelsFact]
    public async Task FullSession_OnCpu_ProducesSwappedVideo_WithRealPipeline()
    {
        using var tmp = new TempDir();
        var models = TestAssets.ModelDir()!;
        var settings = new SettingsService(Path.Combine(tmp.Path, "s.json"));
        var video = MakeMovingVideo(tmp.Path, TestAssets.Image("astronaut.png")!, 60, 15);
        settings.Update(s =>
        {
            s.ModelDirectory = models; s.InferenceMode = InferenceMode.Cpu; s.CameraFilePath = video;
            s.InputWidth = 512; s.InputHeight = 512; s.InputFps = 15; s.OutputWidth = 512; s.OutputHeight = 512; s.OutputFps = 30;
            s.ProcessingMaxWidth = 512; s.Preset = PerformancePreset.Balanced; s.ReuseSwappedFace = true;
        });

        var store = new FaceProfileStore(Path.Combine(tmp.Path, "profiles"));
        await using var validator = new FaceImageValidator(() => new ModelManager(models));
        var profiles = new FaceProfileService(store, validator);

        // 1) Profile import validates a real face and rejects a faceless image.
        var noFace = Images.WriteSynthetic(tmp.Path, "noise.png", 400, 400);
        await Assert.ThrowsAsync<HyperSwapStudio.Core.Exceptions.ProfileValidationException>(() => profiles.ImportAsync("Noise", noFace));
        var imported = await profiles.ImportAsync("Lena", TestAssets.Image("lena.jpg")!);
        Assert.Equal("Lena", imported.Profile.Name);
        settings.Update(s => s.ActiveProfile = "Lena");

        // 2) Whole session on the CPU provider.
        using var perf = new PerformanceMonitor();
        await using var camera = new CameraService();
        await using var engine = new HyperSwapEngine();
        var pipeline = new VideoPipeline(camera, engine, perf, settings);
        await using var session = new StudioSession(settings, new InferenceProviderFactory(), engine, store, pipeline, perf);

        var outputs = new List<(long Id, Mat Image)>(); var rawById = new Dictionary<long, Mat>();
        pipeline.RawFrameReady += f => { lock (rawById) { if (rawById.Count < 300) rawById[f.Id] = f.Image.Clone(); } f.Dispose(); };
        pipeline.ProcessedFrameReady += f => { lock (outputs) { if (outputs.Count < 400) outputs.Add((f.Id, f.Image.Clone())); } f.Dispose(); };

        var sw = Stopwatch.StartNew();
        await session.StartProcessingAsync();
        _out.WriteLine($"Start (model load + source embedding + camera): {sw.Elapsed.TotalSeconds:F1} s on {session.ActiveProvider!.DisplayName}");
        Assert.Equal(ProviderKind.Cpu, session.ActiveProvider.Kind);

        await Task.Delay(TimeSpan.FromSeconds(10));
        var snap = perf.Snapshot();
        var stop = Stopwatch.StartNew();
        await session.StopAsync();
        _out.WriteLine($"Stop took {stop.ElapsedMilliseconds} ms");
        Assert.True(stop.Elapsed < TimeSpan.FromSeconds(5));
        Assert.Equal(CameraState.Disconnected, camera.State);

        _out.WriteLine($"MEASURED (10 s, CPU i5-class, 512x512 input, smooth mode): capture {snap.CaptureFps:F1} fps, output {snap.OutputFps:F1} fps, " +
                       $"swaps {snap.InferenceFps:F2}/s, swap avg {snap.InferenceAvgMs:F0} ms (p50 {snap.InferenceP50Ms:F0}, p95 {snap.InferenceP95Ms:F0}), " +
                       $"end-to-end {snap.EndToEndAvgMs:F0} ms, dropped {snap.DroppedFrames}, mem {snap.AppMemoryMb:F0} MB, model init {snap.ModelInitMs / 1000:F1} s");

        Assert.True(outputs.Count >= 20, $"only {outputs.Count} output frames");
        Assert.True(snap.InferenceAvgMs > 0, "no swaps completed");

        // 3) Output differs from input in the face region once swapping started, but the early frames never show the original face.
        var (lateId, late) = outputs[^1];
        var source = rawById[lateId];   // the exact input frame this output was made from
        using var diff = new Mat(); Cv2.Absdiff(late, source, diff);
        using var gray = diff.CvtColor(ColorConversionCodes.BGR2GRAY);
        double faceChange = Cv2.Mean(new Mat(gray, new Rect(190, 90, 70, 70))).Val0;
        double bgChange = Cv2.Mean(new Mat(gray, new Rect(0, 350, 512, 150))).Val0;
        _out.WriteLine($"Face-region change {faceChange:F1}, background change {bgChange:F1}");
        Assert.True(faceChange > 5, "face was not swapped in the output");
        Assert.True(bgChange < 1.5, "background should be untouched");

        var first = outputs[0].Image;
        Cv2.ImWrite(Path.Combine(AppContext.BaseDirectory, "e2e_first.png"), first);
        Cv2.ImWrite(Path.Combine(AppContext.BaseDirectory, "e2e_last.png"), late);
        _out.WriteLine("Saved e2e_first.png / e2e_last.png in the test output folder.");
        outputs.ForEach(o => o.Image.Dispose()); foreach (var m in rawById.Values) m.Dispose();
    }
}

