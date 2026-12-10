using System.Diagnostics;
using HyperSwapStudio.AI;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Application.Orchestration;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.Infrastructure.Camera;
using HyperSwapStudio.Infrastructure.Configuration;
using HyperSwapStudio.Infrastructure.Monitoring;
using HyperSwapStudio.Infrastructure.Storage;
using OpenCvSharp;
using Xunit.Abstractions;

namespace HyperSwapStudio.Tests;

public sealed class RequiresAlphaFaceFactAttribute : FactAttribute
{
    public RequiresAlphaFaceFactAttribute()
    {
        var dir = AlphaFaceTestAssets.ModelDir();
        if (dir is null || TestAssets.Image("astronaut.png") is null || TestAssets.Image("lena.jpg") is null)
            Skip = "AlphaFace model files (alphaface_256.onnx + emp.npy) or sample images not found.";
    }
}

public static class AlphaFaceTestAssets
{
    public static string? ModelDir()
    {
        var candidates = new[]
        {
            Environment.GetEnvironmentVariable("HYPERSWAP_MODEL_DIR"),
            ModelManager.DefaultDirectory,
            TestAssets.ModelDir()
        };
        return candidates.FirstOrDefault(c =>
            !string.IsNullOrWhiteSpace(c)
            && File.Exists(Path.Combine(c, "alphaface_256.onnx"))
            && File.Exists(Path.Combine(c, "emp.npy"))
            && File.Exists(Path.Combine(c, "scrfd_2.5g.onnx"))
            && File.Exists(Path.Combine(c, "arcface_w600k_r50.onnx")));
    }
}

public class AlphaFaceUnitTests
{
    [Fact]
    public void EngineFactory_CreatesCorrectEngineType_ForHyperSwapAndAlphaFace()
    {
        var factory = new FaceSwapEngineFactory();
        Assert.IsType<HyperSwapEngine>(factory.Create("hyperswap_1a_256"));
        Assert.IsType<HyperSwapEngine>(factory.Create("hyperswap_1b_256"));
        Assert.IsType<HyperSwapEngine>(factory.Create("hyperswap_1c_256"));
        Assert.IsType<AlphaFaceEngine>(factory.Create("alphaface_256"));
    }

    [Fact]
    public void ApplyEmpAndNormalize_ProjectsAndNormalizesCorrectly()
    {
        // Identity 512x512 matrix should preserve a unit vector identically.
        var emp = new float[512 * 512];
        for (int i = 0; i < 512; i++) emp[i * 512 + i] = 2f; // scaled identity -> norm cancels out
        var src = new float[512]; src[0] = 0.6f; src[1] = 0.8f;
        var proj = AlphaFaceEngine.ApplyEmpAndNormalize(src, emp);
        Assert.Equal(1.0, Math.Sqrt(proj.Sum(v => (double)v * v)), 5);
        Assert.Equal(0.6f, proj[0], 4);
        Assert.Equal(0.8f, proj[1], 4);
    }

    [Fact]
    public void ModelManager_AlphaFaceRequiresEmpNpy()
    {
        using var t = new TempDir();
        var mm = new ModelManager(t.Path);
        var statuses = mm.Validate("alphaface_256", false);
        Assert.Contains(statuses, s => s.Name == "alphaface_256" && s.Problem is not null);
        Assert.Contains(statuses, s => s.Name == "emp.npy" && s.Problem is not null);
        Assert.Throws<ModelMissingException>(() => mm.EnsureReady("alphaface_256"));
    }

    [Fact]
    public void LoadNpyFloat32Matrix_RejectsNonNpyFiles()
    {
        using var t = new TempDir();
        var bad = Path.Combine(t.Path, "emp.npy");
        File.WriteAllText(bad, "not a numpy file");
        Assert.Throws<ModelIncompatibleException>(() => AlphaFaceEngine.LoadNpyFloat32Matrix(bad));
    }
}

[Collection("RealModelHeavy")]
public class AlphaFaceIntegrationTests
{
    private readonly ITestOutputHelper _out;
    public AlphaFaceIntegrationTests(ITestOutputHelper output) => _out = output;

    [RequiresAlphaFaceFact]
    public async Task AlphaFaceEngine_SwapsIdentity_KeepsBackground_AndSupportsSwitchableEngine()
    {
        var dir = AlphaFaceTestAssets.ModelDir()!;
        var opt = new EngineOptions(0.5f, FaceSelectionMode.Largest, false, 1, 0.18f, 640, false, true, false, 1, true, true, false, SwapWeight: 0.75f, Sharpness: 0.35f);

        // Use DirectML if present in this build, otherwise CPU
        var dml = new DirectMlInferenceProvider();
        var dmlInfo = await dml.InitializeAsync();
        await using IInferenceProvider provider = dmlInfo.IsAvailable ? dml : new CpuInferenceProvider();
        if (!dmlInfo.IsAvailable) { await dml.DisposeAsync(); await provider.InitializeAsync(); }

        await using var engine = new SwitchableFaceSwapEngine(new FaceSwapEngineFactory());
        await engine.InitializeAsync(provider, new EngineConfig("alphaface_256", 6, 4, opt, dir));
        Assert.Equal("alphaface_256", engine.ModelName);
        Assert.Equal(EngineState.Ready, engine.GetEngineStatus().State);

        using var lena = Cv2.ImRead(TestAssets.Image("lena.jpg")!);
        using var astro = Cv2.ImRead(TestAssets.Image("astronaut.png")!);
        await engine.LoadSourceFaceAsync(lena);

        using var input = new VideoFrame(astro.Clone(), 1, Stopwatch.GetTimestamp());
        using var result = await engine.SwapAsync(new FaceSwapRequest(input));
        Assert.Equal("alphaface_256", result.ModelName);
        Assert.Equal(astro.Size(), result.Frame.Image.Size());
        _out.WriteLine($"AlphaFace SwapAsync on {provider.GetProviderInfo().DisplayName}: {result.InferenceMs:F1} ms");

        // Background untouched, face visibly changed
        using var diff = new Mat(); Cv2.Absdiff(result.Frame.Image, astro, diff);
        using var gray = diff.CvtColor(ColorConversionCodes.BGR2GRAY);
        Assert.Equal(0, Cv2.CountNonZero(new Mat(gray, new Rect(0, 300, 512, 212))));
        Assert.True(Cv2.Mean(new Mat(gray, new Rect(190, 90, 70, 70))).Val0 > 5);

        // Independent ArcFace similarity check
        await using var cpu = new CpuInferenceProvider(); await cpu.InitializeAsync();
        var mm = new ModelManager(dir);
        var det = new ScrfdFaceDetector(await cpu.LoadModelAsync(mm.PathOf("scrfd_2.5g"), new ModelLoadOptions(4)));
        var emb = new ArcFaceEmbedder(await cpu.LoadModelAsync(mm.PathOf("arcface_w600k_r50"), new ModelLoadOptions(4)));
        float[] E(Mat m) { var f = det.Detect(m, 0.4f).OrderByDescending(x => x.Box.Area).First(); return emb.Embed(m, f.Landmarks5); }
        static float Cos(float[] a, float[] b) => a.Zip(b, (x, y) => x * y).Sum();
        var eSrc = E(lena); var eTgt = E(astro); var eOut = E(result.Frame.Image);
        float toSrc = Cos(eOut, eSrc), toTgt = Cos(eOut, eTgt);
        _out.WriteLine($"AlphaFace ArcFace similarity: sim(src)={toSrc:F3}, sim(tgt)={toTgt:F3}, margin={toSrc - toTgt:+0.000;-0.000}");
        Assert.True(toSrc > toTgt + 0.30f, $"AlphaFace identity transfer too weak: sim(src)={toSrc:F3} sim(tgt)={toTgt:F3}");

        // Switch seamlessly back to HyperSwap via the same SwitchableFaceSwapEngine
        await engine.InitializeAsync(provider, new EngineConfig("hyperswap_1c_256", 6, 4, opt, dir));
        Assert.Equal("hyperswap_1c_256", engine.ModelName);
        await engine.LoadSourceFaceAsync(lena);
        using var input2 = new VideoFrame(astro.Clone(), 2, Stopwatch.GetTimestamp());
        using var result2 = await engine.SwapAsync(new FaceSwapRequest(input2));
        Assert.Equal("hyperswap_1c_256", result2.ModelName);
    }
}
