using HyperSwapStudio.AI;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.Tests;

public class CpuProviderTests
{
    [Fact]
    public async Task Cpu_Initializes_WithoutAnyNvidiaSoftware()
    {
        await using var p = new CpuInferenceProvider();
        var info = await p.InitializeAsync();
        Assert.True(info.IsAvailable);
        Assert.Equal(ProviderKind.Cpu, info.Kind);
    }

    [Fact]
    public async Task Cpu_LoadMissingModel_ThrowsModelMissing()
    {
        await using var p = new CpuInferenceProvider();
        await p.InitializeAsync();
        await Assert.ThrowsAsync<ModelMissingException>(() => p.LoadModelAsync("does-not-exist.onnx", new ModelLoadOptions()));
    }

    [Fact]
    public async Task Cpu_LoadGarbageFile_ThrowsModelIncompatible()
    {
        using var t = new TempDir();
        var f = Path.Combine(t.Path, "bad.onnx"); File.WriteAllBytes(f, new byte[2048]);
        await using var p = new CpuInferenceProvider();
        await p.InitializeAsync();
        await Assert.ThrowsAsync<ModelIncompatibleException>(() => p.LoadModelAsync(f, new ModelLoadOptions()));
    }

    [Fact]
    public async Task Cpu_NotInitialized_RefusesToLoad()
    {
        using var t = new TempDir();
        var f = Path.Combine(t.Path, "x.onnx"); File.WriteAllBytes(f, new byte[16]);
        await using var p = new CpuInferenceProvider();
        await Assert.ThrowsAsync<ProviderUnavailableException>(() => p.LoadModelAsync(f, new ModelLoadOptions()));
    }

    [RequiresModelsFact]
    public async Task Cpu_LoadsRealHyperSwap_AndReportsExpectedTensors()
    {
        var mm = new ModelManager(TestAssets.ModelDir());
        await using var p = new CpuInferenceProvider();
        await p.InitializeAsync();
        var m = await p.LoadModelAsync(mm.PathOf("hyperswap_1a_256"), new ModelLoadOptions(4));
        Assert.Contains(m.Inputs, i => i.Name == "source" && i.Shape.SequenceEqual(new[] { 1, 512 }));
        Assert.Contains(m.Inputs, i => i.Name == "target" && i.Shape.SequenceEqual(new[] { 1, 3, 256, 256 }));
        Assert.Equal(new[] { 1, 3, 256, 256 }, m.Outputs[0].Shape);
    }
}

[Collection("RealModelHeavy")]
public class CudaProviderTests
{
    [Fact]
    public async Task Cuda_WhenNotInThisBuild_ReportsUnavailableWithActionableError_AndDoesNotThrow()
    {
        await using var p = new CudaInferenceProvider();
        var info = await p.InitializeAsync();
        if (info.IsAvailable) return; // GPU build: covered by the CUDA-gated tests below
        Assert.False(p.IsAvailable());
        Assert.False(string.IsNullOrWhiteSpace(info.Error));
        Assert.Contains("CUDA", info.Error!);
        await Assert.ThrowsAsync<ProviderUnavailableException>(() => p.LoadModelAsync(typeof(CudaProviderTests).Assembly.Location, new ModelLoadOptions()));
    }

    [Fact]
    public async Task CpuFallback_StillWorks_WhenCudaIsMissing_UsingRealFactory()
    {
        var factory = new InferenceProviderFactory();
        var sel = await factory.SelectAsync(InferenceMode.Auto, "unused.onnx", false);
        Assert.NotNull(sel.Provider);
        Assert.True(sel.Info.IsAvailable);
        await sel.Provider!.DisposeAsync();
    }

    [RequiresCudaFact]
    public async Task Cuda_LoadsAndRunsRealModel()
    {
        var mm = new ModelManager(TestAssets.ModelDir());
        await using var p = new CudaInferenceProvider();
        var info = await p.InitializeAsync();
        Assert.True(info.IsAvailable);
        var m = await p.LoadModelAsync(mm.PathOf("hyperswap_1a_256"), new ModelLoadOptions());
        var inputs = m.Inputs.ToDictionary(i => i.Name, i => TensorData.Create(i.Shape));
        var o = await p.RunInferenceAsync(m, inputs);
        Assert.NotEmpty(o);
    }

    [RequiresDirectMlFact]
    public async Task DirectMl_ProducesEquivalentSwapToCpu_AndRunsFast()
    {
        var opts = new EngineOptions(0.5f, FaceSelectionMode.Largest, false, 1, 0.18f, 640, false, false, false, 1, false, false, false, SwapWeight: 0.75f, Sharpness: 0.35f);
        using var src = Cv2.ImRead(TestAssets.Image("lena.jpg")!);
        using var tgt = Cv2.ImRead(TestAssets.Image("astronaut.png")!);

        await using var cpu = new CpuInferenceProvider(); await cpu.InitializeAsync();
        await using var cpuEngine = new HyperSwapEngine();
        await cpuEngine.InitializeAsync(cpu, new EngineConfig("hyperswap_1a_256", 6, 4, opts, TestAssets.ModelDir()));
        await cpuEngine.LoadSourceFaceAsync(src);
        using var fCpu = new VideoFrame(tgt.Clone(), 1, 0);
        using var outCpu = await cpuEngine.ProcessFrameAsync(fCpu);

        await using var dml = new DirectMlInferenceProvider();
        var dmlInfo = await dml.InitializeAsync();
        Assert.True(dmlInfo.IsAvailable, dmlInfo.Error);
        await using var dmlEngine = new HyperSwapEngine();
        await dmlEngine.InitializeAsync(dml, new EngineConfig("hyperswap_1a_256", 6, 4, opts, TestAssets.ModelDir()));
        await dmlEngine.LoadSourceFaceAsync(src);
        var face = dmlEngine.DetectFaces(tgt, true)[0];
        using (var warm = dmlEngine.SwapFace(tgt, face)) { } // warm up DX12 pipeline
        using var fDml = new VideoFrame(tgt.Clone(), 2, 0);
        using var outDml = await dmlEngine.ProcessFrameAsync(fDml);
        using var timed = dmlEngine.SwapFace(tgt, face);

        using var diff = new Mat(); Cv2.Absdiff(outCpu.Image, outDml.Image, diff);
        double meanDiff = Cv2.Mean(diff).Val0;
        Assert.True(meanDiff < 2.0, $"DirectML output diverged from CPU (mean pixel diff {meanDiff:F2})");
        Assert.True(timed.InferenceMs < 250, $"DirectML swap unexpectedly slow ({timed.InferenceMs:F1} ms)");
    }
}

public class ModelManagerTests
{
    [Fact]
    public void MissingFiles_AreReportedAndEnsureReadyThrows()
    {
        using var t = new TempDir();
        var mm = new ModelManager(t.Path);
        Assert.All(mm.Validate("hyperswap_1a_256", false), s => Assert.NotNull(s.Problem));
        var ex = Assert.Throws<ModelMissingException>(() => mm.EnsureReady("hyperswap_1a_256"));
        Assert.Contains("MODEL_SETUP", ex.Message);
    }

    [Fact]
    public void TruncatedDownload_IsRejected()
    {
        using var t = new TempDir();
        File.WriteAllBytes(Path.Combine(t.Path, "hyperswap_1a_256.onnx"), new byte[1000]);
        var s = new ModelManager(t.Path).Validate("hyperswap_1a_256", false).First();
        Assert.Contains("too small", s.Problem);
    }

    [Fact]
    public void Hash_MatchAndMismatch()
    {
        using var t = new TempDir();
        var f = Path.Combine(t.Path, "scrfd_2.5g.onnx");
        File.WriteAllBytes(f, Enumerable.Range(0, 1_200_000).Select(i => (byte)(i * 31)).ToArray());
        var crc = ModelManager.ComputeCrc32(f);
        File.WriteAllText(Path.ChangeExtension(f, ".hash"), crc + "\n");
        var mm = new ModelManager(t.Path);
        Assert.True(mm.Validate("scrfd_2.5g", true).First(s => s.Name == "scrfd_2.5g").HashVerified);
        File.WriteAllText(Path.ChangeExtension(f, ".hash"), "deadbeef");
        Assert.Contains("mismatch", mm.Validate("scrfd_2.5g", true).First(s => s.Name == "scrfd_2.5g").Problem);
    }

    [Fact]
    public void PathOf_RejectsTraversal()
    {
        var mm = new ModelManager(Path.GetTempPath());
        Assert.Throws<ArgumentException>(() => mm.PathOf("..\\evil"));
        Assert.Throws<ArgumentException>(() => mm.PathOf("a/b"));
    }

    [RequiresModelsFact]
    public void RealModels_PassCrc32Verification()
    {
        var mm = new ModelManager(TestAssets.ModelDir());
        Assert.All(mm.Validate("hyperswap_1a_256", true), s => Assert.True(s.HashVerified, s.Name + ": " + s.Problem));
        var optional = mm.OptionalStatus(ModelManager.LandmarkModel, verifyHash: true);
        Assert.True(optional.HashVerified, "peppa_wutz: " + optional.Problem);
    }
}

