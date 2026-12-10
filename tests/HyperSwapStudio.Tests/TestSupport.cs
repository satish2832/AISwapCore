using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.Tests;

public static class TestAssets
{
    public static string? ModelDir()
    {
        var env = Environment.GetEnvironmentVariable("HYPERSWAP_MODEL_DIR");
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(env)) candidates.Add(env);
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        while (d is not null) { candidates.Add(Path.Combine(d.FullName, "research", "models")); d = d.Parent; }
        candidates.Add(ModelManager.DefaultDirectory);
        return candidates.FirstOrDefault(c => File.Exists(Path.Combine(c, "hyperswap_1a_256.onnx")) && File.Exists(Path.Combine(c, "scrfd_2.5g.onnx")) && File.Exists(Path.Combine(c, "arcface_w600k_r50.onnx")));
    }

    public static string? Image(string name)
    {
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        while (d is not null) { var p = Path.Combine(d.FullName, "research", "images", name); if (File.Exists(p)) return p; d = d.Parent; }
        return null;
    }

    public static bool HaveAll => ModelDir() is not null && Image("astronaut.png") is not null && Image("lena.jpg") is not null;
}

/// <summary>Integration test that is reported as skipped (not passed) when the real model files or sample images are not present.</summary>
public sealed class RequiresModelsFactAttribute : FactAttribute
{
    public RequiresModelsFactAttribute() { if (!TestAssets.HaveAll) Skip = "Model files or sample images not found (see MODEL_SETUP.md; set HYPERSWAP_MODEL_DIR)."; }
}

/// <summary>Skipped unless a working CUDA execution provider is present in this build. A skip is NOT evidence that GPU mode works.</summary>
public sealed class RequiresCudaFactAttribute : FactAttribute
{
    public RequiresCudaFactAttribute()
    {
        bool ok;
        try { ok = Microsoft.ML.OnnxRuntime.OrtEnv.Instance().GetAvailableProviders().Contains("CUDAExecutionProvider"); } catch { ok = false; }
        if (!ok) Skip = "CUDA execution provider not available in this build/machine.";
    }
}

/// <summary>Skipped unless DirectML and the test models are present in this build.</summary>
public sealed class RequiresDirectMlFactAttribute : FactAttribute
{
    public RequiresDirectMlFactAttribute()
    {
        if (!TestAssets.HaveAll) { Skip = "Model files or sample images not found."; return; }
        bool ok;
        try { ok = Microsoft.ML.OnnxRuntime.OrtEnv.Instance().GetAvailableProviders().Contains("DmlExecutionProvider"); } catch { ok = false; }
        if (!ok) Skip = "DirectML execution provider not available in this build.";
    }
}

public static class Images
{
    public static string WriteSynthetic(string dir, string name, int w = 320, int h = 320)
    {
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, name);
        using var m = new Mat(h, w, MatType.CV_8UC3);
        Cv2.Randu(m, Scalar.All(0), Scalar.All(255));
        Cv2.ImWrite(path, m);
        return path;
    }
}

public sealed class TempDir : IDisposable
{
    public string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "hyperswap-tests-" + Guid.NewGuid().ToString("N"));
    public TempDir() => Directory.CreateDirectory(Path);
    public void Dispose() { try { Directory.Delete(Path, true); } catch { } }
}

// ---- fakes ---------------------------------------------------------------------------------------------------------------------

public sealed class FakeModel : IInferenceModel
{
    public bool Throw { get; set; }
    public string Name => "fake";
    public IReadOnlyList<TensorMeta> Inputs { get; } = new[] { new TensorMeta("x", new[] { 1, 4 }, "float") };
    public IReadOnlyList<TensorMeta> Outputs { get; } = new[] { new TensorMeta("y", new[] { 1, 4 }, "float") };
    public IReadOnlyList<TensorData> Run(IReadOnlyDictionary<string, TensorData> inputs)
        => Throw ? throw new InvalidOperationException("boom") : new[] { TensorData.Create(1, 4) };
    public void Dispose() { }
}

public sealed class FakeProvider : IInferenceProvider
{
    private readonly ProviderInfo _info;
    private readonly bool _failValidation;
    public bool Disposed { get; private set; }
    public FakeProvider(ProviderKind kind, bool available, bool failValidation = false)
    {
        _info = new ProviderInfo(kind, kind.ToString(), available, "fake", available ? null : $"{kind} unavailable (fake)");
        Kind = kind; _failValidation = failValidation;
    }
    public ProviderKind Kind { get; }
    public Task<ProviderInfo> InitializeAsync(CancellationToken ct = default) => Task.FromResult(_info);
    public Task<IInferenceModel> LoadModelAsync(string modelPath, ModelLoadOptions options, CancellationToken ct = default)
        => Task.FromResult<IInferenceModel>(new FakeModel { Throw = _failValidation });
    public Task<IReadOnlyList<TensorData>> RunInferenceAsync(IInferenceModel model, IReadOnlyDictionary<string, TensorData> inputs, CancellationToken ct = default)
        => Task.FromResult(model.Run(inputs));
    public ProviderInfo GetProviderInfo() => _info;
    public bool IsAvailable() => _info.IsAvailable;
    public ValueTask DisposeAsync() { Disposed = true; return ValueTask.CompletedTask; }
}
