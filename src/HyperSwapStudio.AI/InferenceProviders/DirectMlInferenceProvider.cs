using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;

namespace HyperSwapStudio.AI.InferenceProviders;

/// <summary>
/// ONNX Runtime DirectML execution provider (any Windows DirectX 12 GPU: Intel Arc/Iris/UHD, AMD Radeon, NVIDIA).
/// Build with -p:OnnxRuntimeFlavor=DirectMl to include the DirectML native libraries.
/// </summary>
public sealed class DirectMlInferenceProvider : OnnxProviderBase
{
    private readonly int _deviceId;
    public DirectMlInferenceProvider(int deviceId = 0, ILogger? logger = null) : base(logger, ProviderKind.DirectMl, "DirectML GPU") => _deviceId = deviceId;

    public override Task<ProviderInfo> InitializeAsync(CancellationToken ct = default)
    {
        bool inBuild;
        try { inBuild = OrtEnv.Instance().GetAvailableProviders().Contains("DmlExecutionProvider"); }
        catch (Exception ex) { inBuild = false; Logger.LogWarning(ex, "Could not query ONNX Runtime providers"); }

#if ORT_DIRECTML
        if (inBuild)
        {
            Info = new ProviderInfo(ProviderKind.DirectMl, "DirectML GPU (DX12)", true,
                $"ONNX Runtime {OrtEnv.Instance().GetVersionString()} DirectML EP (device {_deviceId})");
            return Task.FromResult(Info);
        }
#endif
        var why = inBuild
            ? "DirectML native provider was detected, but this binary was not compiled with -p:OnnxRuntimeFlavor=DirectMl."
            : "This build of ONNX Runtime does not contain the DirectML provider. Rebuild/publish with -p:OnnxRuntimeFlavor=DirectMl.";
        Info = new ProviderInfo(ProviderKind.DirectMl, "DirectML GPU (DX12)", false, "DirectML provider not present in this build", why);
        return Task.FromResult(Info);
    }

    protected override void ConfigureSession(SessionOptions options, ModelLoadOptions load)
    {
#if ORT_DIRECTML
        // DirectML requires EnableMemoryPattern = false and sequential execution (already set by OnnxProviderBase).
        options.EnableMemoryPattern = false;
        options.AppendExecutionProvider_DML(_deviceId);
#else
        throw new ProviderUnavailableException("DirectML provider is not included in this build.");
#endif
    }

    protected override Exception TranslateLoadFailure(string path, Exception ex)
    {
        var m = ex.Message;
        string hint = m.Contains("out of memory", StringComparison.OrdinalIgnoreCase)
            ? "The GPU ran out of memory. Close other GPU applications or switch to CPU."
            : "The DirectX 12 GPU could not initialise DirectML for this model. Update your graphics driver or switch to CPU.";
        Info = Info with { IsAvailable = false, Error = $"{hint} Detail: {m}" };
        return new ProviderUnavailableException($"DirectML provider failed: {hint} (Detail: {m})", ex);
    }
}
