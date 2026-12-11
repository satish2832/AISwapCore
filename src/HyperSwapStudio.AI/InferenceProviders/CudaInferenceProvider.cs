using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Hardware;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;

namespace HyperSwapStudio.AI.InferenceProviders;

/// <summary>
/// ONNX Runtime CUDA execution provider. "Available" means ONNX Runtime lists the CUDA EP in this build.
/// Real usability is only proven by loading a model and running it, which InferenceProviderFactory does.
/// Build with -p:OnnxRuntimeFlavor=Gpu to include the CUDA native libraries.
/// </summary>
public sealed class CudaInferenceProvider : OnnxProviderBase
{
    private readonly int _deviceId;
    public CudaInferenceProvider(int deviceId = 0, ILogger? logger = null) : base(logger, ProviderKind.Cuda, "NVIDIA GPU (CUDA)") => _deviceId = deviceId;

    public override Task<ProviderInfo> InitializeAsync(CancellationToken ct = default)
    {
        bool inBuild;
        try { inBuild = OrtEnv.Instance().GetAvailableProviders().Contains("CUDAExecutionProvider"); }
        catch (Exception ex) { inBuild = false; Logger.LogWarning(ex, "Could not query ONNX Runtime providers"); }
        var gpu = NvidiaSmi.Query();

        if (!inBuild)
        {
            var why = gpu is null
                ? "No NVIDIA driver/GPU was detected and this build of ONNX Runtime does not contain the CUDA provider."
                : $"NVIDIA GPU '{gpu.Name}' (driver {gpu.DriverVersion}) was found, but this build of ONNX Runtime does not contain the CUDA provider. Rebuild/publish with -p:OnnxRuntimeFlavor=Gpu and install the CUDA/cuDNN runtime (see NVIDIA_GPU_SETUP.md).";
            Info = new ProviderInfo(ProviderKind.Cuda, DisplayNameWith(gpu), false, "CUDA provider not present in this build", why);
        }
        else
        {
            Info = new ProviderInfo(ProviderKind.Cuda, DisplayNameWith(gpu), true,
                $"ONNX Runtime {OrtEnv.Instance().GetVersionString()} CUDA EP" + (gpu is null ? "" : $", driver {gpu.DriverVersion}, {gpu.MemoryTotalMb:F0} MB"));
        }
        return Task.FromResult(Info);
    }

    private static string DisplayNameWith(GpuStatus? gpu) => gpu is null ? "NVIDIA GPU (CUDA)" : $"NVIDIA GPU: {gpu.Name}";

    protected override void ConfigureSession(SessionOptions options, ModelLoadOptions load)
    {
        // Use HEURISTIC cuDNN search + kSameAsRequested arena so multi-model LivePortrait + BiSeNet starts fast and fits comfortably in 6-8 GB RTX VRAM.
        using var cudaOpts = new OrtCUDAProviderOptions();
        cudaOpts.UpdateOptions(new Dictionary<string, string>
        {
            ["device_id"] = _deviceId.ToString(),
            ["cudnn_conv_algo_search"] = "HEURISTIC",
            ["arena_extend_strategy"] = "kSameAsRequested",
            ["do_copy_in_default_stream"] = "1",
        });
        options.AppendExecutionProvider_CUDA(cudaOpts); // throws if CUDA/cuDNN/driver libraries cannot be loaded
        options.AppendExecutionProvider_CPU();          // explicit fallback for unsupported ops; reported in the logs by ORT
    }

    protected override Exception TranslateLoadFailure(string path, Exception ex)
    {
        var m = ex.Message;
        string hint;
        if (m.Contains("out of memory", StringComparison.OrdinalIgnoreCase) || m.Contains("cudaErrorMemoryAllocation", StringComparison.OrdinalIgnoreCase))
            hint = "The GPU ran out of memory. Close other GPU applications or switch to CPU.";
        else if (m.Contains("no kernel image", StringComparison.OrdinalIgnoreCase) || m.Contains("PTX", StringComparison.OrdinalIgnoreCase))
            hint = "This ONNX Runtime build has no kernels for your GPU architecture (known issue class for RTX 50-series/sm_120 with some ORT packages). Use an ORT build that includes your architecture, or switch to CPU.";
        else
            hint = "CUDA/cuDNN or the NVIDIA driver could not be loaded. The ONNX Runtime 1.32 GPU package needs the CUDA 13 runtime (it depends on cublasLt64_13.dll) and cuDNN 9 on PATH, plus an NVIDIA driver that supports CUDA 13. See NVIDIA_GPU_SETUP.md, or switch to CPU.";
        Info = Info with { IsAvailable = false, Error = $"{hint} Detail: {m}" };
        return new ProviderUnavailableException($"CUDA provider failed: {hint} (Detail: {m})", ex);
    }
}
