# NVIDIA GPU (CUDA) Setup Guide

> **Validation status:** CUDA execution is implemented and compiles cleanly via `-p:OnnxRuntimeFlavor=Gpu`, and graceful CPU fallback is verified on non-NVIDIA hardware. **End-to-end CUDA execution has NOT yet been validated on physical NVIDIA hardware** (no NVIDIA GPU on the development machine).

## Prerequisites (Target NVIDIA Machine)

1. **NVIDIA GPU** with up-to-date Game Ready or Studio driver supporting CUDA 13.
2. **CUDA Toolkit 13.x** (ONNX Runtime 1.32.0 `Microsoft.ML.OnnxRuntime.Gpu.Windows` links against `cublasLt64_13.dll`) on `PATH`.
3. **cuDNN 9.x** DLLs on `PATH`.
4. *(Note for RTX 50-series / Blackwell `sm_120`):* Early ORT GPU releases had PTX JIT issues on `sm_120`. Validate the exact model run on the RTX 50-series machine before deployment; if CUDA fails validation, `Auto` mode falls back gracefully, or use the **DirectML** build (`-p:OnnxRuntimeFlavor=DirectMl`) which works on all DX12 GPUs without CUDA/cuDNN.

## Build & Publish CUDA Flavor

```powershell
dotnet build HyperSwapStudio.slnx -c Release -p:OnnxRuntimeFlavor=Gpu
pwsh build\publish.ps1 -Flavor Gpu
```

## Provider Verification & Fallback Guarantees

- **Never detected by GPU name alone:** `InferenceProviderFactory.SelectAsync` proves CUDA works by loading the selected swap model (`hyperswap_*` or `alphaface_256`) and executing a real validation inference on the CUDA session.
- **Auto mode:** Tries `CUDA → DirectML → CPU` silently.
- **Explicit NVIDIA GPU (CUDA) mode:** If CUDA is unavailable or fails validation, the app surfaces the exact error and asks the user before falling back to CPU (`NeedsUserDecision = true`).
- **Active provider display:** Dashboard shows a green chip (`Provider: NVIDIA GPU: <name>`) only when the active session is confirmed on CUDA, and `PerformanceMonitor` reports GPU utilization & VRAM via `nvidia-smi` when available.

## Validation Checklist on an NVIDIA RTX Machine

1. Run `dotnet test tests\HyperSwapStudio.Tests -c Release -p:OnnxRuntimeFlavor=Gpu` and confirm `Cuda_LoadsAndRunsRealModel` **passes** (not skipped).
2. Launch the app, select **HyperSwap 1C**, start processing, confirm green `NVIDIA GPU` chip and measure swap latency (target < 25 ms/frame).
3. Switch **Face Swap Model** to **AlphaFace**, start processing, confirm `Model loaded (alphaface_256 on NVIDIA GPU...)`, and measure real-time FPS and VRAM usage.
4. Disable **Smooth mode** and **Live mouth** once swap rate reaches ≥ 20–30 FPS for true per-frame swapping with zero expression lag.
