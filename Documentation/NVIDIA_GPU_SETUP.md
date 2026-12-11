# NVIDIA GPU (CUDA) Setup Guide

> **Validation status:** CUDA execution (`CudaInferenceProvider` with `HEURISTIC` cuDNN search and `kSameAsRequested` VRAM arena) compiles cleanly via `-p:OnnxRuntimeFlavor=Gpu`, and graceful fallback is verified on non-NVIDIA hardware. **End-to-end CUDA execution has NOT yet been validated on physical NVIDIA hardware** (no NVIDIA GPU on the development machine).

## Recommended Hardware for Real-Time LivePortrait 512 + Live Background

| GPU Tier | VRAM | Expected LivePortrait 512 + BiSeNet-34 FPS | Notes |
|---|---:|---:|---|
| **RTX 3060 Laptop** | 6 GB | ~20–25 FPS | Fits comfortably with `kSameAsRequested` VRAM arena |
| **RTX 4060 / 4070 Laptop** *(Recommended)* | 8 GB | **~28–40+ FPS** | Smooth real-time 30 FPS for live OBS streaming |
| **RTX 4080 / 5070 Ti+** | 12–16 GB | **~45–60+ FPS** | Headroom for OBS NVENC + 512px GFPGAN |

## Prerequisites (Target NVIDIA Machine)

1. **NVIDIA GPU** with up-to-date Game Ready or Studio driver supporting CUDA 13.
2. **CUDA Toolkit 13.x** (`Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.32.0 links against `cublasLt64_13.dll`) on `PATH`.
3. **cuDNN 9.x** DLLs on `PATH`.
4. *(Note for RTX 50-series / Blackwell `sm_120`):* Validate the exact model run on the RTX 50-series machine before deployment; if CUDA fails validation, `Auto` mode falls back gracefully, or use the **DirectML** build (`-p:OnnxRuntimeFlavor=DirectMl`).

## Build & Publish CUDA Flavor

```powershell
dotnet build HyperSwapStudio.slnx -c Release -p:OnnxRuntimeFlavor=Gpu
powershell -ExecutionPolicy Bypass -File build\publish.ps1 -Flavor Gpu
```

## Provider Priority & Fallback Guarantees

- **Never detected by GPU name alone:** `InferenceProviderFactory.SelectAsync` proves CUDA works by loading the selected model (`hyperswap_*`, `alphaface_256`, or `live_portrait_motion_extractor`) and executing a real validation inference on the CUDA session.
- **Auto mode:** Tries **`NVIDIA CUDA → Intel OpenVINO GPU → DirectML GPU → CPU`** silently.
- **Explicit NVIDIA GPU (CUDA) mode:** If CUDA is unavailable or fails validation, the app surfaces the exact error and asks the user before falling back to CPU (`NeedsUserDecision = true`).
- **Active provider display:** Dashboard shows a green chip (`Provider: NVIDIA GPU: <name>`) only when the active session is confirmed on CUDA, and `PerformanceMonitor` reports GPU utilization & VRAM via `nvidia-smi`.

## Validation Checklist When Moving to Your NVIDIA RTX Laptop

1. Copy `%LOCALAPPDATA%\HyperSwapStudio\Models` (all verified `.onnx` + `.hash` files, including `live_portrait_*` and `bisenet_resnet_34.onnx`) to the RTX laptop.
2. Run `dotnet test tests\HyperSwapStudio.Tests -c Release -p:OnnxRuntimeFlavor=Gpu` and confirm `Cuda_LoadsAndRunsRealModel` and `LivePortraitEngine_AnimatesSourcePortrait_AndSupportsSwitchableEngine` **pass**.
3. Launch the published `-Flavor Gpu` app, select **LivePortrait 512**, press **Start**, and confirm the green `NVIDIA GPU` chip on the Dashboard.
4. Under **Video Settings**, turn **OFF Smooth mode (`ReuseSwappedFace = false`)** once inference hits ≥ 25–30 FPS for 0-lag per-frame lip sync and head motion, then capture the dedicated **Output Window** in OBS Studio.
