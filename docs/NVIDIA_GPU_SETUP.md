# NVIDIA GPU mode (RTX 5070) - NOT VALIDATED

> **Status: implemented, never run on NVIDIA hardware.** The development machine has no NVIDIA GPU. The code path compiles and its failure handling is unit-tested, but **GPU acceleration must not be considered working until you complete the validation checklist below on the RTX 5070 machine.** A skipped GPU test is not evidence of GPU functionality.

## How it is wired

The same code base supports both modes. `CudaInferenceProvider` uses ONNX Runtime's CUDA execution provider. The default (CPU) build contains no CUDA provider, so the app reports "NVIDIA GPU (CUDA): not available" with the reason and runs on CPU. To get a GPU-capable build you swap the ONNX Runtime NuGet package at build time:

```powershell
dotnet publish src\HyperSwapStudio.WPF -c Release -r win-x64 --self-contained true -p:OnnxRuntimeFlavor=Gpu -o artifacts\gpu
```

This replaces `Microsoft.ML.OnnxRuntime` with `Microsoft.ML.OnnxRuntime.Gpu.Windows` (same version, see `HyperSwapStudio.AI.csproj`). Both cannot be installed together because they ship the same native DLL, which is why there are two published outputs from one code base.

## Prerequisites (from the ONNX Runtime documentation, not verified here)

Source: [ONNX Runtime CUDA execution provider requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), checked 2026-12-08.

- From ORT **1.27**, the default GPU package is built with **CUDA 13.0** and **cuDNN 9.x**; separate CUDA 12.x GPU packages (built with CUDA 12.8) exist for the same versions. This project pins ORT **1.32.0**. Match your installed CUDA major version to the package you build against.
- cuDNN 8.x and 9.x builds are not interchangeable.
- A recent NVIDIA driver that supports the chosen CUDA version (the RTX 50-series needs a driver new enough for CUDA 12.8+).
- The CUDA runtime DLLs and cuDNN DLLs must be on `PATH` (or next to the executable). Exact file names depend on the package; read the ORT page above.
- **Observed on this project's GPU-flavor build (ORT 1.32.0, machine without NVIDIA software):** the provider DLL `onnxruntime_providers_cuda.dll` (186 MB) fails to load with *"depends on `cublasLt64_13.dll` which is missing"*. So the default 1.32.0 GPU package needs the **CUDA 13** runtime. This was observed here and the app then fell back to CPU as designed. It does not prove the package works once CUDA 13 is installed.

## Known risk: RTX 50-series (Blackwell, sm_120)

An RTX 5070 is a Blackwell GPU. ONNX Runtime issue [#26177](https://github.com/microsoft/onnxruntime/issues/26177) reports that the 1.23.0 GPU NuGet package shipped only PTX for sm_120 (built for `90a-real`), so JIT compilation failed for some kernels on a 50-series laptop GPU; the maintainer's workaround was building ORT from source with `CMAKE_CUDA_ARCHITECTURES=120`. That thread names no official fixed release, and other reports describe the stock package silently falling back to CPU. **Whether the 1.32.0 package works on your card is unknown.** If it does not:

1. Try the CUDA 12.x variant of the same ORT version, or a newer ORT release that lists sm_120 support.
2. Build ONNX Runtime from source with `CMAKE_CUDA_ARCHITECTURES=120` and reference that build.
3. Report the exact error shown in the app (the provider message distinguishes "out of memory", "no kernel image/PTX" and "CUDA/cuDNN not found").

## Validation checklist (do this on the RTX 5070 machine)

- [ ] `nvidia-smi` works; note driver and CUDA version.
- [ ] Build/publish with `-p:OnnxRuntimeFlavor=Gpu`; install the matching CUDA + cuDNN.
- [ ] Start the app: *AI Models* page shows "NVIDIA GPU: <name>" as **Available**.
- [ ] Set *Inference Settings* to **NVIDIA GPU**, start processing. The dashboard chip must read the NVIDIA GPU provider. The factory already proves the provider by loading the real model and running one inference; it falls back (with a prompt) if that fails.
- [ ] While running, confirm GPU use in the Performance Monitor (GPU %, GPU memory) **and** independently in `nvidia-smi`/Task Manager. This is the check that a silent CPU fallback did not happen.
- [ ] Record the Dashboard numbers (swaps/s, inference avg). Compare against the CPU numbers in [CPU_SETUP.md](CPU_SETUP.md).
- [ ] Run the GPU tests: `dotnet test -p:OnnxRuntimeFlavor=Gpu` and confirm `Cuda_LoadsAndRunsRealModel` **passed** rather than skipped.
- [ ] Stop and restart processing several times; check GPU memory is released (no growth).
- [ ] Remove/rename the CUDA DLLs and confirm the app still starts and runs on CPU.

## Not optimised yet

Inputs/outputs currently round-trip through CPU memory on every inference (`NamedOnnxValue`). ONNX Runtime IO binding (keeping tensors on the GPU) is the obvious next optimisation but is unimplemented and unmeasured.

## Alternative: DirectML

In the feasibility benchmark (random inputs, Intel Iris Xe), `Microsoft.ML.OnnxRuntime.DirectML` ran the swap model about 7 times faster than CPU (about 130-150 ms), and DirectML also works on NVIDIA GPUs without CUDA/cuDNN. It is **not implemented** in the app (not in the original specification; first-load took about 60 s). It is a candidate if CUDA proves troublesome on the 5070.
