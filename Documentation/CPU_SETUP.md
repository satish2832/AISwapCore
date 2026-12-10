# CPU & DirectML Setup Guide

HyperSwap Studio builds and runs on Windows 10/11 x64 **with zero NVIDIA drivers, CUDA, or cuDNN installed**.

## Build Flavors

The solution supports three ONNX Runtime flavors from a single codebase (`src/HyperSwapStudio.AI/HyperSwapStudio.AI.csproj`):

| Flavor | Command | Provider Included | Best For |
|---|---|---|---|
| **DirectMl (default)** | `dotnet build HyperSwapStudio.slnx -c Release` | DirectML (DX12 GPU) + CPU EP | Any Windows 10/11 PC with Intel Arc/Iris/UHD, AMD Radeon, or NVIDIA GPU (zero GPU drivers to install) |
| **Cpu** | `dotnet build HyperSwapStudio.slnx -c Release -p:OnnxRuntimeFlavor=Cpu` | CPU EP only | Headless CI, VMs, or strict CPU-only validation |
| **Gpu** | `dotnet build HyperSwapStudio.slnx -c Release -p:OnnxRuntimeFlavor=Gpu` | CUDA EP + CPU EP | Dedicated NVIDIA RTX GPU with CUDA 13 + cuDNN 9 (see [NVIDIA_GPU_SETUP.md](NVIDIA_GPU_SETUP.md)) |

## Hybrid CPU Core Placement (Automatic)

On Intel hybrid CPUs (P-cores + E-cores), `CpuInferenceProvider` reads `GetSystemCpuSetInformation` (`CpuTopology.cs`) and automatically pins:
- The swap model (`hyperswap_1a/1b/1c_256` or `alphaface_256`) → **Performance cores (P-cores)**
- Auxiliary models (`scrfd_2.5g`, `arcface_w600k_r50`, `peppa_wutz`, `xseg_1`) → **Efficiency cores (E-cores)**
- Thread spinning is disabled (`session.intra_op.allow_spinning = 0`) so idle threads do not starve other stages.

On **DirectML GPU** mode, `FaceSwapEngineBase` runs the swap model on the DX12 GPU while running dynamic-shape auxiliary models (`scrfd_2.5g`, `arcface_w600k_r50`, `peppa_wutz`, `xseg_1`) in parallel on the idle CPU.

## Honest Performance Expectations (Intel Laptop, No NVIDIA GPU)

| Model | CPU Latency | CPU Rate | Intel DirectML Latency | Intel DirectML Rate |
|---|---:|---:|---:|---:|
| **HyperSwap 1A / 1B / 1C** | ~460–870 ms | ~1.1–2.1 swaps/s | **~72 ms** | **~13.8 swaps/s** |
| **AlphaFace (`alphaface_256`)** | ~6,104 ms | ~0.16 swaps/s | ~888 ms | ~1.13 swaps/s |

### Recommended Live Settings
- **HyperSwap 1B/1C on DirectML:** `InferenceMode = Auto` (or `DirectML`), `Preset = Balanced`, `DetectionInterval = 1`, `SwapWeight = 0.75`, `Sharpness = 0.35`, `LiveMouth = false` (natural real-time lip-sync & expressions directly from the GPU swap).
- **HyperSwap 1B/1C on CPU-only (or AlphaFace on DirectML):** Enable **Smooth mode** (`Video Settings`) + **Live mouth** (`Inference Settings`) so video renders at ~6–15 FPS and lip movement follows speech while swaps refresh at ~1–2/sec.
- **AlphaFace on CPU-only:** Not real-time (~6.1 s/frame); intended for still-image / offline quality evaluation only.
