# Build, test and deploy

## Requirements

- Windows 10/11 x64
- .NET 10 SDK (developed with 10.0.401). Nothing else for the CPU build: **no CUDA, cuDNN or NVIDIA driver**.
- Model files: [MODEL_SETUP.md](MODEL_SETUP.md)

## Build and run

```powershell
dotnet build HyperSwapStudio.slnx -c Release
dotnet run --project src\HyperSwapStudio.WPF -c Release
```

## Test

```powershell
dotnet test tests\HyperSwapStudio.Tests -c Release
```

Tests that need the real models and sample images look for them in `%HYPERSWAP_MODEL_DIR%`, then `research\models` (walking up from the test binaries), then the default model folder. Without them these tests are **reported as skipped**, not passed. The CUDA test is skipped unless the build contains a working CUDA provider.

Last full run on the development machine (Release, with models): **109 passed, 0 failed, 1 skipped (CUDA)**, about 2 minutes. It includes an end-to-end test that runs the real pipeline with real models: it checks that the swapped face is closer to the source identity (ArcFace similarity), the background is bit-identical, and the output frame rate and swap time are measured and printed.

CPU-only CI works: it needs the .NET 10 SDK, and the model-dependent tests skip themselves when the models are absent.

## Publish (self-contained, no .NET install needed on the target)

```powershell
pwsh build\publish.ps1 -Flavor Cpu     # default: no NVIDIA prerequisites
pwsh build\publish.ps1 -Flavor Gpu     # adds ONNX Runtime CUDA provider (see NVIDIA_GPU_SETUP.md; NOT validated)
```

Output: `artifacts\publish-cpu\` and `artifacts\HyperSwapStudio-cpu-win-x64.zip` (about 115 MB, about 446 files, about 279 MB unpacked), with a SHA-256 printed by the script.

Verified on the development machine: the CPU zip extracts anywhere, contains **no** CUDA/cuDNN/NVIDIA files, starts, reports "CUDA not available" with the reason, and exits cleanly. The package does **not** contain model files (see licensing).

Install = unzip anywhere and run `HyperSwapStudio.WPF.exe`, then follow MODEL_SETUP.md. Data locations:

| What | Where |
|---|---|
| Settings | `%APPDATA%\HyperSwapStudio\settings.json` |
| Models (default) | `%LOCALAPPDATA%\HyperSwapStudio\Models` |
| Face profiles | `%LOCALAPPDATA%\HyperSwapStudio\FaceProfiles` |
| Logs | `%LOCALAPPDATA%\HyperSwapStudio\Logs` |

To uninstall, delete the folder, and optionally the data folders above (profile images are stored there).

## Installer

`installer\HyperSwapStudio.iss` is an [Inno Setup](https://jrsoftware.org/isinfo.php) script that wraps the CPU publish folder. **It has not been compiled or run** (Inno Setup is not installed on the development machine); treat it as a starting point. Do not distribute an installer that bundles the HyperSwap weights until their license is confirmed.

```powershell
pwsh build\publish.ps1 -Flavor Cpu
iscc installer\HyperSwapStudio.iss
```

## Startup diagnostics

On every launch the app logs the OS/runtime/core count, whether the model files are present, and the state of the CPU and CUDA providers (with the reason when unavailable). The same messages appear in the Dashboard status panel. None of this can prevent startup.

## Long-running behaviour

5-minute soak of the real app (video-file camera, real HyperSwap on CPU, UI Automation): working set 1540-1545 MB (flat), handles about 1050 (flat), threads trending 91 to 83, UI responsive throughout, clean stop and exit. **An 8-hour soak was not done.**

