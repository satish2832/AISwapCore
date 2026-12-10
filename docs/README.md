# HyperSwap Studio

A Windows desktop app (C#, WPF, .NET 10) that swaps the face in live webcam video with a face from a photo, using the **HyperSwap** model, and feeds the result to **OBS Studio**. Everything runs locally. Nothing is uploaded.

> **Development use only.** The license for the HyperSwap weights could not be confirmed (see [MODEL_FEASIBILITY.md](MODEL_FEASIBILITY.md)). Do not redistribute the model files or ship them in an installer until that is resolved. Use only photos of people who consented, and tell your audience when video is synthetic.

## What works today (verified on the development machine)

Development machine: Intel Core i5-1350P (4 P-cores + 8 E-cores), no NVIDIA GPU, Windows 11, .NET 10.

| Capability | Status | Evidence |
|---|---|---|
| Builds and runs with **no** CUDA/NVIDIA software | **Verified** | App built, launched, ran full sessions on CPU only |
| Real HyperSwap face swap on CPU | **Verified** | Integration test checks identity actually moves toward the source face (ArcFace similarity) and the background is bit-identical |
| Face detection, tracking, alignment, blending | **Verified** | SCRFD + IoU tracker + Lucas-Kanade flow + FaceFusion-equivalent alignment/paste-back, covered by tests |
| Webcam capture and clean release | **Verified** on a real webcam | 640x480 at 31 fps; camera re-openable 284 ms after stop |
| Camera reconnect after unplug/loss | **Implemented, NOT tested** | Needs a physically unplugged camera; tests cover only the video-file source |
| Face profiles: import, validate, rename, delete | **Verified** | Unit + e2e tests; a faceless image is rejected |
| Real-time pipeline with bounded, latest-frame-wins queues | **Verified** | Tests with fakes and a full real-model session |
| WPF dashboard, 10 pages, output window | **Verified** by driving the real app via UI Automation | Start, run, open output window, stop, clean exit |
| OBS WebSocket (scenes, streaming) | **Verified against a protocol-faithful fake server** | **Not yet tested against a real OBS** |
| OBS Window Capture of the output window | **Output window verified** (clean, borderless, exact resolution) | Capturing it inside real OBS is **not yet tested** |
| CPU provider fallback when CUDA is missing | **Verified** | Unit tests + real run |
| Lip movement / expressions (live mouth) | **Mechanism verified on a synthetic speaker (r = 0.95 vs 0.09 without it); NOT yet verified with a real speaker on a real webcam** | [LIPSYNC.md](LIPSYNC.md) |
| NVIDIA CUDA provider | **Implemented, NOT validated** | No NVIDIA hardware available. See [NVIDIA_GPU_SETUP.md](NVIDIA_GPU_SETUP.md) |
| Installer | **Not built** (publish folder/zip only) | See [BUILD_AND_DEPLOY.md](BUILD_AND_DEPLOY.md) |

Full checklist: [STATUS.md](STATUS.md).

## Measured CPU performance (honest numbers)

HyperSwap is a ~100M-parameter network on a fixed 256x256 crop. On this CPU one swap takes **about 0.45 to 0.9 s when the machine is quiet** and up to **~1.9 s when other programs load the CPU**. These numbers come from the app's own Dashboard during real runs:

| Run | Output FPS | Swaps/s | Swap time | End-to-end latency |
|---|---|---|---|---|
| Full GUI run, quiet machine, Balanced, 512x512 | 8.5 | 2.1 | 457 ms avg (p95 554) | 36 ms |
| Test-suite session, busier machine | 5.9 | 1.13 | 870 ms avg | 106 ms |

**How to read this.** The picture is smooth (several fps) because of *smooth mode*: the newest swapped face is re-projected onto every frame using that frame's tracked face position. But the **expression inside the swapped face refreshes only as often as a swap finishes (about 1 to 2 times per second)**. The mouth is the exception: the *live mouth* layer shows the speaker\'s real mouth movement every frame (see [LIPSYNC.md](LIPSYNC.md) for the trade-off and measurements). That is a real limitation of CPU mode. It is not 25-30 fps of true per-frame swapping, and it is not claimed to be. Turn smooth mode off in Video Settings if you prefer every frame to be a true swap (frame rate then equals the swap rate).

Why it is faster than the naive approach: on hybrid Intel CPUs the app pins the swap model to the performance cores and the detector to the efficiency cores (measured 2.3x faster swap: 1623 ms to 715 ms in the isolated benchmark).

A GPU is the intended route to real-time per-frame swapping. That is **not validated** here.

## Quick start

1. Install the .NET 10 SDK (to build) or use a published build ([BUILD_AND_DEPLOY.md](BUILD_AND_DEPLOY.md)).
2. Get the models: [MODEL_SETUP.md](MODEL_SETUP.md).
3. `dotnet run --project src/HyperSwapStudio.WPF -c Release`
4. **Face Profiles**: import a clear, front-facing photo (consent!). **Dashboard**: pick camera + profile, **Start processing**.
5. **OBS**: [OBS_SETUP.md](OBS_SETUP.md).

## Documents

[QUALITY.md](QUALITY.md) · [LIPSYNC.md](LIPSYNC.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [MODEL_FEASIBILITY.md](MODEL_FEASIBILITY.md) · [MODEL_SETUP.md](MODEL_SETUP.md) · [CPU_SETUP.md](CPU_SETUP.md) · [NVIDIA_GPU_SETUP.md](NVIDIA_GPU_SETUP.md) · [OBS_SETUP.md](OBS_SETUP.md) · [TROUBLESHOOTING.md](TROUBLESHOOTING.md) · [BUILD_AND_DEPLOY.md](BUILD_AND_DEPLOY.md) · [STATUS.md](STATUS.md)

## Privacy

Video, face images and embeddings are processed in memory on your PC. Profile images are stored under `%LOCALAPPDATA%\HyperSwapStudio\FaceProfiles` (metadata stripped); embeddings are never written to disk. Logs contain no images, embeddings or passwords. The OBS password is stored encrypted with Windows DPAPI for your user account. The only network access is the optional connection to OBS on the host/port you configure.


