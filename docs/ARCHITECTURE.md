# Architecture

## Solution layout

```
HyperSwapStudio.slnx
src/
  HyperSwapStudio.Core            interfaces, models, enums, exceptions (no UI, no ONNX)
  HyperSwapStudio.AI              inference providers, face detection/tracking/alignment/blending, HyperSwap engine, model manager
  HyperSwapStudio.Infrastructure  camera, OBS WebSocket, settings, secrets (DPAPI), profile store, performance monitor
  HyperSwapStudio.Application     pipeline orchestration, StudioSession (use cases), profile/OBS services
  HyperSwapStudio.WPF             MVVM views/view-models, output window, DI + Serilog host
tests/HyperSwapStudio.Tests       xUnit unit + integration tests
research/                         throwaway spikes and benchmark harnesses (not part of the product)
```

Dependency direction: `WPF -> Application -> (AI, Infrastructure) -> Core`. UI code-behind contains only `InitializeComponent`, a `PasswordBox` hand-off and window-closing wiring.

## Inference provider abstraction

```
IInferenceProvider  (Initialize, LoadModel, RunInference, GetProviderInfo, IsAvailable, Dispose)
  OnnxProviderBase  shared ORT plumbing, per-model session cache, load-failure translation
    CpuInferenceProvider   ORT CPU EP; P-core/E-core pinning on hybrid CPUs; retries without pinning if rejected
    CudaInferenceProvider  ORT CUDA EP; reports a clear, actionable error when unavailable
InferenceProviderFactory   Auto | CPU | NVIDIA GPU selection
```

**Selection rules** (`InferenceProviderFactory.SelectAsync`):
- *CPU*: always CPU.
- *Auto*: try CUDA; it must be in the ORT build **and** load the real model **and** run an inference. Otherwise CPU, silently.
- *NVIDIA GPU*: same validation; if it fails, the caller is told to ask the user whether to fall back to CPU (`NeedsUserDecision`). `StudioSession` shows that dialog. Nothing silently falls back.

CUDA is never detected by GPU name alone: the provider must actually create a session and run the real model.

**One codebase, two ORT flavors.** `HyperSwapStudio.AI.csproj` takes `-p:OnnxRuntimeFlavor=Cpu|Gpu` which swaps the NuGet package (`Microsoft.ML.OnnxRuntime` vs `Microsoft.ML.OnnxRuntime.Gpu.Windows`). The managed API is identical, so `CudaInferenceProvider` compiles in both and simply reports "not available" in the CPU flavor. The two packages cannot be referenced together because they ship the same native `onnxruntime.dll`.

## Face-swap pipeline (HyperSwapEngine)

Ported from FaceFusion 3.3.0 reference code (read, not copied wholesale):

1. **Detect** (SCRFD 2.5g, 3 strides, 5 landmarks, NMS 0.4) on a downscaled frame.
2. **Track** (`FaceTracker`): IoU matching, landmark smoothing, stable track IDs. Between detector runs the 5 landmarks are advanced with **pyramidal Lucas-Kanade optical flow** (about 3-5 ms) and a rigid-motion plausibility check; a failed track requests an immediate detection (`NeedsDetection`).
3. **Align**: closed-form similarity transform of the 5 landmarks onto the `arcface_128` template, 256x256 crop.
4. **Identity**: ArcFace w600k_r50 gives a 512-d L2-normalised embedding of the source face (once per profile, never persisted).
5. **Swap**: HyperSwap 1a, inputs `source [1,512]` and `target [1,3,256,256]` (RGB, (x-0.5)/0.5).
6. **Blend**: feathered box mask, inverse warp, per-pixel blend into the frame.

## Real-time pipeline (VideoPipeline)

```
Camera thread --raw frame--> RawFrameReady (preview)
      |
      +--> FrameQueue(1, drop-oldest) --> FAST LOOP: downscale, detect/flow-track, composite latest swapped crop, fit to output size, publish
                                              |  (snapshot of frame + faces, latest wins)
                                              +--> FrameQueue(1) --> SLOW WORKER: HyperSwap inference --> CropStore (ref-counted)
```

- `FrameQueue<T>` is a bounded channel with drop-oldest; dropped frames are disposed and counted. Latency cannot grow without bound.
- `VideoFrame` is reference-counted; each subscriber gets its own reference, so no frame is cloned for the preview or the output.
- Smooth mode decouples output FPS from swap rate. With it off, each output frame waits for its own swap.
- **Fail-safe:** a tracked face with no swapped crop yet (first second after start, or a brand-new face) is pixelated, never shown unswapped.
- All heavy work is off the UI thread; the UI receives the newest frame through `FrameBridge`, which converts at most about 30 times per second.
- Shutdown cancels both loops, completes the queues, disposes remaining frames and crops, then releases the camera.

## Threading and CPU placement

On hybrid CPUs (`CpuTopology`, from `GetSystemCpuSetInformation.EfficiencyClass`): swap model on P-core logical processors (8 threads), detector/embedder on E-core processors (4 threads). ORT's calling thread floats. Spinning is disabled so idle workers do not burn CPU.

## Persistence and secrets

`settings.json` (`%APPDATA%\HyperSwapStudio`) is written atomically, clamped on load, and a corrupt file is backed up and replaced by defaults. The OBS password is stored only as a DPAPI (current user) blob.

## Observability

Serilog: rolling daily file in `%LOCALAPPDATA%\HyperSwapStudio\Logs`, plus an in-app Logs page. Never logged: images, embeddings, passwords. `PerformanceMonitor` provides capture/output/swap FPS, swap avg/p50/p95, end-to-end latency, drops, system CPU, app memory, and NVIDIA GPU utilisation/memory via `nvidia-smi` when present.
