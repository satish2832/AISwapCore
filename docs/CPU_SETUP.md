# CPU mode

CPU mode needs **no NVIDIA driver, CUDA or cuDNN**. It is the default build and the mode this project was developed and verified in.

## Requirements

- Windows 10/11 x64, camera (or a test video), about 2 GB free RAM (the swap model alone uses about 1.1 GB; a running session used about 1.5 GB).
- 8+ logical cores recommended. A hybrid Intel CPU (P-cores + E-cores) benefits from the automatic core placement below.

## What to expect (measured, i5-1350P)

| Situation | Swap time | Notes |
|---|---|---|
| Isolated benchmark, no pinning, quiet | 0.85 s | 8 threads |
| Isolated benchmark, no pinning, busy machine | 1.6 s | other programs using ~50% CPU |
| Isolated benchmark, **P-core pinning**, same busy machine | **0.72 s** | what the app does automatically |
| Full app run, quiet machine | 0.46 s avg, 2.1 swaps/s, 8.5 fps output | Balanced preset |
| Full app run, busy machine | 0.87 s avg, 1.1 swaps/s, 5.9 fps output | |

Results vary with what else is running. Close heavy background programs (container tools, indexers) for best results.

## Smooth mode (recommended on CPU)

Output frame rate is decoupled from the swap rate. The newest swapped face is re-projected on each frame using that frame's tracked face position. **Head movement is smooth; facial expression updates about 1 to 2 times per second.** Disable it in *Video Settings* if you want every frame to be a real swap (the frame rate then equals the swap rate, about 1 to 2 fps).

## Presets

| Preset | Detector input | Analysis width cap | Landmark smoothing |
|---|---|---|---|
| Low Latency | 320 | 480 | off |
| Balanced (default) | 480 | your setting (640) | on |
| Quality | 640 | your setting | on |

The detector runs every *N*th frame (default 3, *Inference Settings*); optical flow follows the face in between. The swap itself is always 256x256, so lowering the camera resolution does **not** speed up the swap; it only reduces detection and blending cost.

## Tuning

- **Cores**: leave *CPU threads* on 0 (auto: up to 8, capped to the P-core threads on hybrid CPUs). More threads than P-core threads was *slower* in measurements.
- Lower **Processing width** (Video Settings) and use **Low Latency** if detection is the bottleneck.
- Keep the app window and the OBS capture on the same machine; avoid screen recording tools that also load the CPU.
- Check **Performance Monitor**: if *Swaps / second* is low but CPU is not saturated, another process is competing.

## What is not achieved

25-30 fps of true per-frame swapping on this CPU. The bottleneck is the HyperSwap network itself (about 100M parameters, fp32). Options not implemented: quantised weights (alters the model, needs approval), a lighter swap model (would replace HyperSwap, needs approval), DirectML (not implemented; it measured about 6.7 swaps/s on the Intel iGPU in a feasibility benchmark, see [MODEL_FEASIBILITY.md](MODEL_FEASIBILITY.md)).
