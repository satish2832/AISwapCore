# Status checklist

Legend: ✅ done and tested · 🟡 done, partially tested · ⬜ pending · ⛔ blocked

## Phases

| Phase | State | Notes |
|---|---|---|
| 1 Model feasibility | ✅ | [MODEL_FEASIBILITY.md](MODEL_FEASIBILITY.md). License unresolved (blocker for redistribution only). |
| 2 Foundation (solution, DI, MVVM, logging, settings, dashboard/navigation) | ✅ | Clean CPU-only build; GUI driven via UI Automation |
| 3 Webcam | 🟡 | Real webcam: capture 31 fps, clean release ✅. Reconnect after unplug: implemented, **untested** |
| 4 AI model on CPU | ✅ | Real HyperSwap; identity transfer verified numerically and visually |
| 5 GPU provider | ⛔ | Implemented, compiles in both flavors, failure handling tested. **Cannot be validated: no NVIDIA hardware.** Checklist in [NVIDIA_GPU_SETUP.md](NVIDIA_GPU_SETUP.md) |
| 6 Real-time pipeline | ✅ | Bounded latest-wins queues, flow tracking, P/E-core placement, metrics, presets |
| 7 OBS | 🟡 | Output window ✅; WebSocket vs fake server ✅; **real OBS untested** |
| 8 Hardening & release | 🟡 | Tests ✅, 5-min soak (see below), publish folder ✅ (see BUILD_AND_DEPLOY), **installer not built**, 8-hour soak not done |

## Requirements from the specification

- ✅ Builds/runs on CPU-only machine; no CUDA/NVIDIA needed
- ✅ Provider abstraction, CPU provider, factory with Auto/CPU/GPU and user-approved fallback
- 🟡 CUDA provider (⛔ validation)
- ✅ Face profiles: import, validate (a real face is required), preview aligned crop, rename, delete; EXIF stripped; no embeddings stored
- ✅ Settings persistence; OBS password DPAPI-encrypted (verified not in plain text)
- ✅ Monitoring: capture/output/swap FPS, swap avg/p50/p95, end-to-end latency, drops, CPU, app memory, model init; GPU % and memory via nvidia-smi when present (**untested without an NVIDIA GPU**)
- ✅ Logging with Serilog; no images/embeddings/passwords logged
- ✅ Responsible-use consent shown before first processing
- ✅ Camera and processing always visibly indicated; stopping releases the camera (verified re-openable immediately)
- ⬜ **Color correction** (spec item 9.9): not implemented; only mask feathering. HyperSwap output matched the target well in tests.
- ⬜ Virtual camera output (explicitly out of the first release)
- ⬜ GPU IO-binding optimisation
- ⬜ Camera friendly names (cameras are listed as "Camera N")

## Lip movement and expression preservation (2026-12-09)

- ✅ Inspected HyperSwap: it preserves the target expression per swap (measured); no model replacement needed
- ✅ 68-point mouth tracking (`peppa_wutz`), One-Euro smoothing, mouth metrics (opening, width, smile, jaw drop)
- ✅ Live-mouth layer; no ghost mouth; tests: input-vs-output mouth correlation 0.95 (off: 0.09), head rotation +/-12 deg: 0.80
- ✅ Frame timestamps, end-to-end latency, drop counting, swapped-face age, OBS audio-sync advice; the app never touches audio
- ⬜ **Acceptance with a real speaker on a real webcam: not done** (procedure in [LIPSYNC.md](LIPSYNC.md))
- ⬜ Smile-while-speaking and real yaw/pitch head-turn tests
- ⛔ GPU behaviour of the expression stack: not validated

## Swap quality (2026-12-09)

- ✅ Occlusion mask (xseg_1), face-shaped blending (68 landmarks), colour correction, multi-photo identity; tested; see [QUALITY.md](QUALITY.md)
- ✅ Measured cost: about +25 % per swap, +240 MB memory
- 🟡 Colour correction is a **marginal** gain (HyperSwap already matches skin tone); multi-photo likeness gain **not measured**; real hands/glasses **not tested**
- ⬜ Face enhancer (sharpening): not implemented, too slow on CPU
- ⬜ "100 % real" is not achievable with a 256 px model

## Known limitations (stated, not hidden)

1. **CPU real-time**: true per-frame swap is about 1-2 fps; the smooth mode re-projects the newest swapped face, so expression updates at that rate. 25-30 fps is not achieved and not claimed.
2. HyperSwap weights license unconfirmed: development use only, no redistribution.
3. Face selection is by size/centre with tracker lock; it does not recognise a specific person among several.
4. Alignment uses the detector's 5 landmarks; the blend mask follows the face contour and occluders when the optional landmark and xseg models are present, otherwise a plain feathered box.
5. Only 640x640 or smaller detector inputs were tested; very small faces (< ~60 px) are unreliable.

## Test inventory

Run `dotnet test`. Hardware/asset-dependent tests are *skipped* (never silently passed) when the models, sample images or CUDA are absent. Latest result is recorded in [BUILD_AND_DEPLOY.md](BUILD_AND_DEPLOY.md).



