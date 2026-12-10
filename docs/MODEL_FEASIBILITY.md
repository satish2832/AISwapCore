# MODEL_FEASIBILITY.md — HyperSwap Studio, Phase 1

Date: 2026-12-08. Machine: Intel Core i5-1350P (4P+8E cores, 16 threads), Intel Iris Xe iGPU, no NVIDIA GPU, Windows 11, .NET SDK 10.0.401.

Legend: **[VERIFIED]** = measured or read from a primary source in this session. **[UNVERIFIED]** = secondary source or not testable here. **[NOT TESTED]** = needs hardware or work we haven't done.

## 1. Verdict

| Question | Answer |
|---|---|
| Is the model runnable from C#, no Python? | **Yes [VERIFIED]**. Standard ONNX, opset 15, no custom ops. Loads and runs in ONNX Runtime from .NET. |
| Does it run on this i5 CPU? | **Yes, but only ~1 swap/s [VERIFIED]**. Far below the 5–10 FPS target in the spec. |
| Is there a faster path on this machine? | **DirectML on the Intel iGPU: ~6.7 swaps/s on the model alone [VERIFIED, inference only]**. Needs your approval (see §8). |
| Does CUDA work on an RTX 5070? | **Unknown [NOT TESTED]**. Official ORT CUDA packages have had Blackwell (sm_120) problems. See §6. |
| License for the weights? | **Unresolved [UNVERIFIED]**. No license on the model repo. See §2. **Blocker for redistribution.** |

Phase 1 does **not** show the full face-swap pipeline works end to end. It shows the swap network runs and how fast. Detection, alignment, embedding and paste-back were not run (Phase 4). Image quality is untested.

## 2. Exact model and license

**Model:** `hyperswap_1a_256` (variants `1b` and `1c` exist), distributed as ONNX in the FaceFusion asset repo `facefusion/models-3.3.0` on Hugging Face. FaceFusion 3.3.0 defines it as type `hyperswap`, template `arcface_128`, size 256×256, mean/std 0.5 [VERIFIED, read from `face_swapper.py` at tag 3.3.0].

| File | Bytes | CRC32 (matches published `.hash`) | SHA-256 |
|---|---|---|---|
| hyperswap_1a_256.onnx | 402,742,682 | 79e50d4b ✔ | C0E98A8A03A238F461ED3D2570E426B49F46745EE400854A60DCEEB70C246ADD |
| scrfd_2.5g.onnx | 3,295,067 | d0266d7d ✔ | 2C07342347CEF21A619C49DD5664FB8C09570AE9EDA5BFF3E385C11EAFC45ADA |
| yoloface_8n.onnx | 12,659,761 | f9a0382f ✔ | 821CDBB1E65FBBABDDE7DD0933F754797A343E56FD962729C61FFCEFCD135929 |
| arcface_w600k_r50.onnx | 174,388,474 | 1f5fefb8 ✔ | F1F79DC3B0B79A69F94799AF1FFFEBFF09FBD78FD96A275FD8F0CBBEA23270D1 |

1b and 1c are the same size as 1a (402,742,682). Their internals were not inspected.

**License findings:**
- The FaceFusion **code** repo shows an OpenRAIL-AS badge. Its `LICENSE.md` is only 51 bytes (a title and "Copyright (c) 2026 Henry Ruhs"). **It contains none of the license terms.** [VERIFIED]
- The **model repo** `facefusion/models-3.3.0` has no model card, no license tag, no card metadata. [VERIFIED via HF API]
- A downstream project claims HyperSwap is under "ResearchRAIL". [UNVERIFIED, secondary, not confirmed by the authors]
- Origin and authorship of HyperSwap were attributed to FaceFusion Labs in a search summary only. [UNVERIFIED]

**Conclusion:** I cannot confirm the weights permit your use. OpenRAIL-style licenses typically carry use-based restrictions (e.g. on deception or impersonation), and "Research" variants may forbid non-research use. **Do not redistribute the model or ship it in an installer** until the license is confirmed with the authors. Per your spec, the app will have users fetch the model themselves (MODEL_SETUP.md), which reduces but does not remove the question. This is not legal advice.

## 3. Verified model architecture

Inspected by loading in ONNX Runtime 1.32.0 and parsing the ONNX protobuf directly.

**hyperswap_1a_256** (opset 15, default domain only, 673 nodes)

| Direction | Name | Type | Shape |
|---|---|---|---|
| in | `source` | float32 | [1, 512] (source identity embedding) |
| in | `target` | float32 | [1, 3, 256, 256] (aligned target face crop) |
| out | `output` | float32 | [1, 3, 256, 256] (swapped face) |
| out | `mask` | float32 | [1, 1, 256, 256] (model-predicted mask) |

Ops: Conv 98, Mul 86, Add 73, Reshape 43, Gemm 42, Relu 30, InstanceNormalization 16, ConvTranspose 9, Resize 8, and others. **No custom operators, no non-standard domains.**

Observation: the model has a second `mask` output. FaceFusion 3.3.0 only reads output `[0][0]` and builds masks separately. Whether the `mask` output is usable is untested.

## 4. Full pipeline (from FaceFusion 3.3.0 source)

| Stage | Model | Notes |
|---|---|---|
| Face detection | `scrfd_2.5g` (3.3 MB, dynamic input `[1,3,-1,-1]`, outputs scores/boxes/5 keypoints at 3 strides) or `yoloface_8n` or `retinaface_10g` | SCRFD already yields 5 landmarks, enough for alignment. |
| Landmarks | `2dfan4` / `peppa_wutz` / `fan_68_5` | 68-pt used by FaceFusion for area masks. Optional for us. Not downloaded or tested. |
| Identity embedding | `arcface_w600k_r50` (input `[-1,3,112,112]`, output `[1,512]`) | Source face → 512-d embedding, **L2-normalised** (`normed_embedding`) before feeding `source`. |
| Swap | `hyperswap_1a_256` | Target crop: BGR→RGB, /255, `(x−0.5)/0.5`, NCHW. Output: `x*0.5+0.5`, clip 0–1, RGB→BGR ×255. |
| Masking | `box` (no model), `occlusion` (xseg), `area`, `region` (bisenet) | A box mask needs no model. xseg/bisenet are optional and untested. |
| Paste-back | OpenCV warpAffine + mask blend | Pure OpenCV math, portable to OpenCvSharp. |

Embedding detail: a **single** source embedding is computed once per profile, not per frame. Per frame the cost is detection + one swap.

All steps are standard tensor ops plus OpenCV, so the pipeline is **portable to C# in principle [VERIFIED by reading the source; not yet implemented]**. Alignment uses the `arcface_128` template landmark set from FaceFusion; those coordinates must be copied exactly from its source in Phase 4.

## 5. CPU measurements (this machine) [VERIFIED]

ONNX Runtime 1.32.0 CPU EP, `ORT_ENABLE_ALL`, sequential, 3 warm-ups, random inputs of the correct shape. Inference only: no pre/post-processing, no detection, no blending, no camera. Other processes were running (Podman Desktop etc.) and the power plan could not be read, so treat as typical-case on a loaded corporate laptop.

| Model | Intra-op threads | Mean | p50 | p95 | Rate |
|---|---|---|---|---|---|
| hyperswap_1a_256 | 4 | 1150 ms | 1158 | 1476 | 0.87/s |
| hyperswap_1a_256 | **8** | **847 ms** | 878 | 1013 | **1.18/s** |
| hyperswap_1a_256 | 12 | 1213 ms | 1197 | 1678 | 0.82/s |
| hyperswap_1a_256 | 16 | 1553 ms | 1572 | 2151 | 0.64/s |
| scrfd_2.5g @640² | 4 / 8 | 58 / 42 ms | 57 / 42 | 77 / 48 | 17 / 24/s |
| arcface_w600k_r50 | 4 / 8 | 504 / 317 ms (high variance, min ~120) | 189 / 303 | 1197 / 594 | one-time per profile |

- Model load: 2.6–4.3 s. Working set ≈ 1.1 GB with hyperswap loaded.
- More threads beyond 8 got **slower** (hybrid P/E cores, oversubscription).
- Realistic CPU frame cost ≈ detection (~42 ms) + swap (~850 ms) + blend ≈ **~0.9–1 s per swapped frame → about 1 FPS.**

**Consequence:** the spec's "5–10 FPS CPU benchmark target" is **not achievable with HyperSwap 1a at FP32 on this CPU**. 256×256 is fixed by the model, so lowering camera resolution does not reduce swap cost. Face tracking only saves the (small) detection cost, not the swap. I have not tried INT8/FP16 quantisation; that changes the model weights (an alteration needing your approval) and may harm quality.

## 6. GPU findings

### DirectML (any DX12 GPU) [VERIFIED for speed, NOT for output quality]

`Microsoft.ML.OnnxRuntime.DirectML` 1.24.4, device 0 = Intel Iris Xe:

| Mean | p50 | min | Rate | First-load time |
|---|---|---|---|---|
| 148.7 ms | 130.4 ms | 126.6 ms | **6.7/s** | **60.6 s** (one-time graph/shader compile; whether it caches across launches is untested) |

That's roughly **7–8× faster than CPU** on the existing hardware, with no extra drivers. Caveats: random-input timing only; numerical agreement with CPU output not checked; the 60 s cold start needs a caching/warm-up strategy; the package is 1.24.4 while the CPU spike used 1.32.0 (DirectML package lags).

### NVIDIA CUDA / RTX 5070 [NOT TESTED, no NVIDIA hardware here, `nvidia-smi` absent]

- Official ORT docs: package `Microsoft.ML.OnnxRuntime.Gpu`; from 1.27 the default build uses **CUDA 13.0**, with separate CUDA 12.8 builds; cuDNN 9.x; cuDNN 8 and 9 builds are mutually incompatible. NuGet currently lists 1.32.0 (also `.Gpu.Windows`). Source: [ORT CUDA EP docs](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
- **Blackwell risk:** In [onnxruntime #26177](https://github.com/microsoft/onnxruntime/issues/26177) a maintainer said the 1.23.0 GPU package shipped only PTX for sm_120 (built for `90a-real`), so JIT failed on some kernels on an RTX 5090 laptop GPU. The workaround was building ORT from source with `CMAKE_CUDA_ARCHITECTURES=120`. The thread names **no official release that fixes this**. Other reports say the stock wheel silently falls back to CPU on RTX 50 cards. One third-party claim that ORT 1.28+ has native sm_120 support is **unconfirmed**.
- I did not inspect the shipped binaries of 1.32 for sm_120 kernels.

**Conclusion:** CUDA on the RTX 5070 is plausible but **cannot be promised**. It must be validated on the real machine with the exact package, and a session-created-but-fell-back-to-CPU case must be detected (check the provider actually used, not just that the call succeeded). DirectML is a likely fallback on that machine too.

## 7. Dependencies required

- .NET 10, WPF (Windows only).
- `Microsoft.ML.OnnxRuntime` (CPU), optional `.DirectML`, optional `.Gpu`. Do not reference more than one of these in the same app project, because they ship colliding native `onnxruntime.dll`. Needs a design (separate provider assemblies/native folders or runtime probing) in Phase 2/5.
- `OpenCvSharp4` + `OpenCvSharp4.runtime.win` (spike used `OpenCvSharp4.Windows`, which also pulled `WpfExtensions` and raised .NET Framework compatibility warnings).
- Models: hyperswap_1a_256 (403 MB), arcface_w600k_r50 (174 MB), scrfd_2.5g (3 MB), optionally yoloface_8n. Disk ≈ 580 MB; RAM ≈ 1.1 GB for swap alone.
- No Python needed. Not required so far: custom op libraries.

## 8. Decisions I need from you

1. **License.** OK to proceed on development use while the license is unresolved, with no redistribution? Or do you want to contact the authors first?
2. **CPU speed.** CPU HyperSwap is ~1 FPS. Options: (a) accept CPU as a correctness/fallback mode only; (b) add **DirectML** as an extra provider (not a model substitution, same HyperSwap model; ~7 FPS inference on this iGPU, and runs on the RTX 5070 too); (c) try quantised weights (alters the model, needs approval); (d) a different, lighter swap model (this would replace HyperSwap and needs your explicit approval).
3. **Provider list.** The spec names CPU + CUDA only. Adding DirectML is a spec change. Recommended: CPU, DirectML, CUDA, all behind `IInferenceProvider`.

## 9. What is not proven yet

- Output correctness and visual quality of any swap (no real face ever went through the model).
- CPU vs DirectML numerical equivalence.
- 1b/1c variants, 2dfan4, xseg, bisenet models.
- Behaviour on battery/other power plans, and long-running thermal throttling.
- Any CUDA behaviour.

## 10. Reproducing

Spike code lives in `research/spike` (CPU) and `research/spike_dml` (DirectML); models in `research/models`; fetched FaceFusion sources in `research/raw`. These are throwaway and not part of the product solution. Commands: `Spike inspect <onnx>`, `Spike bench <onnx> <threads> <runs>`.

## 11. Addendum: what implementation confirmed or changed (2026-12-08)

Decisions taken after this report: development use only (no redistribution); HyperSwap kept (no substitution); CPU first. DirectML was **not** adopted.

**Confirmed**
- The full pipeline runs from C#: SCRFD detector + ArcFace embedder + HyperSwap 1a + FaceFusion-equivalent alignment/blend, no Python. An integration test shows identity actually transfers (similarity of the swapped face to the *source* identity exceeds similarity to the original *target* by more than 0.15) and that pixels outside the face are bit-identical.
- All model hashes still verify (CRC32) when run through the app's own checker.

**Corrected / refined**
- Section 5's CPU numbers depend heavily on machine load. The same isolated benchmark gave 847 ms earlier and 1575 to 1623 ms later with about 50% background CPU use from other programs.
- **Hybrid-CPU placement is a large effect.** Pinning ONNX Runtime's threads to the P-core logical processors gave 715 ms versus 1623 ms for the same benchmark at the same load (2.3x), and much lower variance. The app now does this automatically (swap on P-cores, detector/embedder on E-cores). More threads than P-core threads was slower.
- Inside the real app, running on CPU: 457 ms average swap, 2.1 swaps/s, 8.5 fps output, 36 ms end-to-end latency (quiet machine); 870 ms, 1.1 swaps/s, 5.9 fps (busier machine). The output frame rate is higher than the swap rate only because of "smooth mode" (the newest swapped face is re-projected on each frame; expressions refresh at the swap rate). True per-frame swapping on this CPU is about 1 to 2 fps.
- Face detection every frame competes with the swap for CPU (detector 110 to 250 ms under load, slowing the swap to about 2 s). The app detects every 3rd frame and follows the face between detections with optical flow (3 to 5 ms per frame).

**CUDA**
- Built the GPU flavor in a scratch folder (ORT 1.32.0 `Microsoft.ML.OnnxRuntime.Gpu.Windows`): the package contains `onnxruntime_providers_cuda.dll` (186 MB). On a machine with no NVIDIA software, loading it fails with *"depends on cublasLt64_13.dll which is missing"*, i.e. the 1.32.0 GPU package needs the **CUDA 13** runtime. The app handled this correctly (Auto fell back to CPU; explicit GPU mode asked for confirmation). This does **not** show it works on an RTX 5070; Blackwell (sm_120) support in the shipped package remains unverified.

## Sources

- [FaceFusion repo](https://github.com/facefusion/facefusion) (code, LICENSE.md stub)
- [facefusion/models-3.3.0 on Hugging Face](https://huggingface.co/facefusion/models-3.3.0) (model files, no license/card)
- [FaceFusion face-swapper docs](https://docs.facefusion.io/usage/cli-arguments/processors/face-swapper)
- [ORT CUDA execution provider docs](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- [onnxruntime issue #26177 — Blackwell sm_120](https://github.com/microsoft/onnxruntime/issues/26177)
