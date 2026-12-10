# Model Comparison Report: HyperSwap 1A / 1B / 1C vs AlphaFace

**Date:** 2026-12-10  
**Hardware:** Windows 11 x64, 16 logical cores (6 P-core + 10 E-core threads), Intel(R) Graphics (DX12 DirectML), no NVIDIA GPU.  
**Independent Identity Evaluator:** `arcface_w600k_r50.onnx` cosine similarity (`sim(src)` = similarity to source photo; `sim(tgt)` = residual similarity to original target; `Margin = sim(src) - sim(tgt)`). Treat ArcFace cosine similarity as a comparative metric, not an absolute percentage of human-perceived likeness.

---

## 1. Quantitative Benchmark (Identical Source & Target Images)

Test pair 1 (frontal): `research/images/lena.jpg` → `research/images/astronaut.png` (512×512)  
Test pair 2 (angled): `research/images/lena.jpg` → `research/images/messi5.jpg`

| Model | Alignment | `sim(src)` (Frontal) | `sim(tgt)` (Frontal) | Margin (`src - tgt`) | CPU Latency | CPU FPS | DirectML GPU Latency | DirectML GPU FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **HyperSwap 1A** (`SwapWeight=0.75`) | `arcface_128` | `0.829` | `-0.047` | `+0.876` | 874 ms | 1.14 | ~72 ms | **13.8** |
| **HyperSwap 1B** (`SwapWeight=0.75`) | `arcface_128` | `0.843` | `-0.114` | **`+0.957`** | 747 ms | 1.34 | ~72 ms | **13.8** |
| **HyperSwap 1C** (`SwapWeight=0.75`) | `arcface_128` | **`0.845`** | `-0.107` | `+0.952` | 769 ms | 1.30 | **~72 ms** | **13.8** |
| **AlphaFace** (neutral `0.50`) | `arcface_128` | `0.822` | `+0.080` | `+0.742` | 6,185 ms | 0.16 | 888 ms | 1.13 |
| **AlphaFace** (neutral `0.50`) | **`ffhq_512`** | `0.825` | `+0.035` | `+0.790` | 6,104 ms | 0.16 | **888 ms** | **1.13** |

*Angled portrait (`lena.jpg → messi5.jpg`):* AlphaFace scored `sim(src) = 0.766` (`ffhq_512`) vs `0.729` (`arcface_128`).

---

## 2. Qualitative & Capability Evaluation

| Metric | HyperSwap 1A | HyperSwap 1B | HyperSwap 1C | AlphaFace |
|---|---|---|---|---|
| **Identity similarity** | Good (`0.829`) | Very strong (`0.843`) | Highest (`0.845`) | Strong (`0.825` neutral; supports `SwapWeight` boost) |
| **Facial details (eyes, nose, lips, jaw)** | Softest of the three; improved by `FaceSharpen` | Crisp eyes, nose & teeth | Sharpest HyperSwap details | Very natural skin texture, shading & lighting; use `FaceShapeMask` to clean crop border near hair bangs |
| **Expression preservation** | Preserves target expression per swap | Preserves target expression per swap | Preserves target expression per swap | Strong expression fidelity including closed eyes and wide open singing mouths |
| **Extreme pose robustness** | Moderate (degrades at steep yaw) | Moderate | Moderate | **Strongest** (specifically trained on LPFF/pose-diverse data; verified on extreme side-pose sample) |
| **Mouth movement (live webcam)** | Real-time on DirectML (~13.8 swaps/s); needs Live Mouth on CPU | Real-time on DirectML (~13.8 swaps/s) | Real-time on DirectML (~13.8 swaps/s) | ~1.1 swaps/s on Intel DirectML (needs Smooth Mode + Live Mouth); real-time requires dedicated NVIDIA GPU |
| **Temporal stability** | High (with `FaceTracker` + same-frame fallback) | High | High | High per-swap consistency; limited by low refresh rate on non-CUDA hardware |
| **Model size on disk** | 384 MB | 384 MB | 384 MB | 529 MB (`alphaface_256.onnx`) + 1 MB (`emp.npy`) |

---

## 3. Visual Evidence Artifacts

All visual outputs generated on identical source/target inputs:
- Side-by-side comparison montage (HyperSwap 1A / 1B / 1C vs AlphaFace `128` and `FFHQ`):  
  `research/alphaface_validation/comparison_montage.png`
- AlphaFace 5-stage diagnostic images:
  - `research/alphaface_validation/01_source.png`
  - `research/alphaface_validation/02_target.png`
  - `research/alphaface_validation/03_aligned_target.png`
  - `research/alphaface_validation/04_raw_alphaface_output.png`
  - `research/alphaface_validation/05_final_swapped_output.png`
- Extreme side-pose singing test (PyTorch vs ONNX parity):
  - `research/alphaface_validation/parity_pt_sample.png`
  - `research/alphaface_validation/parity_ort_sample.png`

---

## 4. Practical Recommendations

- **Intel / AMD iGPU (DirectML) live streaming:** Use **HyperSwap 1C** (or **1B**) with `SwapWeight = 0.75`, `Sharpness = 0.35`, `DetectionInterval = 1` → **~12–13 real swaps/sec** and natural real-time lip-sync & facial expressions.
- **Extreme pose / softer photorealistic texture / future NVIDIA RTX GPU:** Use **AlphaFace** (`alphaface_256`) with `FaceShapeMask = true`. On Intel DirectML (~1.1 swaps/sec), enable **Smooth mode** + **Live mouth**; on a future NVIDIA RTX GPU, disable Smooth mode / Live mouth for true per-frame swapping.
- **CPU-only machine (no DirectML/CUDA):** Use **HyperSwap 1B/1C** with **Smooth mode + Live mouth** (~1.2–2.0 swaps/sec). AlphaFace at 6.1 s/frame is intended for offline evaluation only on CPU.
