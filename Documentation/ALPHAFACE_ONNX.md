# AlphaFace ONNX Export & Runtime Specification

This document describes the verified PyTorch-to-ONNX conversion of **AlphaFace** (`andrewyu90/Alphaface_Official`) for pure C# / ONNX Runtime inference in HyperSwap Studio (no Python runtime dependency).

---

## 1. Conversion Summary

- **Conversion script (dev-only):** `research/alphaface_export/export_and_verify.py`
- **Source checkpoint:** Official `alphaface_demo.pt` (1,932,185,842 bytes) → `ckpt["swapper"]` (`68` tensors, `138,578,691` parameters, loaded with `missing=0, unexpected=0`)
- **Excluded training-only modules:** `Discriminator`, `VGGPerceptualLoss`, `swapper_optimizer`, `discriminator_optimizer`, CLIP loss modules
- **Exported ONNX file:** `alphaface_256.onnx` (`528.9 MB`, FP32, opset 17, constant folding enabled, validated by `onnx.checker.check_model`)
- **Identity projection asset:** `emp.npy` (`1,048,704` bytes, NumPy `float32[512, 512]`, loaded directly in C# by `AlphaFaceEngine.LoadNpyFloat32Matrix`)

---

## 2. Exact Tensor & Preprocessing Specification

| Stage | Tensor / Format | Shape | Channel Order | Value Range |
|---|---|---|---|---|
| **Source image → ArcFace** | `input` (`arcface_w600k_r50.onnx`) | `[1, 3, 112, 112]` (`float32`, NCHW) | **RGB** | `[-1.0, 1.0]` (`pixel / 127.5 - 1.0`), aligned with `Arcface112V2` |
| **Source identity projection** | `source` (`alphaface_256.onnx`) | `[1, 512]` (`float32`) | — | `L2Norm(ArcFace_emb @ emp.npy)` |
| **Target face crop** | `target` (`alphaface_256.onnx`) | `[1, 3, 256, 256]` (`float32`, NCHW) | **RGB** | **`[0.0, 1.0]`** (`pixel / 255.0`), aligned with **`Ffhq512`** |
| **Swapper output** | `output` (`alphaface_256.onnx`) | `[1, 3, 256, 256]` (`float32`, NCHW) | **RGB** | **`[0.0, 1.0]`** (`(tanh(x) + 1) / 2`) → clamp `[0, 1] * 255`, RGB → BGR |

### Key Implementation Details Preserved
1. **ArcFace Equivalence:** Tested `arcface_w600k_r50_pytorch.pt` against HyperSwap Studio's existing `arcface_w600k_r50.onnx` on `sample_src_001023.png`:
   - Raw cosine similarity: **`1.000000`** (`max_abs_diff = 0.000008`)
   - Post-`emp.npy` L2-normalized cosine similarity: **`1.000000`**
   - Because `emp.npy` is a linear projection, L2-normalizing before `emp.npy` cancels out after final L2-normalization, allowing direct reuse of `ArcFaceEmbedder`.
2. **Exact AdaIN Math Preserved:** `Models/Swapper_Units_AdIN.py::Adaptive_instance_normalistaion` is exported verbatim without modifying trained layer semantics.
3. **Target Alignment:** `Ffhq512` outperformed `Arcface128` on both frontal (`0.825` vs `0.822`) and angled (`0.766` vs `0.729`) test portraits.

---

## 3. Verified Numerical Parity

| Comparison | Max Abs Diff | Mean Abs Diff | p99 Diff | Status |
|---|---:|---:|---:|---|
| PyTorch FP32 vs ONNX Runtime CPU (`[0, 1]` scale) | `0.000012` | `0.000000` | `0.000002` | **Verified** |
| ONNX Runtime CPU vs DirectML DX12 (`[0, 255]` scale) | — | `0.000` | — | **Verified** |
| `arcface_w600k_r50_pytorch.pt` vs `arcface_w600k_r50.onnx` | `0.000008` | — | `cos = 1.000000` | **Verified** |

---

## 4. Operator & Execution Provider Compatibility

- **Unsupported operators:** None. All operators (`Pad(reflect)`, `Conv`, `LeakyReLU`, `ReLU`, `Gemm`/`MatMul`, `ReduceMean`/`ReduceSum`, `Sqrt`, `Resize(bilinear)`, `Tanh`, elementwise ops) are standard ONNX opset 17.
- **CPU EP (`Microsoft.ML.OnnxRuntime` 1.24.4 / 1.32.0):** Verified (~6,104 ms/frame on 6 P-core threads; compute-bound due to 12 × `Conv2d(1024, 1024, 3×3)` at `64×64` ≈ 500+ GFLOPs).
- **DirectML EP (`Microsoft.ML.OnnxRuntime.DirectML` 1.24.4):** Verified on Intel(R) Graphics (~888 ms/frame = 1.13 FPS, 5.6 s load, 0.000 mean pixel diff vs CPU).
- **CUDA EP (`Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.32.0):** Standard opset 17, compatible in principle; **not yet validated** due to absence of NVIDIA hardware on the development machine.
