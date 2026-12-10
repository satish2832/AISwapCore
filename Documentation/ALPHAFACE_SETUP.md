# AlphaFace Setup Guide

> **Non-commercial research / local evaluation only.** AlphaFace weights (`alphaface_demo.pt`, `Models/emp.npy`) have no confirmed commercial license and were trained on CC BY-NC-SA 4.0 datasets (FFHQ/LPFF) with InsightFace `arcface_w600k_r50` (non-commercial research only). Do **not** bundle or redistribute model weights. See [ALPHAFACE_FEASIBILITY.md](ALPHAFACE_FEASIBILITY.md).

---

## Required Model Files

Place these files in your HyperSwap Studio models folder (default: `%LOCALAPPDATA%\HyperSwapStudio\Models`, or any folder configured on the **AI Models** page / `HYPERSWAP_MODEL_DIR`):

| File | Purpose | Size | Source |
|---|---|---:|---|
| `alphaface_256.onnx` | AlphaFace 256×256 Swapper (ONNX opset 17) | ~529 MB | Exported locally from official `alphaface_demo.pt` (see [ALPHAFACE_ONNX.md](ALPHAFACE_ONNX.md)) |
| `emp.npy` | 512×512 `float32` identity projection matrix | 1.0 MB | Official repo: `https://raw.githubusercontent.com/andrewyu90/Alphaface_Official/main/Models/emp.npy` |
| `scrfd_2.5g.onnx` | Face detector + 5 landmarks (shared with HyperSwap) | 3.3 MB | `facefusion/models-3.0.0` (see `docs/MODEL_SETUP.md`) |
| `arcface_w600k_r50.onnx` | 512-d ArcFace embedder (verified `cos = 1.000000` parity with AlphaFace's PyTorch ArcFace) | 174 MB | `facefusion/models-3.0.0` (see `docs/MODEL_SETUP.md`) |
| `peppa_wutz.onnx` *(optional)* | 68-point landmarks for face-shaped contour mask & live mouth | 13.8 MB | `facefusion/models-3.0.0` |
| `xseg_1.onnx` *(optional)* | Occlusion mask (hands/glasses/microphones) | 70.3 MB | `facefusion/models-3.1.0` |

> Note: `vit_b_fr_pgair.pt` referenced in AlphaFace's demo config is **not** used at inference and is not required.

---

## Step-by-Step Setup

### 1. Obtain the Official PyTorch Checkpoint & `emp.npy`
- Download `alphaface_demo.pt` (1.93 GB) from the official link in `andrewyu90/Alphaface_Official` (`Readme.md`):  
  `https://drive.google.com/file/d/18ZOQB3WmIFnMwi1GqBroFFEOuSNKWpZQ/view?usp=sharing`
- Download `emp.npy` (1.0 MB) from the official repository:  
  `https://raw.githubusercontent.com/andrewyu90/Alphaface_Official/main/Models/emp.npy`

### 2. Export `alphaface_256.onnx` (One-Time Dev Utility)
The WPF application requires **no Python at runtime**. Run the dev-only export script once to produce `alphaface_256.onnx`:
```powershell
python research\alphaface_export\export_and_verify.py
```
See [ALPHAFACE_ONNX.md](ALPHAFACE_ONNX.md) for full export details and numerical-parity verification.

### 3. Copy to the Models Folder
Copy `alphaface_256.onnx` and `emp.npy` (plus optional `.hash` CRC32 files) into:
```text
%LOCALAPPDATA%\HyperSwapStudio\Models
```

### 4. Select AlphaFace in HyperSwap Studio
1. Open **Inference Settings** (or **AI Models**).
2. Under **Face Swap Model**, select **AlphaFace (non-commercial research)** (`alphaface_256`).
3. Confirm the status indicator reads **`Ready to load (alphaface_256 files present)`** (or verify checksums on the **AI Models** page).
4. Click **Save**, return to **Dashboard**, select a camera + source profile, and click **▶ Start processing**.

---

## Recommended Settings for AlphaFace

- **On Intel/AMD iGPU (DirectML, ~1.1 swaps/sec):**
  - Enable **Smooth mode** (`Video Settings`) and **Live mouth** (`Inference Settings`) so video and speech stay smooth between GPU swaps.
  - Enable **Face-shaped blending** (`FaceShapeMask = true`, uses `peppa_wutz.onnx`) to mask away faint hairline/bang shadows at the crop border.
- **On CPU-only machines (~0.16 FPS / ~6.1 s per swap):**
  - Suitable only for offline/still-image evaluation, not live streaming. Use **HyperSwap 1A/1B/1C** on CPU or DirectML for real-time webcam use.
- **On dedicated NVIDIA RTX GPU (CUDA):**
  - Build/publish with `-p:OnnxRuntimeFlavor=Gpu` (see [NVIDIA_GPU_SETUP.md](NVIDIA_GPU_SETUP.md)) and disable Smooth Mode / Live Mouth once per-frame FPS exceeds ~15–25 FPS.
