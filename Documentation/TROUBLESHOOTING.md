# Troubleshooting Guide

## Model & Startup Issues

### "Model unavailable" or `ModelMissingException`
- Open **AI Models** (or **Inference Settings**) and check which file is listed as missing.
- **HyperSwap 1A/1B/1C requires:** `hyperswap_1a/1b/1c_256.onnx`, `scrfd_2.5g.onnx`, `arcface_w600k_r50.onnx`.
- **AlphaFace requires:** `alphaface_256.onnx`, **`emp.npy`**, `scrfd_2.5g.onnx`, `arcface_w600k_r50.onnx`.
- Ensure all files are in the folder shown on **AI Models** (default `%LOCALAPPDATA%\HyperSwapStudio\Models`) and click **Verify (CRC32)**.

### "DirectML GPU: not available" / Running Slowly on CPU
- You are running a CPU-only build (`-p:OnnxRuntimeFlavor=Cpu`). Launch the DirectML build (`artifacts\publish-directml\HyperSwapStudio.WPF.exe`) or rebuild with default DirectML (`dotnet build HyperSwapStudio.slnx -c Release`).
- On the **Dashboard**, verify the top provider chip turns **green** (`Provider: DirectML GPU (DX12)` or `NVIDIA GPU`).

### CUDA Initialization Fails on NVIDIA Machine
- Ensure CUDA 13 (`cublasLt64_13.dll`) and cuDNN 9 DLLs are installed and on `PATH`, and that you built with `-p:OnnxRuntimeFlavor=Gpu`.
- If CUDA fails, choose CPU fallback when prompted, or use the **DirectML** build which runs on NVIDIA DX12 GPUs without CUDA dependencies.

---

## Swap Quality, Lip-Sync & Rendering Issues

### Swapped Face Looks Weak or Still Resembles Your Own Face
1. Switch **Face Swap Model** to **HyperSwap 1C** (or **AlphaFace**) in **Inference Settings**.
2. Set **Identity strength (`SwapWeight`)** to **`0.75–0.85`** and **Face sharpness** to **`0.35`**.
3. Turn off **Occlusion** if glasses, beard/mustache, or room shadows are causing `xseg_1` to cut holes in the swap.
4. On **Face Profiles**, click **Add another photo** to add 2–4 clear, well-lit, front-facing photos of the same person (the embeddings are averaged for noticeably stronger likeness).

### Swapped Mouth Not Talking / Expressions Frozen
- Check **Swaps / second** on the **Dashboard**:
  - If running **HyperSwap on DirectML GPU**, it should show **~10–14 swaps/sec**. If it shows ~1 swap/sec, confirm the provider chip says **DirectML GPU (DX12)** (not **CPU**).
  - If running **AlphaFace on Intel DirectML (~1.1 swaps/sec)** or **HyperSwap on CPU (~1–2 swaps/sec)**, open **Video Settings** → enable **Smooth mode**, and **Inference Settings** → enable **Live mouth** (requires `peppa_wutz.onnx`) so speech follows your mouth in real time between swaps.

### Faint Dark Line Near Hair Bangs (AlphaFace)
- Open **Inference Settings** and ensure **Face-shaped blending (`FaceShapeMask`)** is checked (requires `peppa_wutz.onnx`), and keep **Edge feathering (`MaskBlur`)** around `0.18–0.25`.

### Webcam or OBS Issues
- **Camera busy / won't open:** Close other apps using the webcam (Teams, Zoom, Browser, OBS direct webcam source) and click **Refresh** on Dashboard.
- **OBS Window Capture shows black screen:** Click **Output window** on the Dashboard, keep it un-minimized, and select **Windows 10 (1903 and up)** capture method in OBS Window Capture properties.
- **Audio leads video in OBS:** Open the **OBS** page in HyperSwap Studio, read the measured end-to-end latency, and set that millisecond value as **Sync Offset** on your microphone in OBS (`Audio Mixer → Advanced Audio Properties`).
