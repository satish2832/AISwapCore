# AlphaFace Feasibility Analysis (Phase 1)

**Date:** 2026-12-10  
**Official Repository:** `https://github.com/andrewyu90/Alphaface_Official` (branch `main`, last updated `2026-11-29`)  
**Paper:** Yu et al., *"AlphaFace: High Fidelity and Real-time Face Swapper Robust to Facial Pose"* (`arXiv:2601.16429`)  
**Local Machine Checked:** Windows 11 x64, 16 logical cores (6 P-core + 10 E-core threads), Intel(R) Graphics (DX12), no NVIDIA GPU, .NET 10 SDK (`10.0.300`), Python `3.12.10` (`torch`, `PIL`, `numpy` present; `onnx`/`onnxruntime` not installed in Python).

Legend: **[VERIFIED]** = inspected directly from the official GitHub repo or live HTTP/tool checks · **[ESTIMATED]** = computed from inspected layer dimensions · **[UNCONFIRMED]** = missing explicit author confirmation.

---

## 1. Executive Verdict

| Area | Status | Summary |
|---|---|---|
| **Pretrained weights available?** | **Yes [VERIFIED]** | Official Google Drive links (`alphaface_demo.pt` and `arcface_w600k_r50_pytorch.pt`) return HTTP 200; `Models/emp.npy` (1,048,704 B) is in the GitHub repo. |
| **Official ONNX model available?** | **No [VERIFIED]** | Repo has 0 releases and no `.onnx` files. Third-party ONNX conversions exist (mentioned in Issue #3), which must **not** be used unverified. |
| **ONNX export feasible from official `.pt`?** | **Yes [VERIFIED by code inspection]** | Every op in `Swapper` (`Encoder` + 6× AdaIN residual blocks + `Decoder`) is standard ONNX opset 15–17 (no custom ops, no control flow). Requires a dev-only Python export script (no Python runtime needed in the WPF app). |
| **Model weight license & commercial use** | **BLOCKER [VERIFIED / UNCONFIRMED]** | Code is MIT, **but weights have no explicit license**, training datasets (FFHQ/LPFF) and `dataset/data_loader.py` are **CC BY-NC / CC BY-NC-SA 4.0**, InsightFace `arcface_w600k_r50` is **non-commercial research only**, and GitHub Issue #3 asking the author to confirm weight terms is **unanswered**. **Commercial use and weight redistribution are blocked.** |
| **Real-time performance on CPU-only laptop** | **HIGH RISK [ESTIMATED]** | `Swapper` contains **12 × `Conv2d(1024, 1024, 3×3)` at `64×64`** (~463+ GFLOPs per frame; ~135M+ parameters — ~25× more compute than HyperSwap). Real-time CPU inference is **very unlikely** (estimated multi-second latency on CPU); likely needs a dedicated NVIDIA GPU (or possibly slower DirectML on Intel iGPU) to be practical. |

**Recommendation:** **Do NOT proceed to full WPF integration yet.** First confirm whether personal, non-commercial local evaluation is acceptable under the licensing constraints, and run a minimal isolated **Phase 2 validation** (export `Swapper` from official `alphaface_demo.pt` → ONNX, verify PyTorch vs ONNX parity, and measure actual identity quality and CPU/DirectML latency against HyperSwap 1A/1B/1C on identical images).

---

## 2. Repository & Licensing Audit

### Verified License Status
| Asset | Source | License / Status | Commercial Use / Redistribution |
|---|---|---|---|
| Repository source code | `LICENSE` in `andrewyu90/Alphaface_Official` | **MIT License** (`Copyright (c) 2026 Jongmin Andrew Yu`) [VERIFIED] | Permitted for code |
| `dataset/data_loader.py` | File header (lines 1–6) | **CC BY-NC 4.0** (Non-Commercial) [VERIFIED] | **Non-commercial only** |
| Paper & FFHQ / LPFF training datasets | `arXiv:2601.16429`, FFHQ terms | **CC BY-NC-SA 4.0** [VERIFIED] | **Non-commercial only** |
| `alphaface_demo.pt` (Swapper weights) | Google Drive ID `18ZOQB3WmIFnMwi1GqBroFFEOuSNKWpZQ` | **No weight license published**; GitHub Issue #3 (asking for weight terms) is **open with 0 replies** [UNCONFIRMED] | **Blocked** (unconfirmed + NC training data) |
| `Models/emp.npy` (512×512 projection matrix) | Committed in repo (`Models/emp.npy`) | Origin/license **unconfirmed** (same 512×512 `emap` pattern as InsightFace `inswapper`) [UNCONFIRMED] | **Blocked** |
| `arcface_w600k_r50_pytorch.pt` | Google Drive ID `1qc4s6eRQPluma72WFibUnw74GPMAYRtY` | InsightFace WebFace600K pretrained weights (**Non-commercial research only**) | **Non-commercial only** |

### Open GitHub Issues Checked [VERIFIED]
- **Issue #3 (open, 0 comments):** Asks the author to clarify personal non-commercial research permission for `alphaface_demo.pt`, `Models/emp.npy`, and a third-party ONNX conversion (`kodek4/VisoMaster-Fusion`). **Unanswered.**
- **Issue #2 (open, 0 comments):** User asks about missing `vit_b_fr_pgair.pt` referenced in `configs/alphaface_eval_demo.py`. **Confirmed via `eval.py` + `Models/Swapper_AlphaFace.py` line 206:** `build_AlphaFace(config=cfg)` defaults to `new_id_model=False`, so `vit_b_fr_pgair.pt` is **never loaded** during inference; only `arcface_w600k_r50_pytorch.pt` + `Models/emp.npy` are used.
- **Issue #1 (open, 0 comments):** Hugging Face team inviting the author to host weights on Hugging Face. **Unanswered.**

---

## 3. Model Architecture (Inspected from Source)

Files inspected: `Models/Swapper_AlphaFace.py`, `Models/Swapper_Units_AdIN.py`, `Models/arcface_resnet.py`, `eval.py`, `configs/alphaface_eval_demo.py`.

### 3.1 Inference Graph (Two Stages)

1. **Identity Encoder (`ResNet_ID_encoder` — runs ONCE per source profile):**
   - Backbone: `Models/arcface_resnet.py::resnet50()` (`FaceBottleneck`, `[3, 4, 14, 3]`), loaded from `arcface_w600k_r50_pytorch.pt`.
   - Projection (`ema`): `nn.Linear(512, 512, bias=0)` whose weight matrix is loaded from `Models/emp.npy` (`W = emp.T`, so `out = x @ emp`).
   - Normalization: L2-normalized along `dim=1`:
     $$z_{\text{id}} = \frac{\text{ArcFace}_{\text{raw}}(I_{\text{src}}) \cdot E_{\text{emp}}}{\left\|\text{ArcFace}_{\text{raw}}(I_{\text{src}}) \cdot E_{\text{emp}}\right\|_2}$$
   - **Important difference vs HyperSwap:** HyperSwap uses `L2Norm(ArcFace_raw)` directly without `emp.npy`. Also, HyperSwap Studio's existing `arcface_w600k_r50.onnx` already computes `ArcFace_raw` — **Phase 2 must verify numerically whether `arcface_w600k_r50.onnx` matches `arcface_w600k_r50_pytorch.pt` bit-for-bit (or close enough) before reusing it.**

2. **Swapper (`Swapper(512)` — runs EVERY frame):**
   - **Encoder (`Encoder`):**
     - `F.pad(x, (3, 3, 3, 3), mode='reflect')` → `262×262×3`
     - `layer_0`: `Conv2d(3 → 128, k=7, s=1, p=0)` + `LeakyReLU(0.2)` → `256×256×128`
     - `layer_1`: `Conv2d(128 → 256, k=3, s=1, p=1)` + `LeakyReLU(0.2)` → `256×256×256`
     - `layer_2`: `Conv2d(256 → 512, k=3, s=2, p=1)` + `LeakyReLU(0.2)` → `128×128×512`
     - `layer_3`: `Conv2d(512 → 1024, k=3, s=2, p=1)` + `LeakyReLU(0.2)` → **`64×64×1024`**
   - **Identity Fusion (`fusion_layer_0..5` — 6× `Cross_Adaptive_Identity_Injdection_Block`):**
     - Each block is a residual block (`input + OP2(OP1(input, z_id), z_id)`).
     - Each `Operation_Unit` runs:
       1. `Target_Adaptive_Identify_Feature_Feeding_Block`: `Linear(512 → 2048)` split into two `1024`-d vectors (`gamma`, `beta`), each averaged with `AdaIN(vec, z_target)` using spatial mean/std of `z_target`.
       2. `F.pad(1,1,1,1, 'reflect')` → `Conv2d(1024 → 1024, k=3, s=1, p=0)` at `64×64`.
       3. Manual spatial InstanceNorm (`(x - mean) / sqrt(var + 1e-8)`), modulated by `gamma * norm + beta`, plus optional `ReLU` (`OP1` has `ReLU`, `OP2` has none).
   - **Decoder (`Decoder(1024, 3)`):**
     - `Upsample(scale=2, bilinear, align_corners=False)` (`64→128`) → `Conv1(1024→512, k=3, p=1)` + `LeakyReLU(0.2)`
     - `Upsample(scale=2, bilinear, align_corners=False)` (`128→256`) → `Conv2(512→256, k=3, p=1)` + `LeakyReLU(0.2)`
     - `Conv3(256→128, k=3, p=1)` + `LeakyReLU(0.2)`
     - `Conv4_new(128→128, k=3, p=1)` + `LeakyReLU(0.2)`
     - `Conv5_new(128→128, k=3, p=0)` + `LeakyReLU(0.2)` → `254×254×128`
     - `F.pad(3,3,3,3, 'reflect')` → `260×260×128` → `Conv6_new(128→3, k=5, p=0)` → `256×256×3`
     - `Tanh()` → `(x + 1.0) / 2.0` → output in **`[0.0, 1.0]`**.
   - **Training-only modules (NOT needed for inference/export):** `Discriminator`, `VGGPerceptualLoss`, CLIP losses (`train_clip.py`). Note that `eval.py` calls `build_AlphaFace` with default `adv_train=True`, which needlessly constructs `Discriminator` and downloads VGG-16 — an export/inference script should pass `adv_train=False`.

### 3.2 Compute & Size Estimate [ESTIMATED]
- 12 × `Conv2d(1024, 1024, 3×3)` at `64×64`:
  - Parameters: `12 × 9.44M ≈ 113.2M` (+ ~12.6M for `Linear(512, 2048)` × 12 + ~12M Encoder/Decoder ≈ **~138M parameters**, ~550 MB FP32 ONNX).
  - Multiply-adds: `12 × (64 × 64 × 1024 × 1024 × 9) ≈ 463 GFLOPs` (+ Encoder/Decoder ≈ **~500+ GFLOPs per frame**).
  - For comparison, `hyperswap_1a_256` is ~100M params with much smaller bottleneck spatial size (~15–20 GFLOPs) and runs at ~500–900 ms on this CPU and ~72 ms on Intel DirectML. AlphaFace's 64×64×1024 bottleneck is **heavily compute-bound on CPU**.

---

## 4. Tensor, Preprocessing, Alignment, and Postprocessing Specifications [VERIFIED]

| Property | Source Image (`ResNet_ID_encoder`) | Target Crop (`Swapper` input) | Swapper Output |
|---|---|---|---|
| **Tensor Name (recommended ONNX)** | `source_img` (or precomputed `source` `[1, 512]`) | `target` | `output` |
| **Shape / Layout** | `[1, 3, 112, 112]`, `float32`, NCHW | `[1, 3, 256, 256]`, `float32`, NCHW | `[1, 3, 256, 256]`, `float32`, NCHW |
| **Color Channel Order** | **RGB** (`PIL.Image.open`) | **RGB** (`PIL.Image.open`) | **RGB** |
| **Value Range / Normalization** | **`[-1.0, 1.0]`** via `(uint8 / 127.5) - 1.0` | **`[0.0, 1.0]`** via `uint8 / 255.0` *(differs from HyperSwap!)* | **`[0.0, 1.0]`** via `(tanh(x) + 1) / 2` |
| **Embedding Tensor (`source`)** | Output `[1, 512]`, `float32`: `L2Norm(ArcFace_raw @ emp.npy)` | Input `[1, 512]`, `float32` | — |
| **Built-in Mask Output** | None | None | **None** (requires external blend mask + inverse affine paste-back) |

### Face Detection, Landmarks, and Alignment
- **Official repo does NOT include a face detector, aligner, or paste-back code.** `eval.py` assumes `dataset/source/*.png` and `dataset/target/*.png` are already pre-aligned `256×256` face crops.
- **Sample image inspection (`dataset/source/001023.png`, `dataset/target/000004.png`, `output/001023_001393.png`) [VERIFIED]:**
  - All samples are `256×256` RGB crops from FFHQ/LPFF (`dataset/ffhq_lpff/256_small`).
  - The framing is tight on the face (chin near bottom edge, eyebrows around ~30–35% height, eyes around ~40–45%, mouth around ~70–75%).
  - **HyperSwap Studio's existing SCRFD detector (`scrfd_2.5g.onnx`) + 5-landmark similarity aligner** can align both source (`Arcface112V2` @ `112×112`) and target (`ffhq_512` vs `arcface_128` @ `256×256` — exact best template must be verified empirically in Phase 2!).
- **Postprocessing:**
  - Clamp output `[0.0, 1.0]`, multiply by `255.0`, convert RGB → BGR (`CV_32FC3`), and paste back into the camera frame via inverse affine warp with box / face-shape / occlusion masks (reusing `FaceBlender.PasteBack` and `QualityMasks`).

---

## 5. ONNX Export & Runtime Compatibility Assessment

- **Official ONNX:** **Does not exist.**
- **Export feasibility:** **High.** Every op in `Swapper` (`Conv2d`, `LeakyReLU`, `ReLU`, `Linear`, `Pad(reflect)`, `Upsample(bilinear)`, `Tanh`, elementwise math, `ReduceMean`/`ReduceSum`, `Slice`, `Unsqueeze`) is natively supported in ONNX opset 15–17 and ONNX Runtime `1.19+` / `1.24.4` (DirectML) / `1.32.0` (CPU/CUDA).
- **Subtlety in `Adaptive_instance_normalistaion.sigma` (`Models/Swapper_Units_AdIN.py` lines 18–31):**
  - When `y` (`z_target`, shape `[1, 1024, 64, 64]`) is passed to `AdaIN(first_1028, z_target)` where `first_1028` has shape `[1, 1024, 1, 1]`:
    - `self.mu(first_1028)` is `first_1028` itself (`H=W=1`), so `first_1028 - mu(first_1028) == 0`!
    - Thus `AdaIN(first_1028, z_target)` collapses mathematically to `0 + mu(z_target)`!
    - This is an exact quirk of the authors' code (`(first_1028 + mu(z_target)) / 2.0`), **which must be preserved faithfully during ONNX export** (and checked via PyTorch vs ONNX numerical diff) rather than "fixed" without verifying whether the checkpoint was trained with that exact formula.
- **Official `eval.py` CPU incompatibility:** Hardcodes `.cuda()` in `eval.py` and `Models/Swapper_AlphaFace.py`. A standalone dev-only export script must load checkpoints with `map_location='cpu'` and avoid `.cuda()` calls.
- **ONNX Runtime Providers:**
  - **CPU EP (`Microsoft.ML.OnnxRuntime` 1.32.0 / 1.24.4):** Fully compatible at the operator level; expected to be very slow (~500+ GFLOPs/frame).
  - **DirectML EP (`Microsoft.ML.OnnxRuntime.DirectML` 1.24.4):** Compatible in principle (fixed shapes `[1,512]` and `[1,3,256,256]`, standard ops); actual speed on Intel iGPU and numerical parity must be measured in Phase 2.
  - **NVIDIA CUDA EP (`Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.32.0):** Compatible in principle (standard ops); unvalidated here due to no NVIDIA hardware.
- **Third-Party Dependencies:**
  - **Production WPF app:** Zero Python dependencies. Uses only existing `Microsoft.ML.OnnxRuntime*` + `OpenCvSharp4`.
  - **Dev-only one-time export script:** Python 3.12 + `torch` + `numpy` + `onnx` + `onnxruntime` (plus `gdown` or manual browser download of the official Google Drive `.pt` files).

---

## 6. Model URLs & Checkpoints (Official Sources Only)

| File | Official URL | Destination (Dev-Only) |
|---|---|---|
| AlphaFace Swapper checkpoint (`alphaface_demo.pt`) | `https://drive.google.com/file/d/18ZOQB3WmIFnMwi1GqBroFFEOuSNKWpZQ/view?usp=sharing` | Local dev/models folder (never bundled) |
| ArcFace PyTorch weights (`arcface_w600k_r50_pytorch.pt`) | `https://drive.google.com/file/d/1qc4s6eRQPluma72WFibUnw74GPMAYRtY/view?usp=drive_link` | Local dev/models folder (never bundled) |
| Identity projection matrix (`Models/emp.npy`) | `https://raw.githubusercontent.com/andrewyu90/Alphaface_Official/main/Models/emp.npy` | Local dev/models folder (never bundled) |

---

## 7. Blockers & Recommended Smallest Validation Next Step

### Blockers Requiring Your Decision Before Proceeding
1. **Model Weight Licensing (Legal / Policy Blocker):**
   - `alphaface_demo.pt` and `Models/emp.npy` have **no confirmed weight license** (GitHub Issue #3 is unanswered), and the paper/datasets/ArcFace are **non-commercial only**.
   - **Question:** Are you proceeding strictly for **personal, local, non-commercial research/evaluation** (never bundling or redistributing the weights), or do you require a commercially licensed model?
2. **Compute Weight / Real-Time Feasibility Risk:**
   - AlphaFace's `64×64×1024` residual fusion stack (~500+ GFLOPs/frame) is ~25× heavier than HyperSwap. It may be far too slow for real-time webcam use on your current Intel CPU/iGPU machine (even if it runs fast on a future NVIDIA RTX GPU).

### Proposed Smallest Technical Validation (Phase 2 — Isolated, Zero Production Changes)
Before writing any WPF/pipeline integration code:
1. Download the official `alphaface_demo.pt`, `arcface_w600k_r50_pytorch.pt`, and `Models/emp.npy` into `research/alphaface_models/` (dev-only).
2. Run a tiny dev-only Python script to:
   - Inspect `alphaface_demo.pt` keys and parameter count,
   - Verify whether our existing `arcface_w600k_r50.onnx` matches `arcface_w600k_r50_pytorch.pt`,
   - Export `Swapper` to `alphaface_256.onnx` (opset 17) and verify PyTorch vs ONNX max/mean absolute difference (`< 1e-4`).
3. Run an isolated C# diagnostic harness (no changes to the WPF app) on the same test portraits (`lena.jpg → astronaut.png` and `messi5.jpg`) comparing **AlphaFace vs HyperSwap 1A/1B/1C**:
   - Save all 5 required diagnostic images (source, target, aligned target, raw AlphaFace output, final pasted output),
   - Test both `ffhq_512` and `arcface_128` target alignment templates,
   - Measure **ArcFace identity similarity**, visual quality, and **exact CPU + DirectML inference latency (ms/frame)**.
4. Only if Phase 2 confirms both **clearly superior identity quality** AND **acceptable latency** for your hardware, proceed to Phase 3–10 full integration.

---

## 8. Phase 2 Measured Validation Results (2026-12-10) [VERIFIED]

Isolated dev-only scripts: `research/alphaface_export/export_and_verify.py` (Python ONNX export & parity) and `research/alphaface_eval/Program.cs` (C# ONNX Runtime validation harness). Zero production files were modified.

### 8.1 Checkpoint Inspection & ONNX Export
- `alphaface_demo.pt` (1.93 GB) contains keys `['epoch', 'global_step', 'swapper_lr', 'dis_lr', 'swapper', 'discriminator', 'swapper_optimizer', 'discriminator_optimizer']`.
- `swapper` state_dict loaded strictly (`missing=0, unexpected=0`, 68 tensors, **138,578,691 parameters**).
- Exported `research/alphaface_models/alphaface_256.onnx` (**528.9 MB**, opset 17, `onnx.checker.check_model: OK`).
- **ArcFace parity:** Existing `arcface_w600k_r50.onnx` matches `arcface_w600k_r50_pytorch.pt` (`raw_cos = 1.000000`, `raw_max_diff = 0.000008`, `post_emp_cos = 1.000000`). No second ArcFace model is required at runtime; only `emp.npy` (1 MB, `512×512` `float32`) is needed.
- **PyTorch vs ONNX Runtime parity:** `max_abs_diff = 0.000012`, `mean_abs_diff = 0.000000`, `p99 = 0.000002`.
- **CPU vs Intel DirectML GPU parity:** `mean pixel diff = 0.000` (out of 255).

### 8.2 Quality & Latency Benchmark (Identical Images: `lena.jpg → astronaut.png`, `lena.jpg → messi5.jpg`)

| Model | Alignment | `sim(src)` | `sim(tgt)` | Margin (`src - tgt`) | CPU Latency | DirectML GPU Latency |
|---|---|---:|---:|---:|---:|---:|
| `hyperswap_1a_256` (`SwapWeight=0.75`) | `arcface_128` | `0.829` | `-0.047` | `+0.876` | 874 ms (1.1 FPS) | ~72 ms (13.8 FPS) |
| `hyperswap_1b_256` (`SwapWeight=0.75`) | `arcface_128` | `0.843` | `-0.114` | `+0.957` | 747 ms (1.3 FPS) | ~72 ms (13.8 FPS) |
| `hyperswap_1c_256` (`SwapWeight=0.75`) | `arcface_128` | **`0.845`** | `-0.107` | `+0.952` | 769 ms (1.3 FPS) | **~72 ms (13.8 FPS)** |
| `alphaface_256` (neutral `1.0`) | `arcface_128` | `0.822` | `+0.080` | `+0.742` | 6,185 ms (0.16 FPS) | 888 ms (1.13 FPS) |
| `alphaface_256` (neutral `1.0`) | **`ffhq_512`** | `0.825` | `+0.035` | `+0.790` | 6,104 ms avg (0.16 FPS) | **888 ms avg (1.13 FPS)** |
| `alphaface_256` on angled `messi5.jpg` | `arcface_128` / **`ffhq_512`** | `0.729` / **`0.766`** | `0.167` / `0.185` | `+0.562` / `+0.581` | ~6,003 ms | — |

### 8.3 Diagnostic Artifacts Saved (`research/alphaface_validation/`)
- `01_source.png`, `02_target.png`, `03_aligned_target.png`, `04_raw_alphaface_output.png`, `05_final_swapped_output.png`
- `parity_pt_sample.png`, `parity_ort_sample.png` (official extreme side-pose sample)
- `comparison_montage.png` (side-by-side HyperSwap 1A/1B/1C vs AlphaFace `128` and `FFHQ`)

### 8.4 Key Conclusions from Phase 2
1. **Alignment:** `ffhq_512` is measurably better than `arcface_128` for AlphaFace on both frontal and angled faces.
2. **Visual & Identity Quality:** AlphaFace produces very natural skin texture, lighting, and pose/expression fidelity (notably strong on extreme angles and open mouths), with ArcFace similarity (`0.825`) comparable to HyperSwap 1A (`0.829`) and slightly behind HyperSwap 1B/1C with `SwapWeight=0.75` (`0.843–0.845`). Applying `FaceShapeMask` is recommended to avoid a faint dark artifact near hair bangs seen in raw box-mask paste-back.
3. **Performance Reality Check:** At **6.1 s/frame on CPU (0.16 FPS)** and **888 ms/frame on Intel DirectML iGPU (1.13 FPS)**, AlphaFace is **~8–12× slower than HyperSwap** on this laptop. Real-time per-frame webcam swapping with AlphaFace requires a dedicated **NVIDIA RTX GPU** (or smooth-mode + live-mouth on Intel DirectML at ~1.1 swaps/sec).

