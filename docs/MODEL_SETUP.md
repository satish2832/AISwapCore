# Model setup

The application does **not** bundle any model. The HyperSwap license could not be confirmed (see [MODEL_FEASIBILITY.md](MODEL_FEASIBILITY.md)), so each user downloads the files themselves. Nothing is downloaded automatically.

## Files

Download from the FaceFusion asset repositories on Hugging Face. Each model has a small `.hash` file with its CRC32.

| File | Repo | Size | CRC32 (verified when this project was built) |
|---|---|---|---|
| `hyperswap_1a_256.onnx` | `facefusion/models-3.3.0` | 402,742,682 B | `79e50d4b` |
| `scrfd_2.5g.onnx` | `facefusion/models-3.0.0` | 3,295,067 B | `d0266d7d` |
| `arcface_w600k_r50.onnx` | `facefusion/models-3.0.0` | 174,388,474 B | `1f5fefb8` |
| `xseg_1.onnx` (**optional**: keeps hands, glasses and microphones in front of the face, see [QUALITY.md](QUALITY.md)) | `facefusion/models-3.1.0` | 70,324,286 B | `f207afe3` |
| `peppa_wutz.onnx` (**optional**: mouth tracking / live mouth, see [LIPSYNC.md](LIPSYNC.md)) | `facefusion/models-3.0.0` | 13 MB | published `.hash` |

URL pattern: `https://huggingface.co/facefusion/<repo>/resolve/main/<file>`

```powershell
$dir = "$env:LOCALAPPDATA\HyperSwapStudio\Models"
New-Item -ItemType Directory -Force $dir | Out-Null
$items = @(
  @('models-3.3.0','hyperswap_1a_256'),
  @('models-3.0.0','scrfd_2.5g'),
  @('models-3.0.0','arcface_w600k_r50'),
  @('models-3.0.0','peppa_wutz'),   # optional: mouth tracking
  @('models-3.1.0','xseg_1'))       # optional: occlusion mask
foreach ($i in $items) {
  foreach ($ext in 'onnx','hash') {
    curl.exe -L -o "$dir\$($i[1]).$ext" "https://huggingface.co/facefusion/$($i[0])/resolve/main/$($i[1]).$ext"
  }
}
```

Put all the files (each `.onnx` plus its `.hash`) in one folder (default `%LOCALAPPDATA%\HyperSwapStudio\Models`, or any folder you choose on the **AI Models** page, or set the `HYPERSWAP_MODEL_DIR` environment variable).

## Verify

Open **AI Models** and press **Verify (CRC32)**. Every row should read "OK - CRC32 verified". A row marked "file too small" is a failed download; "CRC32 mismatch" means a corrupt or different file. Re-download it.

## Variants

`hyperswap_1b_256` and `hyperswap_1c_256` have the same size and the same 256x256 interface, and can be selected on the AI Models page. They were **not** tested by this project; compare on your own footage.

## Not required

`2dfan4` (98 MB, about 1 s per call on CPU: too slow) and the xseg / bisenet mask models used by full FaceFusion are **not** used. This app aligns with the detector's 5 landmarks and a feathered box mask.

## Licensing reminder

The FaceFusion code repo shows an OpenRAIL-AS badge, but its `LICENSE.md` contains no terms and the model repo has no license metadata. Treat the weights as **development use only, no redistribution** until the authors confirm terms. This is not legal advice.




