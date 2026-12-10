# Troubleshooting

Logs: **Logs** page, or `%LOCALAPPDATA%\HyperSwapStudio\Logs\hyperswap-YYYYMMDD.log` (Application Settings ▸ Open log folder). Raise the level to *Debug* in Application Settings for more detail.

| Symptom | Cause / fix |
|---|---|
| Dashboard says model files missing, Start fails with "Required model files are not ready" | Follow [MODEL_SETUP.md](MODEL_SETUP.md). Check the folder on the **AI Models** page and press *Verify (CRC32)*. |
| "file too small" or "CRC32 mismatch" for a model | Incomplete or corrupted download. Delete and re-download that file and its `.hash`. |
| "Select a source face profile first" | Import a photo on **Face Profiles** and choose it on the Dashboard. |
| Import says "No face was detected" | Use a larger, sharper, front-facing, well-lit photo (shorter side at least 128 px, face at least about 96 px). Only the largest face is used. |
| No cameras found | Close other apps using the camera (Teams, Zoom, OBS, Camera app). Windows Settings ▸ Privacy & security ▸ Camera: allow desktop apps. Press *Detect cameras* (Camera Settings). Detection cannot run while the app is already using the camera. |
| Camera "could not be opened" | Same as above, or the chosen resolution/FPS is unsupported by the camera; try 640x480 at 30. |
| Camera status "lost - reconnecting" | The camera stopped delivering frames; the app retries with back-off. Re-plug it if it does not return. (Recovery is implemented but not tested with a physically unplugged camera.) |
| Output is slow (1-2 swaps/s, a few fps) | Expected on CPU, see [CPU_SETUP.md](CPU_SETUP.md). Close heavy background apps, use *Low Latency*, lower *Processing width*. Check *Swaps / second* and *Inference avg* in the Performance Monitor. |
| Swapped face is blurred/pixelated at the start | By design: a face with no swapped version yet is pixelated so an unswapped face is never shown. It clears after the first swap (about 1 s). |
| Face flickers or is not detected when far from the camera | Raise detector size (Quality preset), lower *Detection confidence*, or move closer. Faces smaller than about 60 px are unreliable. |
| Expression lags behind my face | Smooth mode refreshes the face only about 1-2 times per second on CPU (see README). Turn it off in Video Settings for true per-frame swaps at a much lower frame rate. |
| "NVIDIA GPU: not available" | Expected on the CPU build. See [NVIDIA_GPU_SETUP.md](NVIDIA_GPU_SETUP.md). The app still runs on CPU. |
| Prompt: "NVIDIA GPU mode was selected but is unavailable. Fall back to CPU?" | The GPU provider failed to load the real model (message lists the reason). Choose *Yes* to continue on CPU, or fix the CUDA/cuDNN/driver setup. |
| GPU message mentions "no kernel image" / "PTX" | The ONNX Runtime build lacks kernels for your GPU architecture (known issue class on RTX 50-series). See the Blackwell section in NVIDIA_GPU_SETUP.md. |
| GPU message mentions "out of memory" | Close other GPU applications or use CPU. |
| OBS: "Could not reach OBS" | OBS not running, WebSocket server disabled, wrong host/port. OBS ▸ Tools ▸ WebSocket Server Settings. |
| OBS: "refused the connection (wrong password?)" / "requires a password" | Re-enter the password on the OBS page. |
| OBS dialog "Failed to start streaming. Starting the output failed" (or the same message in this app's OBS page) | OBS itself cannot go live, not a connection problem. In OBS: **Settings ▸ Stream** and set a service plus stream key (or Custom RTMP server). OBS's log (`%APPDATA%\obs-studio\logs`) shows `Stream output type 'rtmp_output' failed to start!` when no destination is configured. To test without streaming use *Start Recording*. |
| OBS preview is empty / "You don't have any sources" | Add the video: Sources ▸ + ▸ Window Capture ▸ `[HyperSwapStudio.WPF.exe]: HyperSwap Output` (see OBS_SETUP.md). The output window must be open (Dashboard ▸ Output window) and processing started. |
| OBS Window Capture shows black | Use capture method *Windows 10 (1903 and up)* and keep the output window open and not minimised. |
| Settings reset to defaults | The settings file was corrupt; a backup was written next to it as `settings.json.corrupt`. |
| App will not start | Check the log. Requires Windows x64. Framework-dependent builds need the .NET 10 Desktop Runtime. |
| Unexpected error dialog | The error is logged; the app keeps running. Include the log (it contains no images, embeddings or passwords) when reporting. |

## Collecting diagnostics

1. Application Settings ▸ Log level ▸ Debug ▸ Save, reproduce the problem.
2. Open the log folder and attach the newest `hyperswap-*.log`.
3. Include the Performance Monitor summary line and your CPU model.
