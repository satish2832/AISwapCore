# OBS Studio setup

HyperSwap Studio gives OBS its video through a **borderless output window** that you capture with *Window Capture*. This is **not a virtual camera**: apps like Zoom or Teams cannot pick it as a camera by themselves. (A virtual-camera output is a possible future extension; the design keeps output separate from capture.)

## 1. Output window (video)

1. In HyperSwap Studio, start processing, then click **Output window** (Dashboard) or **Open / close output window** (OBS page).
2. The window titled **HyperSwap Output** contains only the processed video: no controls, no overlays, no text. Its size equals the output resolution you set in *Video Settings* (exact pixels, independent of Windows display scaling).
3. In OBS: **Sources ▸ + ▸ Window Capture**.
4. *Window*: choose `[HyperSwapStudio.WPF.exe]: HyperSwap Output`.
5. *Capture Method*: **Windows 10 (1903 and up)**. Untick **Capture Cursor**.
6. Set the OBS Base (Canvas) resolution to the same size as the output window, or scale the source.
7. Keep the output window open and **not minimised** (other windows may cover it with the Windows 10 capture method). Closing it ends the source.

When processing stops, the output window goes black so no stale face stays visible.

## Audio and lip sync

The app never touches your microphone; OBS captures it directly, so the original audio is unchanged. Video arrives later than audio by the app's end-to-end latency (shown on the Dashboard and, as a suggested value, on the OBS Integration page). In OBS: Audio Mixer ▸ ⚙ ▸ **Advanced Audio Properties** ▸ set your microphone's **Sync Offset (ms)** to that value, then fine-tune by eye/ear. Details: [LIPSYNC.md](LIPSYNC.md).

## 2. OBS control (optional): WebSocket

1. OBS: **Tools ▸ WebSocket Server Settings** ▸ *Enable WebSocket server*. Note the port (default 4455) and set a password.
2. HyperSwap Studio ▸ **OBS Integration**: host (`127.0.0.1` for the same PC), port, password ▸ **Connect**.
3. You can then list scenes, switch scene, and start/stop streaming. **Start streaming asks for confirmation** and uses OBS's own stream settings.

The password is stored encrypted for your Windows account only (DPAPI), never in plain text, and is never logged. The connection is plain `ws://` (OBS's default), so use it on the same PC or a trusted network only.

Protocol: obs-websocket v5 (OBS 28+), `obswebsocket.json` sub-protocol, SHA-256 challenge authentication, requests `GetSceneList`, `GetCurrentProgramScene`, `SetCurrentProgramScene`, `StartStream`, `StopStream`, `GetStreamStatus`.

## Verification status

- Output window: verified (clean, exact-size window with the swapped face; no UI elements).
- WebSocket client: verified against a protocol-faithful fake server (authentication, wrong password, scene list/switch, streaming, error responses, unreachable host).
- **Not yet verified: capturing the window inside a real OBS, and the WebSocket against a real OBS.** Treat both as untested until you have tried them.

