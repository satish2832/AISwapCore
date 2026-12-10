# Lip movement and expression preservation

## 1. What HyperSwap does with expressions (inspected and measured)

HyperSwap's inputs are the **target face crop** (the live frame) and the **source identity embedding** (512 numbers). There is no separate expression or landmark input. The network sees the target's mouth, jaw and eyes in the crop and re-renders them with the source identity, so a swap computed on a frame **carries that frame's expression through**. It cannot be steered or conditioned on expression separately.

Measured on two real photos with opposite mouth states (mouth aspect ratio, MAR, from landmarks; two landmark models agree):

| Target image | Target MAR | Source-identity photo MAR | **Output MAR** |
|---|---|---|---|
| A (open smile) | 0.15 to 0.17 | 0.03 to 0.07 | **0.15 to 0.16** |
| B (closed) | 0.03 to 0.07 | 0.15 to 0.17 | **0.03 to 0.08** |

The output follows the *target*, not the source. Two images are a small sample, but it is consistent in both directions and with the architecture. **Conclusion: no new identity or reenactment model is needed.** A landmark detector alone cannot synthesise a lip-synced face, and none is used to; it only tells the app where the real mouth is.

## 2. The actual problem: swap rate, not model capability

On this CPU a swap takes 0.3 to 0.9 s, i.e. about 1 to 2 swaps per second. In "smooth mode" the newest swapped face is re-projected on every frame, so the **mouth in it is frozen at the moment of the last swap**. Measured with the real pipeline (synthetic speaker, see section 5): correlation between the input mouth opening and the output mouth opening was **0.09 (essentially none)**. Frozen mouth is exactly the artifact the requirement describes.

Options considered:

| Option | Verdict |
|---|---|
| Swap every frame | Mouth is correct, but 1 to 2 fps on this CPU. Available (turn smooth mode off). Realistic only on a fast GPU, which is **not validated**. |
| Warp the stale swapped mouth with landmarks | Rejected. A closed stale mouth stretched open has no teeth or tongue; produces the distortions the requirement forbids. |
| Lip-sync / reenactment network | Not evaluated: no compatible model in this stack, and none could run per frame on this CPU. Needs approval and a separate feasibility study. |
| **Live mouth (implemented)** | Blend the speaker's *real* mouth region from the current frame over the swapped face. |

## 3. Live mouth (what is implemented)

Pipeline per frame (smooth mode, CPU default):

```
frame -> SCRFD detect / optical-flow track -> 68 landmarks (peppa_wutz every 2nd frame, optical flow between)
      -> One-Euro smoothing -> mouth state (opening, width, smile, jaw)
      -> composite newest swapped face
      -> live mouth: mask = hull(live mouth now) UNION hull(where the stale swapped mouth sits), dilated + feathered
                      replaced by the live pixels, skin-tone matched to the swapped skin around the mask
      -> output
```

- The **stale swapped mouth position is known exactly**: HyperSwap preserves the target's mouth geometry, so the app records the target's lip points at swap time and projects them through the current alignment. Closing your mouth therefore leaves no ghost of the old open mouth.
- Real pixels are used, so **teeth, lips and tongue are never synthesised or warped**.
- Landmarks are smoothed with a One-Euro filter (heavy smoothing when still = no flicker; light when moving fast = no lag), held for up to 5 frames if the landmark model is unsure, then dropped.
- It never reveals an unswapped face before the first swap exists: that case is still pixelated.

**Trade-off (important):** the *mouth region itself is the speaker's real mouth*. The swapped identity covers the rest of the face. Viewers see the speaker's lip and teeth shape. If hiding the speaker's mouth matters, turn live mouth off and accept a frozen mouth on CPU, or use per-frame swapping on hardware that can do it.

Settings: *Inference Settings ▸ Expression and lip-sync* (track expression, live mouth, landmark interval). Requires the optional `peppa_wutz.onnx` (see MODEL_SETUP.md); without it the app works as before and says so.

## 4. Cost (measured, i5-1350P, concurrent with a running swap)

Landmark model: `peppa_wutz` (13 MB). The heavier `2dfan4` (98 MB) was rejected: about 1000 ms per call on E-cores and about 290 ms on P-cores in isolation, versus 13 to 23 ms for `peppa_wutz`. In the full loop the landmarker cost about 120 ms per frame under swap load, so it runs every 2nd frame with optical-flow propagation:

| Fast loop (detect/track + composite) | ms per frame |
|---|---|
| No mouth tracking | about 38 to 52 |
| Landmarker every frame | about 183 |
| **Landmarker every 2nd frame + flow (shipped)** | **about 67 to 78** |

Timings vary run to run by about 30 % on this machine because of background load.

## 5. Test results

The "speaker" is a **synthetic video**: the NASA portrait with a dark mouth opening drawn at a known size over time. Opening follows a speech-like script: slow talking, fast talking (2.5 Hz), wide-open hold, closed pause, talking again. The landmark model measures that stimulus faithfully (r = 0.99 with the drawn opening), so it is a valid measuring signal. It is **not** a real person speaking.

Real pipeline, real models, CPU, 512x512, Balanced:

| Run | Input-vs-output mouth correlation | Mean abs error (MAR) | Lag | Output fps | Swap age | End-to-end |
|---|---|---|---|---|---|---|
| Live mouth **off** | **0.09** | 0.099 | n/a | 6.7 | 426 ms | 145 ms |
| Live mouth **on** | **0.95** | **0.030** | **0 frames** | 7.3 | 304 ms | 133 ms |
| Live mouth on, head rotating +/-12 deg in-plane | **0.68 to 0.80** (3 runs: 0.79, 0.80, 0.68) | 0.031 to 0.034 | n/a | 6.4 to 8.3 | 331 to 729 ms | 107 to 245 ms |

(Reproduce: `dotnet test --filter LipSyncTests`; the numbers are printed in the test output.)

### Your scenario list

| Scenario | Status |
|---|---|
| 1 Speaking slowly | Tested (synthetic, 0.6 Hz) |
| 2 Speaking quickly | Tested (synthetic, 2.5 Hz) |
| 3 Opening wide | Tested (synthetic hold) |
| 4 Smiling while speaking | **Not tested.** Smile is measured (mouth-corner lift) but there is no smiling test footage |
| 5 Closing the mouth | Tested (synthetic closed pause; no ghost mouth) |
| 6 Turning the head | **Partly.** In-plane rotation +/-12 deg tested (r = 0.68 to 0.80 over three runs, lower than 0.95 and varying with machine load). Real yaw/pitch turns **not tested**; 68-point landmarks degrade at large angles |
| 7 Multiple sessions | One run contains two separate speaking sessions; repeated start/stop with the real engine is covered by session tests. No long multi-session real-speaker test |

## 6. Acceptance: not yet met

Your criterion is that the mouth visibly follows a real speaker in actual webcam tests. **That has not been done**: I did not film a person, and I did not view your camera. The numbers above show the mechanism works on a controlled stimulus. To run the real test:

1. Dashboard: choose your camera and a profile, **Start processing**, and open the **Output window**.
2. Speak slowly, fast, open wide, smile, close, turn your head, over several sessions.
3. Watch **Mouth opening (live)** on the Dashboard (the live measurement of your mouth; it should rise and fall as you speak) and compare your mouth with the Output window. **Swapped-face age** is how stale the swapped part of the face is (typically 300 to 700 ms on CPU), **End-to-end latency** is camera-to-output delay.
4. Things to look for and report: a visible seam or colour step around the mouth, a ghost of an old mouth, flicker when the mouth is still, loss of the mouth when you turn.

## 7. Audio and synchronisation

- The app **never reads, writes or delays audio**. The microphone goes straight to OBS, so the original audio is preserved bit for bit.
- Every frame carries its capture timestamp. Video reaches the output about **105 to 245 ms** (measured end-to-end inside the app) after capture, and about one more frame through OBS Window Capture. Audio is not delayed, so voice will lead the picture by that amount.
- Strategy: the OBS page shows the measured latency and the **Sync Offset** to set on your microphone in OBS (Audio Mixer ▸ Advanced Audio Properties). This delays audio inside OBS to match. The figure is measured inside the app; **the real lip-voice offset (including OBS capture and display) was not measured** and may need a manual nudge by eye.
- Stale frames are dropped, not queued (latest-frame-wins), so latency does not accumulate; drops are counted on the Dashboard.

## 8. Known limitations

- Mouth region is the speaker's real mouth (section 3 trade-off); a colour or lighting mismatch between the swapped skin and your skin shows as a soft edge.
- Eyes, eyebrows and head pose of the swapped part still refresh at the swap rate (1 to 2 per second on CPU). Only the mouth region is live. Head position follows every frame (tracking), but expressions of the upper face lag by the swap age.
- Large head turns, strong glasses glare, hands in front of the mouth and low light degrade the landmarks; the app then holds the last mouth for up to 5 frames and falls back to the swapped mouth.
- GPU: expected to make live mouth unnecessary by swapping every frame; **not validated** (no NVIDIA hardware).
- The optional landmark model's license is unconfirmed, like the others: development use only.

