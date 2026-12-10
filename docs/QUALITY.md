# Swap quality

**No face swap is "100 % real".** HyperSwap works on a 256x256 face crop; artifacts, softness and a slightly different look remain, especially on a CPU with the face far from the camera, strong head turns or poor light. This page lists what the app does to reduce them, what each costs, and what was measured.

## What was added

| Feature | What it fixes | Needs | Setting |
|---|---|---|---|
| **Occlusion mask** | Hands, glasses, microphones or hair in front of the face were smeared by the swap. Now they stay in front. | `xseg_1.onnx` (70 MB, optional) | Inference Settings ▸ Swap quality |
| **Face-shaped blending** | The swapped patch ended in a square-ish box. Now it follows the jaw line up to the hairline. | `peppa_wutz.onnx` (the mouth-tracking model) | same |
| **Colour correction** | Matches the swapped skin's tone and brightness to your live skin (CIE Lab mean/spread transfer inside the face mask). | nothing | same |
| **Multi-photo identity** | One photo gives one noisy likeness. Several photos of the same person are embedded and averaged (what FaceFusion does too). | nothing | Face Profiles ▸ Add another photo (up to 8) |

## Measured (CPU, real models, real pipeline)

Test footage: the NASA portrait as target and a second portrait as identity, plus synthetic lighting changes (warm and dim, cool and bright) and a synthetic object over the lower face.

- **Occlusion:** the pixel error inside a solid object placed over the face fell to **0.0** (object kept exactly) from about 1.6 with the swap smeared over it. Visibly: the object stays a crisp rectangle instead of getting warped edges. A flat synthetic rectangle is an easy case; real hands and glasses were **not** tested.
- **Colour:** HyperSwap already matches the target's skin tone well. Mean skin colour difference (CIE Lab ΔE) between the swapped face and the live face was **0.9 to 2.1 without** correction (below the roughly 2.3 that people notice). With correction it ranged **0.7 to 1.5** in one region and was slightly **worse (1.65 to 2.09)** in the cool-bright case for a different region. **Conclusion: a marginal gain; the option is on by default but you will not see a dramatic difference.**
- **Identity:** the ArcFace similarity to the source identity did not drop with the options on (tested).
- **Edge seam:** my seam metric did not show a measurable change. I judged the contour by eye on the saved montage and found it cleaner, but I have no number for it.
- **Multi-photo identity:** the averaging maths, storage and loading are tested. **Whether it improves likeness was not measured**: I only have photos of two different people, so I cannot show a same-person improvement.
- **Cost:** about **+25 % per swap** (A/B, two runs: 555 to 695 ms and 835 to 1033 ms), and about **+240 MB** of memory. On CPU this lowers the swap rate to roughly 0.8 to 0.9 per second in the test session (the machine was busy; earlier quieter runs showed up to 2 per second without these options). Turn options off individually to trade quality for speed.

## What is still not solved

- **Sharpness / resolution.** The 256 px model output is soft when your face fills a large part of the frame. A face enhancer (GFPGAN, GPEN) would sharpen it but is far too slow on this CPU; not implemented.
- **Likeness** depends mostly on the quality of the source photos: sharp, front-facing, even light, neutral expression. More photos help in principle (unmeasured).
- **Large head turns, glare, very low light**: the 68-point landmarks degrade, so the face-shaped mask and mouth tracking fall back to the simpler box mask.
- **Smooth mode** (CPU): the swapped face is refreshed 1 to 2 times per second, so skin and expression lag your real face by 0.3 to 0.7 s. This is the largest remaining visual issue on CPU and is not a mask problem. A GPU is the real fix (not validated).
- Hair, ears and neck are never swapped (only the face region).
