using HyperSwapStudio.Core.Enums;

namespace HyperSwapStudio.Core.Models;

public sealed class AppSettings
{
    // Camera
    public int CameraIndex { get; set; } = 0;
    public string? CameraFilePath { get; set; }          // optional: use a video file instead of a webcam (testing)
    public int InputWidth { get; set; } = 640;
    public int InputHeight { get; set; } = 480;
    public int InputFps { get; set; } = 30;

    // Output
    public int OutputWidth { get; set; } = 640;
    public int OutputHeight { get; set; } = 480;
    public int OutputFps { get; set; } = 30;
    public bool MirrorOutput { get; set; } = false;

    // Models
    public string? ModelDirectory { get; set; }
    public string ModelVersion { get; set; } = "hyperswap_1a_256";

    // Inference
    public InferenceMode InferenceMode { get; set; } = InferenceMode.Auto;
    public PerformancePreset Preset { get; set; } = PerformancePreset.Balanced;
    public float DetectionConfidence { get; set; } = 0.5f;
    public FaceSelectionMode FaceSelection { get; set; } = FaceSelectionMode.Largest;
    public bool FaceTracking { get; set; } = true;
    public int DetectionInterval { get; set; } = 3;   // detector every Nth frame; optical flow follows the face in between
    public int CpuThreads { get; set; } = 0;          // 0 = auto (physical-ish heuristic)
    public bool ReuseSwappedFace { get; set; } = true; // smooth mode: re-project the latest swapped face between inferences
    public float MaskBlur { get; set; } = 0.18f;
    public float SwapWeight { get; set; } = 0.75f;     // 0..1 FaceFusion balance_source_embedding: 0.5 = neutral, 0.75 = strong likeness sweet spot
    public float Sharpness { get; set; } = 0.35f;      // 0..1 luminance sharpening on the 256x256 swapped crop
    public string FaceEnhancer { get; set; } = "none"; // "none" | "gpen_bfr_256" | "gfpgan_1.4"
    public float EnhancerBlend { get; set; } = 0.8f;   // 0..1 blend of enhanced face over raw swapped face
    public bool ExpressionTracking { get; set; } = true; // 68-point landmarks + mouth tracking (needs peppa_wutz.onnx)
    public int ExpressionInterval { get; set; } = 2;   // landmark model every Nth frame; optical flow carries the 68 points in between
    public bool ColorCorrection { get; set; } = true;  // match swapped skin tone/lighting to the live face
    public bool FaceShapeMask { get; set; } = true;    // blend along the face contour (needs peppa_wutz)
    public bool OcclusionMask { get; set; } = true;    // keep hands/glasses/microphones in front of the face (needs xseg_1)
    public bool LiveMouth { get; set; } = true;          // smooth mode: blend the live mouth region over the swapped face so speech is not frozen between swaps
    public int ProcessingMaxWidth { get; set; } = 640; // frames wider than this are downscaled before analysis

    // Profiles
    public string? ActiveProfile { get; set; }
    public string? ProfilesDirectory { get; set; }

    // OBS
    public string ObsHost { get; set; } = "127.0.0.1";
    public int ObsPort { get; set; } = 4455;
    public string? ObsPasswordProtected { get; set; }  // DPAPI (current user), base64. Never plain text.
    public bool ObsAutoConnect { get; set; } = false;

    // Consent
    public bool ResponsibleUseAccepted { get; set; } = false;

    // Logging
    public string LogLevel { get; set; } = "Information";
    public int LogRetainedDays { get; set; } = 7;

    public AppSettings Clone() => (AppSettings)MemberwiseClone();
}





