using System.Numerics;
using HyperSwapStudio.Core.Enums;
using OpenCvSharp;

namespace HyperSwapStudio.Core.Models;

public readonly record struct FaceBox(float X1, float Y1, float X2, float Y2)
{
    public float Width => X2 - X1;
    public float Height => Y2 - Y1;
    public float Area => Math.Max(0, Width) * Math.Max(0, Height);
    public Vector2 Center => new((X1 + X2) / 2, (Y1 + Y2) / 2);
    public float IoU(FaceBox o)
    {
        float ix = Math.Max(0, Math.Min(X2, o.X2) - Math.Max(X1, o.X1));
        float iy = Math.Max(0, Math.Min(Y2, o.Y2) - Math.Max(Y1, o.Y1));
        float inter = ix * iy;
        float union = Area + o.Area - inter;
        return union <= 0 ? 0 : inter / union;
    }
}

/// <summary>Raw detector output: box, confidence and the 5 landmarks (eyes, nose, mouth corners).</summary>
public sealed record DetectedFace(FaceBox Box, float Score, Vector2[] Landmarks5);

/// <summary>A face followed across frames. Landmarks are temporally smoothed; Affine maps frame -> 256x256 swap crop (2x3, row-major).</summary>
public sealed record TrackedFace(int TrackId, FaceBox Box, float Score, Vector2[] Landmarks5, double[] Affine, Vector2[]? Landmarks68 = null, MouthState? Mouth = null);

/// <summary>Result of one swap inference: float32 BGR crop (values 0..255) in aligned space.</summary>
public sealed class SwappedCrop : IDisposable
{
    public Mat Crop { get; }
    public int TrackId { get; }
    public long CreatedTimestamp { get; }
    public double InferenceMs { get; }
    /// <summary>Outer-lip points of the TARGET at swap time, in crop coordinates. HyperSwap preserves the target mouth geometry, so this is where the stale swapped mouth sits.</summary>
    public Vector2[]? MouthInCrop { get; }
    /// <summary>Final per-crop blend mask (float 0..1: face shape x not occluded), or null to use the default box mask.</summary>
    public Mat? Mask { get; }
    /// <summary>HyperSwap's own predicted mask output (float 0..1), kept for diagnostics.</summary>
    public Mat? ModelMask { get; init; }
    /// <summary>Optional override alignment template (e.g. Ffhq512 when enhanced by GPEN/GFPGAN).</summary>
    public Vector2[]? AlignmentTemplate { get; init; }
    public SwappedCrop(Mat crop, int trackId, long createdTimestamp, double inferenceMs, Vector2[]? mouthInCrop = null, Mat? mask = null)
    { Crop = crop; TrackId = trackId; CreatedTimestamp = createdTimestamp; InferenceMs = inferenceMs; MouthInCrop = mouthInCrop; Mask = mask; }
    public void Dispose() { Crop.Dispose(); Mask?.Dispose(); ModelMask?.Dispose(); }
}

public sealed record TensorData(float[] Data, int[] Shape)
{
    public static TensorData Create(params int[] shape) => new(new float[shape.Aggregate(1, (a, b) => a * b)], shape);
}

public sealed record TensorMeta(string Name, int[] Shape, string ElementType);

/// <summary>Which CPU cores a CPU-provider session should run on. Only meaningful on hybrid (P-core/E-core) CPUs; ignored elsewhere and by GPU providers.</summary>
public enum CoreClass { Any, Performance, Efficiency }

public sealed record ModelLoadOptions(int IntraOpThreads = 0, bool EnableOptimizations = true, CoreClass Cores = CoreClass.Any);

public sealed record ProviderInfo(ProviderKind Kind, string DisplayName, bool IsAvailable, string Details, string? Error = null);


public sealed record EngineStatus(EngineState State, string Message, bool SourceLoaded, string? ActiveProvider, double InitializationMs);

public sealed record CameraInfo(int Index, string Name)
{
    public override string ToString() => Name;
}

public sealed record CameraSettings(int Index, int Width, int Height, int Fps, string? FilePath = null);

public sealed record FaceProfile(string Name, string Directory, string SourceImagePath, DateTime CreatedUtc);

public sealed record ModelFileStatus(string Name, string Path, bool Exists, long SizeBytes, bool HashVerified, string? Problem);

public sealed record PerformanceSnapshot(
    double CaptureFps, double OutputFps, double InferenceFps,
    double InferenceAvgMs, double InferenceP50Ms, double InferenceP95Ms,
    double EndToEndAvgMs, long DroppedFrames, double CpuPercent,
    double? GpuPercent, double? GpuMemoryMb, double AppMemoryMb, double ModelInitMs,
    double SwapAgeMs = 0, double MouthOpen = 0, double FrameProcessingMs = 0);

public sealed record EngineOptions(
    float DetectionConfidence, FaceSelectionMode Selection, bool Tracking, int DetectionInterval,
    float MaskBlur, int DetectorSize, bool UseSmoothedLandmarks, bool ExpressionTracking = true, bool LiveMouth = true, int ExpressionInterval = 2,
    bool ColorCorrection = true, bool FaceShape = true, bool Occlusion = true,
    float SwapWeight = 0.5f, float Sharpness = 0f, float EnhancerBlend = 0.8f);


public sealed record EngineConfig(string SwapModelName, int SwapThreads, int AuxThreads, EngineOptions Options, string? ModelDirectory = null, string? EnhancerModelName = null)
{
    public static int DefaultSwapThreads(int configured) => configured > 0 ? configured : Math.Clamp(Environment.ProcessorCount / 2, 2, 8);
}

/// <summary>Model-independent settings wrapper used by FaceSwapEngineFactory and engines.</summary>
public sealed record FaceSwapEngineSettings(string ModelName, EngineConfig Config);

/// <summary>Model-independent face-swap request for IFaceSwapEngine.SwapAsync.</summary>
public sealed record FaceSwapRequest(VideoFrame Frame, TrackedFace? TargetFace = null);

/// <summary>Model-independent face-swap output returned by IFaceSwapEngine.SwapAsync.</summary>
public sealed class FaceSwapResult : IDisposable
{
    public VideoFrame Frame { get; }
    public double InferenceMs { get; }
    public string ModelName { get; }
    public FaceSwapResult(VideoFrame frame, double inferenceMs, string modelName) { Frame = frame; InferenceMs = inferenceMs; ModelName = modelName; }
    public void Dispose() => Frame.Dispose();
}




