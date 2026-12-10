using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Models;

namespace HyperSwapStudio.Application.Services;

/// <summary>Maps persisted settings + performance preset to concrete engine parameters.</summary>
public static class EngineOptionsFactory
{
    public static EngineOptions Create(AppSettings s) => new(
        DetectionConfidence: s.DetectionConfidence,
        Selection: s.FaceSelection,
        Tracking: s.FaceTracking,
        DetectionInterval: s.DetectionInterval,
        MaskBlur: s.MaskBlur,
        DetectorSize: DetectorSizeFor(s.Preset),
        UseSmoothedLandmarks: s.Preset != PerformancePreset.LowLatency,
        ExpressionTracking: s.ExpressionTracking,
        LiveMouth: s.LiveMouth,
        ExpressionInterval: Math.Clamp(s.ExpressionInterval, 1, 6),
        ColorCorrection: s.ColorCorrection, FaceShape: s.FaceShapeMask, Occlusion: s.OcclusionMask,
        SwapWeight: s.SwapWeight, Sharpness: s.Sharpness, EnhancerBlend: s.EnhancerBlend);

    /// <summary>Preset-dependent detector input size (must be a multiple of 32).</summary>
    public static int DetectorSizeFor(PerformancePreset p) => p switch { PerformancePreset.LowLatency => 320, PerformancePreset.Balanced => 480, _ => 640 };

    /// <summary>Frames wider than this are downscaled before analysis; the preset can only lower the user's setting.</summary>
    public static int ProcessingWidth(AppSettings s) => s.Preset == PerformancePreset.LowLatency ? Math.Min(s.ProcessingMaxWidth, 480) : s.ProcessingMaxWidth;

    public static EngineConfig CreateConfig(AppSettings s, int auxThreads = 4) =>
        new(s.ModelVersion, EngineConfig.DefaultSwapThreads(s.CpuThreads), auxThreads, Create(s), s.ModelDirectory,
            string.IsNullOrWhiteSpace(s.FaceEnhancer) || string.Equals(s.FaceEnhancer, "none", StringComparison.OrdinalIgnoreCase) ? null : s.FaceEnhancer);
}





