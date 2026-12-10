using System.Numerics;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using Microsoft.Extensions.Logging;
using OpenCvSharp;

namespace HyperSwapStudio.AI;

/// <summary>
/// HyperSwap 1A/1B/1C face-swap engine: arcface_128 alignment, RGB [-1, 1] normalisation, 512-d ArcFace embedding.
/// </summary>
public sealed class HyperSwapEngine : FaceSwapEngineBase
{
    public HyperSwapEngine(Func<string?, IModelManager>? managerFactory = null, ILogger<HyperSwapEngine>? logger = null)
        : base(managerFactory, logger) { }

    protected override string DefaultModelName => "hyperswap_1a_256";
    protected override Vector2[] AlignmentTemplate => FaceAligner.Arcface128;

    protected override void ValidateSwapModel(IInferenceModel m)
    {
        bool ok = m.Inputs.Any(i => i.Name == "source" && i.Shape.SequenceEqual(new[] { 1, 512 }))
               && m.Inputs.Any(i => i.Name == "target" && i.Shape.SequenceEqual(new[] { 1, 3, CropSize, CropSize }))
               && m.Outputs.Count >= 1 && m.Outputs[0].Shape.SequenceEqual(new[] { 1, 3, CropSize, CropSize });
        if (!ok)
            throw new ModelIncompatibleException($"'{m.Name}' does not look like a HyperSwap 256 model. Inputs: {string.Join(", ", m.Inputs.Select(i => $"{i.Name}[{string.Join(',', i.Shape)}]"))}.");
    }

    protected override unsafe void PreprocessTargetCrop(Mat cropBgr8, float[] targetBuffer)
    {
        int plane = CropSize * CropSize;
        byte* p0 = (byte*)cropBgr8.Data.ToPointer(); long step = cropBgr8.Step();
        for (int y = 0; y < CropSize; y++)
        {
            byte* row = p0 + y * step;
            for (int x = 0; x < CropSize; x++)
            {
                int i = y * CropSize + x; byte* p = row + x * 3;
                targetBuffer[i] = p[2] / 127.5f - 1f;             // R
                targetBuffer[plane + i] = p[1] / 127.5f - 1f;     // G
                targetBuffer[2 * plane + i] = p[0] / 127.5f - 1f; // B
            }
        }
    }

    protected override unsafe void PostprocessOutputCrop(float[] outputBuffer, Mat resultBgr32)
    {
        int plane = CropSize * CropSize;
        float* dst = (float*)resultBgr32.Data.ToPointer();
        for (int i = 0; i < plane; i++)
        {
            dst[i * 3 + 0] = Math.Clamp(outputBuffer[2 * plane + i] * 0.5f + 0.5f, 0f, 1f) * 255f; // B
            dst[i * 3 + 1] = Math.Clamp(outputBuffer[plane + i] * 0.5f + 0.5f, 0f, 1f) * 255f;     // G
            dst[i * 3 + 2] = Math.Clamp(outputBuffer[i] * 0.5f + 0.5f, 0f, 1f) * 255f;             // R
        }
    }
}
