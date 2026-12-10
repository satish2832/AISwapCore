using System.Numerics;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using Microsoft.Extensions.Logging;
using OpenCvSharp;

namespace HyperSwapStudio.AI;

/// <summary>
/// Independent AlphaFace face-swap engine (andrewyu90/Alphaface_Official):
/// FFHQ 256x256 alignment, RGB [0, 1] input/output normalisation, and L2Norm(ArcFace @ emp.npy) source identity projection.
/// </summary>
public sealed class AlphaFaceEngine : FaceSwapEngineBase
{
    private float[]? _empMatrix; // 512x512 row-major float32 projection matrix from emp.npy

    public AlphaFaceEngine(Func<string?, IModelManager>? managerFactory = null, ILogger<AlphaFaceEngine>? logger = null)
        : base(managerFactory, logger) { }

    protected override string DefaultModelName => ModelManager.AlphaFaceModel;
    protected override Vector2[] AlignmentTemplate => FaceAligner.Ffhq512;

    protected override void ValidateSwapModel(IInferenceModel m)
    {
        bool ok = m.Inputs.Any(i => i.Name == "source" && i.Shape.SequenceEqual(new[] { 1, 512 }))
               && m.Inputs.Any(i => i.Name == "target" && i.Shape.SequenceEqual(new[] { 1, 3, CropSize, CropSize }))
               && m.Outputs.Count >= 1 && m.Outputs[0].Shape.SequenceEqual(new[] { 1, 3, CropSize, CropSize });
        if (!ok)
            throw new ModelIncompatibleException($"'{m.Name}' does not look like an AlphaFace 256 model. Inputs: {string.Join(", ", m.Inputs.Select(i => $"{i.Name}[{string.Join(',', i.Shape)}]"))}.");
    }

    protected override Task OnAfterModelsLoadedAsync(IModelManager models, CancellationToken ct)
    {
        var empPath = Path.Combine(models.ModelDirectory, ModelManager.AlphaFaceEmpFile);
        if (!File.Exists(empPath))
            throw new ModelMissingException($"AlphaFace requires '{ModelManager.AlphaFaceEmpFile}' in '{models.ModelDirectory}'. See Documentation/ALPHAFACE_SETUP.md.");
        _empMatrix = LoadNpyFloat32Matrix(empPath);
        if (_empMatrix.Length != 512 * 512)
            throw new ModelIncompatibleException($"'{ModelManager.AlphaFaceEmpFile}' has {_empMatrix.Length} floats; expected 512x512 (262144).");
        Log.LogInformation("Loaded AlphaFace projection matrix {File}", empPath);
        return Task.CompletedTask;
    }

    protected override float[] TransformSourceEmbedding(float[] unitEmbedding)
    {
        if (_empMatrix is null) throw new InvalidOperationException("AlphaFace projection matrix (emp.npy) is not loaded.");
        return ApplyEmpAndNormalize(unitEmbedding, _empMatrix);
    }

    /// <summary>Loads a NumPy .npy v1.0/v2.0 contiguous float32 array without Python.</summary>
    public static float[] LoadNpyFloat32Matrix(string path)
    {
        var bytes = File.ReadAllBytes(path);
        if (bytes.Length < 10 || bytes[0] != 0x93 || bytes[1] != (byte)'N' || bytes[2] != (byte)'U' || bytes[3] != (byte)'M' || bytes[4] != (byte)'P' || bytes[5] != (byte)'Y')
            throw new ModelIncompatibleException($"'{Path.GetFileName(path)}' is not a valid NumPy .npy file.");
        int major = bytes[6];
        int headerLen = major >= 2 ? BitConverter.ToInt32(bytes, 8) : BitConverter.ToUInt16(bytes, 8);
        int dataOffset = (major >= 2 ? 12 : 10) + headerLen;
        if (dataOffset >= bytes.Length || (bytes.Length - dataOffset) % 4 != 0)
            throw new ModelIncompatibleException($"'{Path.GetFileName(path)}' has an invalid .npy payload size.");
        int count = (bytes.Length - dataOffset) / 4;
        var arr = new float[count];
        Buffer.BlockCopy(bytes, dataOffset, arr, 0, count * 4);
        return arr;
    }

    /// <summary>Projects a 512-d ArcFace embedding through emp.npy and L2-normalises (matches ResNet_ID_encoder.forward).</summary>
    public static float[] ApplyEmpAndNormalize(float[] emb512, float[] emp512x512)
    {
        var outVec = new double[512];
        for (int i = 0; i < 512; i++)
        {
            double e = emb512[i];
            int row = i * 512;
            for (int j = 0; j < 512; j++) outVec[j] += e * emp512x512[row + j];
        }
        double norm = Math.Sqrt(outVec.Sum(v => v * v));
        if (norm < 1e-9) throw new InvalidOperationException("Projected AlphaFace identity embedding has zero norm.");
        return outVec.Select(v => (float)(v / norm)).ToArray();
    }

    protected override unsafe void PreprocessTargetCrop(Mat cropBgr8, float[] targetBuffer)
    {
        // AlphaFace expects RGB in [0.0, 1.0], NCHW (eval.py: PIL Image -> transforms.ToTensor()).
        int plane = CropSize * CropSize;
        byte* p0 = (byte*)cropBgr8.Data.ToPointer(); long step = cropBgr8.Step();
        for (int y = 0; y < CropSize; y++)
        {
            byte* row = p0 + y * step;
            for (int x = 0; x < CropSize; x++)
            {
                int i = y * CropSize + x; byte* p = row + x * 3;
                targetBuffer[i] = p[2] / 255f;             // R
                targetBuffer[plane + i] = p[1] / 255f;     // G
                targetBuffer[2 * plane + i] = p[0] / 255f; // B
            }
        }
    }

    protected override unsafe void PostprocessOutputCrop(float[] outputBuffer, Mat resultBgr32)
    {
        // AlphaFace outputs RGB in [0.0, 1.0], NCHW (Decoder: (tanh(x) + 1) / 2).
        int plane = CropSize * CropSize;
        float* dst = (float*)resultBgr32.Data.ToPointer();
        for (int i = 0; i < plane; i++)
        {
            dst[i * 3 + 0] = Math.Clamp(outputBuffer[2 * plane + i], 0f, 1f) * 255f; // B
            dst[i * 3 + 1] = Math.Clamp(outputBuffer[plane + i], 0f, 1f) * 255f;     // G
            dst[i * 3 + 2] = Math.Clamp(outputBuffer[i], 0f, 1f) * 255f;             // R
        }
    }

    protected override void OnReleased() => _empMatrix = null;
}
