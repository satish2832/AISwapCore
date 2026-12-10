using System.Numerics;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>ArcFace w600k_r50 identity embedder (FaceFusion face_recognizer.calc_embedding).</summary>
public sealed class ArcFaceEmbedder : IFaceEmbedder
{
    private const int Size = 112;
    private readonly IInferenceModel _model;
    private readonly string _inputName;
    private readonly object _gate = new();

    public ArcFaceEmbedder(IInferenceModel model) { _model = model; _inputName = model.Inputs[0].Name; }

    public unsafe float[] Embed(Mat bgr, Vector2[] landmarks5)
    {
        var affine = FaceAligner.EstimateAffine(landmarks5, FaceAligner.Arcface112V2, Size);
        using var crop = FaceAligner.WarpCrop(bgr, affine, Size);
        var t = TensorData.Create(1, 3, Size, Size);
        int plane = Size * Size;
        byte* p0 = (byte*)crop.Data.ToPointer(); long step = crop.Step();
        for (int y = 0; y < Size; y++)
            for (int x = 0; x < Size; x++)
            {
                byte* p = p0 + y * step + x * 3;
                int i = y * Size + x;
                t.Data[i] = p[2] / 127.5f - 1f;             // R
                t.Data[plane + i] = p[1] / 127.5f - 1f;     // G
                t.Data[2 * plane + i] = p[0] / 127.5f - 1f; // B
            }
        IReadOnlyList<TensorData> o;
        lock (_gate) o = _model.Run(new Dictionary<string, TensorData> { [_inputName] = t });
        var e = o[0].Data;
        double norm = Math.Sqrt(e.Sum(v => (double)v * v));
        if (norm < 1e-9) throw new InvalidOperationException("Embedding model returned a zero vector.");
        return e.Select(v => (float)(v / norm)).ToArray();
    }
}
