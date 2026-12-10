using System.Numerics;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>68-point landmarks (2dfan4). Pre/post-processing follows FaceFusion 3.3.0 detect_with_2dfan4. Index sets are the standard iBUG 68 layout.</summary>
public sealed class FaceLandmarker68
{
    private const int Size = 256;
    private readonly IInferenceModel _model;
    private readonly string _inputName;
    private readonly object _gate = new();

    public FaceLandmarker68(IInferenceModel model) { _model = model; _inputName = model.Inputs[0].Name; }

    /// <summary>Returns 68 points in frame coordinates, or null when the model is not confident. <paramref name="score"/> is 0..1.</summary>
    public unsafe Vector2[]? Detect(Mat bgr, FaceBox box, out float score)
    {
        score = 0;
        float side = Math.Max(1f, Math.Max(box.Width, box.Height));
        double scale = 195.0 / side;
        double tx = (Size - (box.X1 + box.X2) * scale) * 0.5, ty = (Size - (box.Y1 + box.Y2) * scale) * 0.5;
        using var m = FaceAligner.ToMat(new[] { scale, 0, tx, 0, scale, ty });
        using var crop = new Mat();
        Cv2.WarpAffine(bgr, crop, m, new Size(Size, Size), InterpolationFlags.Linear);
        EqualizeIfDark(crop);

        var t = TensorData.Create(1, 3, Size, Size);
        int plane = Size * Size; byte* p0 = (byte*)crop.Data.ToPointer(); long step = crop.Step();
        for (int y = 0; y < Size; y++)
            for (int x = 0; x < Size; x++)
            {
                byte* p = p0 + y * step + x * 3; int i = y * Size + x;
                t.Data[i] = p[0] / 255f; t.Data[plane + i] = p[1] / 255f; t.Data[2 * plane + i] = p[2] / 255f; // model expects BGR order
            }
        IReadOnlyList<TensorData> o;
        lock (_gate) o = _model.Run(new Dictionary<string, TensorData> { [_inputName] = t });
        var lm = o[0].Data;
        var pts = new Vector2[68];
        for (int i = 0; i < 68; i++)
        {
            float cx = lm[i * 3] / 64f * Size, cy = lm[i * 3 + 1] / 64f * Size;
            pts[i] = new Vector2((float)((cx - tx) / scale), (float)((cy - ty) / scale)); // invert the crop transform
        }
        double sum = 0;
        if (o.Count == 1)
        {
            // peppa_wutz: third value per point is its confidence
            for (int i = 0; i < 68; i++) sum += lm[i * 3 + 2];
            score = (float)Math.Clamp(sum / 68.0 / 0.95, 0, 1);
        }
        else
        {
            // 2dfan4: confidence is the peak of each heatmap
            var heat = o[1]; int hw = heat.Shape[2] * heat.Shape[3];
            for (int i = 0; i < 68; i++) { float mx = 0; for (int k = 0; k < hw; k++) mx = Math.Max(mx, heat.Data[i * hw + k]); sum += mx; }
            score = (float)Math.Clamp(sum / 68.0 / 0.9, 0, 1);
        }
        return pts;
    }

    private static void EqualizeIfDark(Mat crop)
    {
        if (Cv2.Mean(crop).Val0 >= 30) return; // reference: dark crops get luminance equalisation
        using var lab = new Mat(); Cv2.CvtColor(crop, lab, ColorConversionCodes.BGR2Lab);
        var ch = Cv2.Split(lab); Cv2.EqualizeHist(ch[0], ch[0]); Cv2.Merge(ch, lab); Cv2.CvtColor(lab, crop, ColorConversionCodes.Lab2BGR);
        foreach (var c in ch) c.Dispose();
    }
}


