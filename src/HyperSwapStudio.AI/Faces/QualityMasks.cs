using System.Numerics;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>
/// Reinhard-style colour transfer in CIE Lab: shifts the swapped face's mean (and, within limits, its spread) towards the live target face
/// inside the face mask, so the swapped skin matches the lighting, white balance and exposure of the speaker's neck, forehead and scene.
/// </summary>
public static class ColorTransfer
{
    /// <param name="swapped32">float BGR 0..255, modified in place</param>
    /// <param name="target8">the live target crop (8-bit BGR) the swap was computed from</param>
    /// <param name="weight32">float mask 0..1; statistics are taken where it exceeds 0.5</param>
    /// <param name="strength">0 = off, 1 = full match</param>
    public static void Match(Mat swapped32, Mat target8, Mat weight32, float strength = 0.9f)
    {
        if (strength <= 0) return;
        using var sel = new Mat(); Cv2.Threshold(weight32, sel, 0.5, 255, ThresholdTypes.Binary);
        using var m8 = new Mat(); sel.ConvertTo(m8, MatType.CV_8UC1);
        if (Cv2.CountNonZero(m8) < 500) return;

        using var s01 = new Mat(); swapped32.ConvertTo(s01, MatType.CV_32FC3, 1.0 / 255.0);
        using var t01 = new Mat(); target8.ConvertTo(t01, MatType.CV_32FC3, 1.0 / 255.0);
        using var sLab = new Mat(); using var tLab = new Mat();
        Cv2.CvtColor(s01, sLab, ColorConversionCodes.BGR2Lab); Cv2.CvtColor(t01, tLab, ColorConversionCodes.BGR2Lab);
        Cv2.MeanStdDev(sLab, out var ms, out var ss, m8); Cv2.MeanStdDev(tLab, out var mt, out var st, m8);

        var ch = Cv2.Split(sLab);
        for (int c = 0; c < 3; c++)
        {
            double k = Math.Clamp(st[c] / Math.Max(ss[c], 1e-3), 0.8, 1.25);
            k = 1 + (k - 1) * strength;
            double beta = ms[c] - ms[c] * k + strength * (mt[c] - ms[c]);   // output mean = ms + strength * (mt - ms)
            ch[c].ConvertTo(ch[c], -1, k, beta);
            if (c == 0) { Cv2.Min(ch[c], 100.0, ch[c]); Cv2.Max(ch[c], 0.0, ch[c]); }
        }
        using var merged = new Mat(); Cv2.Merge(ch, merged); foreach (var c in ch) c.Dispose();
        using var bgr = new Mat(); Cv2.CvtColor(merged, bgr, ColorConversionCodes.Lab2BGR);
        Cv2.Min(bgr, 1.0, bgr); Cv2.Max(bgr, 0.0, bgr);
        bgr.ConvertTo(swapped32, MatType.CV_32FC3, 255.0);
    }
}

/// <summary>
/// Fast luminance-only unsharp mask on the 256x256 swapped crop (CIE Lab L channel only, so skin color is unaffected).
/// Recovers crisp eye/nose/lip detail lost to 256px downsampling in under 1 ms on CPU.
/// </summary>
public static class FaceSharpen
{
    public static void Apply(Mat swapped32, float amount)
    {
        if (amount <= 0.001f) return;
        float k = Math.Clamp(amount, 0f, 1f) * 0.85f;
        using var s01 = new Mat(); swapped32.ConvertTo(s01, MatType.CV_32FC3, 1.0 / 255.0);
        using var lab = new Mat(); Cv2.CvtColor(s01, lab, ColorConversionCodes.BGR2Lab);
        var ch = Cv2.Split(lab);
        try
        {
            using var blur = new Mat(); Cv2.GaussianBlur(ch[0], blur, new Size(0, 0), 1.0);
            Cv2.AddWeighted(ch[0], 1.0 + k, blur, -k, 0, ch[0]);
            Cv2.Min(ch[0], 100.0, ch[0]);
            Cv2.Max(ch[0], 0.0, ch[0]);
            using var merged = new Mat(); Cv2.Merge(ch, merged);
            using var bgr = new Mat(); Cv2.CvtColor(merged, bgr, ColorConversionCodes.Lab2BGR);
            Cv2.Min(bgr, 1.0, bgr);
            Cv2.Max(bgr, 0.0, bgr);
            bgr.ConvertTo(swapped32, MatType.CV_32FC3, 255.0);
        }
        finally { foreach (var c in ch) c.Dispose(); }
    }
}

/// <summary>Face-shaped blend mask from 68 landmarks (jaw line plus brows lifted to the hairline), so the swap ends at the face contour instead of a square.</summary>
public static class FaceShapeMask
{
    public static Mat Create(IReadOnlyList<Vector2> lmCrop, int size, float blur)
    {
        float browY = Enumerable.Range(17, 10).Average(i => lmCrop[i].Y);
        float lift = 0.42f * Math.Max(10f, lmCrop[8].Y - browY);   // up to the hairline so forehead blends cleanly
        var pts = new List<Point>();
        for (int i = 0; i <= 16; i++) pts.Add(ToPoint(lmCrop[i]));
        for (int i = 17; i <= 26; i++) pts.Add(ToPoint(new Vector2(lmCrop[i].X, lmCrop[i].Y - lift)));
        using var bin = new Mat(size, size, MatType.CV_8UC1, Scalar.All(0));
        Cv2.FillConvexPoly(bin, Cv2.ConvexHull(pts.ToArray()), Scalar.All(255));
        int e = Math.Max(1, (int)(size * 0.008));                   // subtle inward trim without shrinking the jaw/cheeks
        using (var k = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(2 * e + 1, 2 * e + 1))) Cv2.Erode(bin, bin, k);
        var f = new Mat(); bin.ConvertTo(f, MatType.CV_32FC1, 1.0 / 255.0);
        double sigma = Math.Max(1.5, size * 0.5 * blur * 0.14);
        int ks = ((int)(sigma * 6)) | 1; Cv2.GaussianBlur(f, f, new Size(ks, ks), sigma);
        return f;
    }

    private static Point ToPoint(Vector2 v) => new((int)Math.Round(v.X), (int)Math.Round(v.Y));
}

/// <summary>XSeg occlusion model (FaceFusion xseg_1): 1 where the face is visible, 0 where something (hand, glasses, microphone, hair) covers it.</summary>
public sealed class FaceOccluder
{
    private const int Size = 256;
    private readonly IInferenceModel _model;
    private readonly string _inputName;
    private readonly object _gate = new();

    public FaceOccluder(IInferenceModel model) { _model = model; _inputName = model.Inputs[0].Name; }

    public unsafe Mat Create(Mat crop8)
    {
        var t = TensorData.Create(1, Size, Size, 3);                      // NHWC, BGR, 0..1 (as the reference feeds cv2 frames)
        using var src = crop8.Width == Size && crop8.Height == Size ? crop8.Clone() : crop8.Resize(new Size(Size, Size));
        byte* p0 = (byte*)src.Data.ToPointer(); long step = src.Step();
        for (int y = 0; y < Size; y++)
        {
            byte* row = p0 + y * step; int o = y * Size * 3;
            for (int x = 0; x < Size * 3; x++) t.Data[o + x] = row[x] / 255f;
        }
        IReadOnlyList<TensorData> r;
        lock (_gate) r = _model.Run(new Dictionary<string, TensorData> { [_inputName] = t });
        var mask = new Mat(Size, Size, MatType.CV_32FC1);
        float* d = (float*)mask.Data.ToPointer(); var o0 = r[0].Data;
        for (int i = 0; i < Size * Size; i++) d[i] = Math.Clamp(o0[i], 0f, 1f);
        Cv2.GaussianBlur(mask, mask, new Size(0, 0), 5);
        // reference post-processing: (blur.clip(0.5, 1) - 0.5) * 2
        Cv2.Max(mask, 0.5, mask); Cv2.Subtract(mask, new Scalar(0.5), mask); Cv2.Multiply(mask, new Scalar(2), mask);
        return mask;
    }
}
