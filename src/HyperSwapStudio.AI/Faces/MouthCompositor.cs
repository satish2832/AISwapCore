using System.Numerics;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>
/// Puts the speaker's CURRENT mouth region (from the original frame) over a composite whose swapped face is stale.
/// The replaced region is the union of (a) where the live mouth is now and (b) where the stale swapped mouth sits, so a mouth that
/// has since closed (or opened) leaves no ghost. Skin tone is matched to the swapped face around the region, and the edge is feathered.
/// Real pixels are used, so teeth, lips and tongue are never synthesised or distorted.
/// </summary>
public static class MouthCompositor
{
    public static readonly int[] OuterLip = Enumerable.Range(48, 12).ToArray();
    public static readonly int[] AllLip = Enumerable.Range(48, 20).ToArray();

    /// <param name="staleMouth">Outer-lip points of the stale swapped mouth in frame coordinates, or null (then only the live mouth is used, with extra margin).</param>
    public static unsafe void Apply(Mat composite, Mat original, IReadOnlyList<Vector2> live68, IReadOnlyList<Vector2>? staleMouth)
    {
        float mouthW = Vector2.Distance(live68[48], live68[54]);
        if (mouthW < 6) return; // implausibly small: do not touch
        var livePts = AllLip.Select(i => live68[i]).ToList();
        var all = livePts.Concat(staleMouth ?? Enumerable.Empty<Vector2>()).ToList();
        float r = Math.Max(2f, 0.16f * mouthW);                 // dilation: lips, teeth shadow, mouth-corner creases
        float sigma = Math.Max(1.5f, 0.10f * mouthW);           // feather
        int margin = (int)(r * 2 + sigma * 4 + 4);
        int x0 = Math.Clamp((int)all.Min(p => p.X) - margin, 0, composite.Width), y0 = Math.Clamp((int)all.Min(p => p.Y) - margin, 0, composite.Height);
        int x1 = Math.Clamp((int)all.Max(p => p.X) + margin, 0, composite.Width), y1 = Math.Clamp((int)all.Max(p => p.Y) + margin, 0, composite.Height);
        int w = x1 - x0, h = y1 - y0;
        if (w < 8 || h < 8) return;

        using var bin = new Mat(h, w, MatType.CV_8UC1, Scalar.All(0));
        FillHull(bin, livePts, x0, y0);
        if (staleMouth is { Count: > 2 }) FillHull(bin, staleMouth, x0, y0);
        else FillHull(bin, livePts.Select(p => new Vector2(p.X, p.Y + 0.15f * mouthW)).ToList(), x0, y0); // no stale info: extend downward a little

        using var k = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size((int)(2 * r) | 1, (int)(2 * r) | 1));
        using var core = new Mat(); Cv2.Dilate(bin, core, k);
        using var ringOuter = new Mat(); using var k2 = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size((int)(2 * r * 2.2) | 1, (int)(2 * r * 2.2) | 1));
        Cv2.Dilate(bin, ringOuter, k2);
        using var ring = new Mat(); Cv2.Subtract(ringOuter, core, ring);

        using var compRoi = new Mat(composite, new Rect(x0, y0, w, h));
        using var origRoi = new Mat(original, new Rect(x0, y0, w, h));

        // skin tone of the live face vs the swapped face in the ring around the mouth
        var mc = Cv2.Mean(compRoi, ring); var mo = Cv2.Mean(origRoi, ring);
        bool haveRing = Cv2.CountNonZero(ring) > 20;
        double d0 = haveRing ? 0.9 * (mc.Val0 - mo.Val0) : 0, d1 = haveRing ? 0.9 * (mc.Val1 - mo.Val1) : 0, d2 = haveRing ? 0.9 * (mc.Val2 - mo.Val2) : 0;

        using var soft = new Mat(); core.ConvertTo(soft, MatType.CV_32FC1, 1.0 / 255.0);
        int ks = ((int)(sigma * 6)) | 1; Cv2.GaussianBlur(soft, soft, new Size(ks, ks), sigma);

        byte* cp = (byte*)compRoi.Data.ToPointer(); long cs = compRoi.Step();
        byte* op = (byte*)origRoi.Data.ToPointer(); long os = origRoi.Step();
        byte* mp = (byte*)soft.Data.ToPointer(); long ms = soft.Step();
        for (int y = 0; y < h; y++)
        {
            byte* c = cp + y * cs; byte* o = op + y * os; float* m = (float*)(mp + y * ms);
            for (int x = 0; x < w; x++)
            {
                float a = m[x]; if (a <= 0.003f) continue;
                int i = x * 3;
                c[i] = Blend(c[i], o[i] + d0, a); c[i + 1] = Blend(c[i + 1], o[i + 1] + d1, a); c[i + 2] = Blend(c[i + 2], o[i + 2] + d2, a);
            }
        }
    }

    private static byte Blend(byte dst, double live, float a) => (byte)Math.Clamp(dst * (1 - a) + live * a, 0, 255);

    private static void FillHull(Mat bin, IReadOnlyList<Vector2> pts, int x0, int y0)
    {
        var p = pts.Select(v => new Point((int)Math.Round(v.X - x0), (int)Math.Round(v.Y - y0))).ToArray();
        var hull = Cv2.ConvexHull(p);
        Cv2.FillConvexPoly(bin, hull, Scalar.All(255));
    }
}
