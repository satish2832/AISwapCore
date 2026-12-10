using System.Numerics;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>Landmark templates copied from FaceFusion 3.3.0 face_helper.py (normalised to 0..1).</summary>
public static class FaceAligner
{
    public static readonly Vector2[] Arcface112V2 =
    {
        new(0.34191607f, 0.46157411f), new(0.65653393f, 0.45983393f), new(0.50022500f, 0.64050536f),
        new(0.37097589f, 0.82469196f), new(0.63151696f, 0.82325089f),
    };
    public static readonly Vector2[] Arcface128 =
    {
        new(0.36167656f, 0.40387734f), new(0.63696719f, 0.40235469f), new(0.50019687f, 0.56044219f),
        new(0.38710391f, 0.72160547f), new(0.61507734f, 0.72034453f),
    };
    public static readonly Vector2[] Ffhq512 =
    {
        new(0.37691676f, 0.46864664f), new(0.62285697f, 0.46912813f), new(0.50123859f, 0.61331904f),
        new(0.39308822f, 0.72541100f), new(0.61150205f, 0.72490465f),
    };

    /// <summary>
    /// Least-squares similarity transform (rotation, uniform scale, translation) mapping the 5 landmarks onto the template.
    /// Closed form; equivalent to cv2.estimateAffinePartial2D when all points are inliers. Returns 2x3 row-major.
    /// </summary>
    public static double[] EstimateAffine(Vector2[] landmarks5, Vector2[] template, int cropSize)
    {
        if (landmarks5.Length != 5) throw new ArgumentException("Exactly 5 landmarks are required.", nameof(landmarks5));
        double pxm = 0, pym = 0, qxm = 0, qym = 0;
        for (int i = 0; i < 5; i++) { pxm += landmarks5[i].X; pym += landmarks5[i].Y; qxm += template[i].X * cropSize; qym += template[i].Y * cropSize; }
        pxm /= 5; pym /= 5; qxm /= 5; qym /= 5;
        double num_a = 0, num_b = 0, den = 0;
        for (int i = 0; i < 5; i++)
        {
            double x = landmarks5[i].X - pxm, y = landmarks5[i].Y - pym;
            double qx = template[i].X * cropSize - qxm, qy = template[i].Y * cropSize - qym;
            num_a += x * qx + y * qy;
            num_b += x * qy - y * qx;
            den += x * x + y * y;
        }
        if (den < 1e-9) throw new ArgumentException("Degenerate landmarks.");
        double a = num_a / den, b = num_b / den;
        double tx = qxm - (a * pxm - b * pym);
        double ty = qym - (b * pxm + a * pym);
        return new[] { a, -b, tx, b, a, ty };
    }

    public static double[] Invert(double[] m)
    {
        double det = m[0] * m[4] - m[1] * m[3];
        if (Math.Abs(det) < 1e-12) throw new InvalidOperationException("Singular affine matrix.");
        double i00 = m[4] / det, i01 = -m[1] / det, i10 = -m[3] / det, i11 = m[0] / det;
        return new[] { i00, i01, -(i00 * m[2] + i01 * m[5]), i10, i11, -(i10 * m[2] + i11 * m[5]) };
    }

    public static Mat ToMat(double[] m)
    {
        var mat = new Mat(2, 3, MatType.CV_64FC1);
        for (int i = 0; i < 6; i++) mat.Set(i / 3, i % 3, m[i]);
        return mat;
    }

    /// <summary>Warps the face into a square crop, BORDER_REPLICATE like the reference implementation.</summary>
    public static Mat WarpCrop(Mat frame, double[] affine, int cropSize)
    {
        using var m = ToMat(affine);
        var crop = new Mat();
        Cv2.WarpAffine(frame, crop, m, new Size(cropSize, cropSize), InterpolationFlags.Linear, BorderTypes.Replicate);
        return crop;
    }
}
