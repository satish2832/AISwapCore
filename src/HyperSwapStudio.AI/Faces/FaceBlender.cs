using HyperSwapStudio.AI.Faces;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>Box mask creation and paste-back, following FaceFusion create_box_mask / paste_back.</summary>
public static class FaceBlender
{
    public static Mat CreateBoxMask(int size, float blur)
    {
        int blurAmount = (int)(size * 0.5 * blur);
        int blurArea = Math.Max(blurAmount / 2, 1);
        var mask = new Mat(size, size, MatType.CV_32FC1, Scalar.All(1));
        mask.SubMat(0, blurArea, 0, size).SetTo(Scalar.All(0));
        mask.SubMat(size - blurArea, size, 0, size).SetTo(Scalar.All(0));
        mask.SubMat(0, size, 0, blurArea).SetTo(Scalar.All(0));
        mask.SubMat(0, size, size - blurArea, size).SetTo(Scalar.All(0));
        if (blurAmount > 0) Cv2.GaussianBlur(mask, mask, new Size(0, 0), blurAmount * 0.25);
        return mask;
    }

    /// <summary>Blends a float32 BGR crop (0..255) into an 8-bit BGR frame in place through the inverse of <paramref name="affine"/>.</summary>
    public static unsafe void PasteBack(Mat frame, Mat crop32, Mat mask32, double[] affine)
    {
        var inv = FaceAligner.Invert(affine);
        int cw = crop32.Width, ch = crop32.Height;
        var xs = new[] { 0.0, cw, cw, 0 }; var ys = new[] { 0.0, 0, ch, ch };
        double minX = double.MaxValue, minY = double.MaxValue, maxX = double.MinValue, maxY = double.MinValue;
        for (int i = 0; i < 4; i++)
        {
            double x = inv[0] * xs[i] + inv[1] * ys[i] + inv[2], y = inv[3] * xs[i] + inv[4] * ys[i] + inv[5];
            minX = Math.Min(minX, x); maxX = Math.Max(maxX, x); minY = Math.Min(minY, y); maxY = Math.Max(maxY, y);
        }
        int x0 = Math.Clamp((int)Math.Floor(minX), 0, frame.Width), y0 = Math.Clamp((int)Math.Floor(minY), 0, frame.Height);
        int x1 = Math.Clamp((int)Math.Ceiling(maxX), 0, frame.Width), y1 = Math.Clamp((int)Math.Ceiling(maxY), 0, frame.Height);
        int pw = x1 - x0, ph = y1 - y0;
        if (pw <= 1 || ph <= 1) return; // face entirely outside the frame

        var pm = (double[])inv.Clone(); pm[2] -= x0; pm[5] -= y0;
        using var m = FaceAligner.ToMat(pm);
        using var invMask = new Mat();
        using var invFace = new Mat();
        Cv2.WarpAffine(mask32, invMask, m, new Size(pw, ph), InterpolationFlags.Linear, BorderTypes.Constant, Scalar.All(0));
        Cv2.WarpAffine(crop32, invFace, m, new Size(pw, ph), InterpolationFlags.Linear, BorderTypes.Replicate);

        using var roi = new Mat(frame, new Rect(x0, y0, pw, ph));
        byte* dst0 = (byte*)roi.Data.ToPointer(); long dstStep = roi.Step();
        byte* face0 = (byte*)invFace.Data.ToPointer(); long faceStep = invFace.Step();
        byte* mask0 = (byte*)invMask.Data.ToPointer(); long maskStep = invMask.Step();
        for (int y = 0; y < ph; y++)
        {
            byte* d = dst0 + y * dstStep;
            float* f = (float*)(face0 + y * faceStep);
            float* mk = (float*)(mask0 + y * maskStep);
            for (int x = 0; x < pw; x++)
            {
                float a = Math.Clamp(mk[x], 0f, 1f);
                if (a <= 0f) continue;
                for (int c = 0; c < 3; c++)
                {
                    float v = d[x * 3 + c] * (1 - a) + f[x * 3 + c] * a;
                    d[x * 3 + c] = (byte)Math.Clamp(v, 0f, 255f);
                }
            }
        }
    }
}
