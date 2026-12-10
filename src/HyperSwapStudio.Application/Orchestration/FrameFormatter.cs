using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.Application.Orchestration;

public static class FrameFormatter
{
    /// <summary>Scales to fit inside w x h preserving aspect ratio (letterboxed on black), optionally mirrored. Always returns a new Mat.</summary>
    public static Mat Fit(Mat src, int w, int h, bool mirror)
    {
        Mat result;
        if (src.Width == w && src.Height == h) result = src.Clone();
        else
        {
            double s = Math.Min((double)w / src.Width, (double)h / src.Height);
            int nw = Math.Max(1, (int)Math.Round(src.Width * s)), nh = Math.Max(1, (int)Math.Round(src.Height * s));
            using var scaled = new Mat();
            Cv2.Resize(src, scaled, new Size(nw, nh), 0, 0, s < 1 ? InterpolationFlags.Area : InterpolationFlags.Linear);
            if (nw == w && nh == h) result = scaled.Clone();
            else
            {
                result = new Mat(h, w, MatType.CV_8UC3, Scalar.All(0));
                using var roi = new Mat(result, new Rect((w - nw) / 2, (h - nh) / 2, nw, nh));
                scaled.CopyTo(roi);
            }
        }
        if (mirror) Cv2.Flip(result, result, FlipMode.Y);
        return result;
    }

    /// <summary>Coarse pixelation of the face area. Used so a face that has no swapped counterpart yet is never shown.</summary>
    public static void Pixelate(Mat frame, FaceBox box, float expand = 0.3f)
    {
        float ex = box.Width * expand, ey = box.Height * expand;
        int x0 = Math.Clamp((int)(box.X1 - ex), 0, frame.Width), y0 = Math.Clamp((int)(box.Y1 - ey), 0, frame.Height);
        int x1 = Math.Clamp((int)(box.X2 + ex), 0, frame.Width), y1 = Math.Clamp((int)(box.Y2 + ey), 0, frame.Height);
        if (x1 - x0 < 2 || y1 - y0 < 2) return;
        using var roi = new Mat(frame, new Rect(x0, y0, x1 - x0, y1 - y0));
        using var small = new Mat();
        Cv2.Resize(roi, small, new Size(6, 6), 0, 0, InterpolationFlags.Area);
        Cv2.Resize(small, roi, roi.Size(), 0, 0, InterpolationFlags.Nearest);
    }
}
