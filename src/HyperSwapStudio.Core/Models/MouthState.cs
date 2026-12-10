using System.Numerics;

namespace HyperSwapStudio.Core.Models;

/// <summary>Scale-free mouth/jaw measurements from 68 landmarks.</summary>
public readonly record struct MouthState(float Open, float Width, float Smile, float JawDrop)
{
    /// <summary>
    /// Open: inner-lip gap / inner-mouth width (mouth aspect ratio; about 0 closed, 0.3+ clearly open).
    /// Width: mouth width / eye distance. Smile: how far the mouth corners sit above the lip centre line, / mouth width.
    /// JawDrop: chin-to-nose-base distance / eye distance.
    /// </summary>
    public static MouthState From(IReadOnlyList<Vector2> p)
    {
        static float D(Vector2 a, Vector2 b) => Vector2.Distance(a, b);
        float inner = Math.Max(1e-3f, D(p[60], p[64]));
        float gap = (D(p[61], p[67]) + D(p[62], p[66]) + D(p[63], p[65])) / 3f;
        float eye = Math.Max(1e-3f, D(p[36], p[45]));
        float centerY = (p[51].Y + p[57].Y) / 2f, cornersY = (p[48].Y + p[54].Y) / 2f;
        return new MouthState(gap / inner, D(p[48], p[54]) / eye, (centerY - cornersY) / Math.Max(1e-3f, D(p[48], p[54])), D(p[8], p[33]) / eye);
    }
}


