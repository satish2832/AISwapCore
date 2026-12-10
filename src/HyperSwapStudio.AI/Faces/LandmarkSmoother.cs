using System.Numerics;

namespace HyperSwapStudio.AI.Faces;

/// <summary>
/// One-Euro filter (Casiez et al. 2012): heavy smoothing while a value is nearly still (removes landmark jitter and flicker),
/// light smoothing while it moves fast (so fast speech is not lagged). Works on a normalised signal.
/// </summary>
public sealed class OneEuroFilter
{
    private readonly double _minCutoff, _beta, _dCutoff;
    private double _x, _dx; private double _t; private bool _init;

    public OneEuroFilter(double minCutoffHz = 2.0, double beta = 3.0, double dCutoffHz = 1.0) { _minCutoff = minCutoffHz; _beta = beta; _dCutoff = dCutoffHz; }

    private static double Alpha(double cutoff, double dt) { double tau = 1.0 / (2 * Math.PI * cutoff); return 1.0 / (1.0 + tau / dt); }

    public double Filter(double x, double tSeconds)
    {
        if (!_init) { _init = true; _x = x; _dx = 0; _t = tSeconds; return x; }
        double dt = Math.Max(1e-3, tSeconds - _t); _t = tSeconds;
        double dx = (x - _x) / dt;
        _dx += Alpha(_dCutoff, dt) * (dx - _dx);
        double cutoff = _minCutoff + _beta * Math.Abs(_dx);
        _x += Alpha(cutoff, dt) * (x - _x);
        return _x;
    }

    public void Reset() => _init = false;
}

/// <summary>Smooths a set of landmarks over time per track. Coordinates are normalised by the face width so the filter behaves the same at any distance.</summary>
public sealed class LandmarkSmoother
{
    private sealed class Track { public OneEuroFilter[] Fx = null!, Fy = null!; public Vector2[]? Last; public int Held; }

    private readonly Dictionary<int, Track> _tracks = new();
    private readonly int _count; private readonly double _minCutoff, _beta;
    public int MaxHold { get; init; } = 5;

    public LandmarkSmoother(int pointCount = 68, double minCutoffHz = 2.0, double beta = 3.0) { _count = pointCount; _minCutoff = minCutoffHz; _beta = beta; }

    /// <summary>Returns smoothed points. When <paramref name="raw"/> is null (landmarker not confident) the last good points are held for a few frames, then null.</summary>
    public Vector2[]? Update(int trackId, Vector2[]? raw, float faceWidth, double tSeconds)
    {
        if (!_tracks.TryGetValue(trackId, out var tr))
        {
            tr = new Track { Fx = Enumerable.Range(0, _count).Select(_ => new OneEuroFilter(_minCutoff, _beta)).ToArray(), Fy = Enumerable.Range(0, _count).Select(_ => new OneEuroFilter(_minCutoff, _beta)).ToArray() };
            _tracks[trackId] = tr;
        }
        if (raw is null)
        {
            if (tr.Last is null || ++tr.Held > MaxHold) return null;
            return tr.Last;
        }
        tr.Held = 0;
        float w = Math.Max(1f, faceWidth);
        var o = new Vector2[_count];
        for (int i = 0; i < _count; i++)
            o[i] = new Vector2((float)(tr.Fx[i].Filter(raw[i].X / w, tSeconds) * w), (float)(tr.Fy[i].Filter(raw[i].Y / w, tSeconds) * w));
        tr.Last = o;
        return o;
    }

    public void Remove(int trackId) => _tracks.Remove(trackId);
    public void Clear() => _tracks.Clear();
    public void KeepOnly(ISet<int> ids) { foreach (var k in _tracks.Keys.Where(k => !ids.Contains(k)).ToList()) _tracks.Remove(k); }
}
