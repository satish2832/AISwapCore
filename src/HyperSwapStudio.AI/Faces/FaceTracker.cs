using System.Numerics;
using HyperSwapStudio.Core.Models;

namespace HyperSwapStudio.AI.Faces;

/// <summary>IoU tracker with temporal smoothing of the 5 landmarks (reduces jitter of the aligned crop).</summary>
public sealed class FaceTracker
{
    private sealed class Track { public int Id; public FaceBox Box; public float Score; public Vector2[] Lm = Array.Empty<Vector2>(); public int Missed; }

    private readonly List<Track> _tracks = new();
    private int _nextId = 1;
    public float MatchIou { get; init; } = 0.3f;
    public int MaxMissed { get; init; } = 5;
    public int GraceMissed { get; init; } = 1;
    /// <summary>Weight of the new observation (1 = no smoothing).</summary>
    public float SmoothingAlpha { get; set; } = 0.65f;

    public void Reset() { _tracks.Clear(); }

    public bool HasTracks => _tracks.Any(t => t.Missed <= GraceMissed);

    /// <summary>Live tracks (id + landmarks) for motion prediction between detector runs.</summary>
    public IReadOnlyList<(int Id, Vector2[] Landmarks)> Active() => _tracks.Where(t => t.Missed <= GraceMissed).Select(t => (t.Id, (Vector2[])t.Lm.Clone())).ToList();

    /// <summary>Applies landmarks predicted by optical flow; the box follows the mean displacement. Does not count as a detection.</summary>
    public void Move(int id, Vector2[] landmarks)
    {
        var tr = _tracks.FirstOrDefault(t => t.Id == id); if (tr is null) return;
        var d = Vector2.Zero; for (int i = 0; i < 5; i++) d += landmarks[i] - tr.Lm[i]; d /= 5;
        tr.Box = new FaceBox(tr.Box.X1 + d.X, tr.Box.Y1 + d.Y, tr.Box.X2 + d.X, tr.Box.Y2 + d.Y);
        tr.Lm = (Vector2[])landmarks.Clone();
    }

    /// <summary>The motion model could not follow this face; it will disappear unless a detection re-acquires it.</summary>
    public void MarkLost(int id) { var tr = _tracks.FirstOrDefault(t => t.Id == id); if (tr is not null) tr.Missed = Math.Max(tr.Missed + 1, GraceMissed + 1); }

    public void Update(IReadOnlyList<DetectedFace> detections)
    {
        var used = new bool[detections.Count];
        var pairs = new List<(float iou, int t, int d)>();
        for (int t = 0; t < _tracks.Count; t++)
            for (int d = 0; d < detections.Count; d++)
            {
                var iou = _tracks[t].Box.IoU(detections[d].Box);
                if (iou >= MatchIou) pairs.Add((iou, t, d));
            }
        var trackDone = new bool[_tracks.Count];
        foreach (var (_, t, d) in pairs.OrderByDescending(p => p.iou))
        {
            if (trackDone[t] || used[d]) continue;
            trackDone[t] = used[d] = true;
            var tr = _tracks[t]; var det = detections[d];
            float jump = Vector2.Distance(tr.Box.Center, det.Box.Center) / Math.Max(1, tr.Box.Width);
            float a = jump > 0.35f ? 1f : SmoothingAlpha; // large movement: do not lag behind
            for (int i = 0; i < 5; i++) tr.Lm[i] = Vector2.Lerp(tr.Lm[i], det.Landmarks5[i], a);
            tr.Box = det.Box; tr.Score = det.Score; tr.Missed = 0;
        }
        for (int t = 0; t < _tracks.Count; t++) if (!trackDone[t]) _tracks[t].Missed++;
        _tracks.RemoveAll(t => t.Missed > MaxMissed);
        for (int d = 0; d < detections.Count; d++)
            if (!used[d]) _tracks.Add(new Track { Id = _nextId++, Box = detections[d].Box, Score = detections[d].Score, Lm = (Vector2[])detections[d].Landmarks5.Clone() });
    }

    /// <summary>Tracks seen recently enough to still be drawn.</summary>
    public IReadOnlyList<(int Id, FaceBox Box, float Score, Vector2[] Landmarks)> Current =>
        _tracks.Where(t => t.Missed <= GraceMissed).Select(t => (t.Id, t.Box, t.Score, (Vector2[])t.Lm.Clone())).ToList();
}

