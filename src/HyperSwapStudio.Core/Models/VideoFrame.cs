using OpenCvSharp;

namespace HyperSwapStudio.Core.Models;

/// <summary>
/// Reference-counted BGR frame. The creator holds one reference; every additional consumer must call
/// <see cref="Retain"/> before handing it on and <see cref="Dispose"/> when done. The Mat is released when the count reaches zero.
/// </summary>
public sealed class VideoFrame : IDisposable
{
    private int _refs = 1;
    public Mat Image { get; }
    public long Id { get; }
    /// <summary>Stopwatch timestamp taken when the camera delivered the frame (used for end-to-end latency).</summary>
    public long CaptureTimestamp { get; }

    public VideoFrame(Mat image, long id, long captureTimestamp)
    {
        Image = image;
        Id = id;
        CaptureTimestamp = captureTimestamp;
    }

    public VideoFrame Retain()
    {
        if (Interlocked.Increment(ref _refs) <= 1) throw new ObjectDisposedException(nameof(VideoFrame));
        return this;
    }

    public void Dispose()
    {
        if (Interlocked.Decrement(ref _refs) == 0) Image.Dispose();
    }
}
