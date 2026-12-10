using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;

namespace HyperSwapStudio.WPF.Services;

/// <summary>
/// Converts the newest raw / processed frame to WriteableBitmaps on the UI thread at most ~30 times per second.
/// Pipeline threads only swap a reference (latest wins) so a busy UI can never back up the pipeline.
/// </summary>
public sealed partial class FrameBridge : ObservableObject, IDisposable
{
    private readonly DispatcherTimer _timer;
    private readonly IVideoPipeline _pipeline;
    private VideoFrame? _rawPending, _processedPending;
    private WriteableBitmap? _rawBmp, _processedBmp;

    [ObservableProperty] private ImageSource? _rawImage;
    [ObservableProperty] private ImageSource? _processedImage;

    public FrameBridge(IVideoPipeline pipeline)
    {
        _pipeline = pipeline;
        pipeline.RawFrameReady += OnRaw;
        pipeline.ProcessedFrameReady += OnProcessed;
        pipeline.StateChanged += OnState;
        _timer = new DispatcherTimer(DispatcherPriority.Render) { Interval = TimeSpan.FromMilliseconds(33) };
        _timer.Tick += (_, _) => Render();
        _timer.Start();
    }

    private void OnRaw(VideoFrame f) => Interlocked.Exchange(ref _rawPending, f)?.Dispose();
    private void OnProcessed(VideoFrame f) => Interlocked.Exchange(ref _processedPending, f)?.Dispose();

    private void OnState(PipelineState s, string? _)
    {
        if (s is PipelineState.Stopped or PipelineState.Faulted) Ui.Post(Clear);
    }

    /// <summary>Blanks both previews immediately (used on stop so no stale face stays on screen or in the output window).</summary>
    public void Clear()
    {
        Interlocked.Exchange(ref _rawPending, null)?.Dispose();
        Interlocked.Exchange(ref _processedPending, null)?.Dispose();
        RawImage = null; ProcessedImage = null; _rawBmp = null; _processedBmp = null;
    }

    private void Render()
    {
        using (var raw = Interlocked.Exchange(ref _rawPending, null)) if (raw is not null) Write(raw, ref _rawBmp, v => RawImage = v);
        using (var proc = Interlocked.Exchange(ref _processedPending, null)) if (proc is not null) Write(proc, ref _processedBmp, v => ProcessedImage = v);
    }

    private static void Write(VideoFrame frame, ref WriteableBitmap? bmp, Action<ImageSource> publish)
    {
        var m = frame.Image;
        if (m.IsDisposed || m.Empty()) return;
        int w = m.Width, h = m.Height;
        if (bmp is null || bmp.PixelWidth != w || bmp.PixelHeight != h)
        {
            bmp = new WriteableBitmap(w, h, 96, 96, PixelFormats.Bgr24, null);
            publish(bmp);
        }
        int stride = (int)m.Step();
        bmp.WritePixels(new Int32Rect(0, 0, w, h), m.Data, stride * h, stride);
    }

    public void Dispose()
    {
        _timer.Stop();
        _pipeline.RawFrameReady -= OnRaw; _pipeline.ProcessedFrameReady -= OnProcessed; _pipeline.StateChanged -= OnState;
        Interlocked.Exchange(ref _rawPending, null)?.Dispose();
        Interlocked.Exchange(ref _processedPending, null)?.Dispose();
    }
}
