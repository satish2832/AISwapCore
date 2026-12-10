using System.Runtime.InteropServices;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using OpenCvSharp;

namespace HyperSwapStudio.WPF.Services;

public static class ImageHelpers
{
    /// <summary>Copies an 8-bit BGR Mat into a frozen BitmapSource (safe to hand across threads).</summary>
    public static BitmapSource ToBitmap(Mat bgr)
    {
        int stride = (int)bgr.Step(); int h = bgr.Height;
        var bytes = new byte[stride * h];
        Marshal.Copy(bgr.Data, bytes, 0, bytes.Length);
        var bmp = BitmapSource.Create(bgr.Width, h, 96, 96, PixelFormats.Bgr24, null, bytes, stride);
        bmp.Freeze();
        return bmp;
    }

    /// <summary>Loads from disk without keeping the file locked.</summary>
    public static BitmapSource? LoadFile(string path)
    {
        try
        {
            var b = new BitmapImage();
            b.BeginInit(); b.CacheOption = BitmapCacheOption.OnLoad; b.CreateOptions = BitmapCreateOptions.IgnoreImageCache; b.UriSource = new Uri(path); b.EndInit(); b.Freeze();
            return b;
        }
        catch { return null; }
    }
}
