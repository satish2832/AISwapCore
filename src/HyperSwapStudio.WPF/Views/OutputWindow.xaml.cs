using System.Windows;
using System.Windows.Data;
using System.Windows.Media;
using HyperSwapStudio.WPF.Services;

namespace HyperSwapStudio.WPF.Views;

public partial class OutputWindow : Window
{
    private int _pxW, _pxH;

    public OutputWindow(FrameBridge bridge, int pixelWidth, int pixelHeight)
    {
        InitializeComponent();
        Picture.SetBinding(System.Windows.Controls.Image.SourceProperty, new Binding(nameof(FrameBridge.ProcessedImage)) { Source = bridge });
        _pxW = pixelWidth; _pxH = pixelHeight;
        Left = 80; Top = 80;
        Loaded += (_, _) => SetPixelSize(_pxW, _pxH);
        DpiChanged += (_, _) => SetPixelSize(_pxW, _pxH);
    }

    /// <summary>Sizes the client area to exactly the requested pixel resolution, independent of display scaling.</summary>
    public void SetPixelSize(int w, int h)
    {
        _pxW = w; _pxH = h;
        var dpi = VisualTreeHelper.GetDpi(this);
        Width = w / dpi.DpiScaleX; Height = h / dpi.DpiScaleY;
    }
}
