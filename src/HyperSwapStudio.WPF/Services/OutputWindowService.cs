using System.Windows;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.WPF.Views;

namespace HyperSwapStudio.WPF.Services;

/// <summary>Manages the borderless, controls-free window that OBS captures with "Window Capture".</summary>
public sealed class OutputWindowService
{
    private readonly FrameBridge _bridge;
    private readonly ISettingsService _settings;
    private OutputWindow? _window;

    public OutputWindowService(FrameBridge bridge, ISettingsService settings) { _bridge = bridge; _settings = settings; }

    public bool IsOpen => _window is not null;
    public event Action<bool>? OpenChanged;

    public void Open()
    {
        if (_window is not null) { _window.Activate(); return; }
        _window = new OutputWindow(_bridge, _settings.Current.OutputWidth, _settings.Current.OutputHeight);
        _window.Closed += (_, _) => { _window = null; OpenChanged?.Invoke(false); };
        _window.Show();
        OpenChanged?.Invoke(true);
    }

    public void Close() => _window?.Close();
    public void Toggle() { if (IsOpen) Close(); else Open(); }

    /// <summary>Applies a new output resolution to an already-open window.</summary>
    public void Resize() => _window?.SetPixelSize(_settings.Current.OutputWidth, _settings.Current.OutputHeight);
}
