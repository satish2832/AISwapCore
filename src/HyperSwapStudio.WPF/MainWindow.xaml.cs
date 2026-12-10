using System.ComponentModel;
using System.Windows;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.WPF.ViewModels;

namespace HyperSwapStudio.WPF;

public partial class MainWindow : Window
{
    private readonly StudioSession _session;
    private bool _closing;

    public MainWindow(MainViewModel vm, StudioSession session)
    {
        InitializeComponent();
        DataContext = vm;
        _session = session;
    }

    // Stop the camera and processing first, then close: the camera light must go off the moment the user closes the app.
    protected override async void OnClosing(CancelEventArgs e)
    {
        if (_closing) return;
        e.Cancel = true; _closing = true;
        try { await _session.StopAsync(); } catch { /* shutting down anyway */ }
        System.Windows.Application.Current.Shutdown();
    }
}
