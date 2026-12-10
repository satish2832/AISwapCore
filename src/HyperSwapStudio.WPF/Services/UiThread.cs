using System.Windows;

namespace HyperSwapStudio.WPF.Services;

public static class Ui
{
    /// <summary>Marshals to the UI thread (inline when no dispatcher exists, e.g. in tests).</summary>
    public static void Post(Action action)
    {
        var d = WpfApp.Current?.Dispatcher;
        if (d is null || d.CheckAccess()) action(); else d.BeginInvoke(action);
    }
}

