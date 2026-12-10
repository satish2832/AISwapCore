using System.Windows;
using System.Windows.Controls;
using HyperSwapStudio.WPF.ViewModels;

namespace HyperSwapStudio.WPF.Views;

public partial class ObsView : UserControl
{
    public ObsView() { InitializeComponent(); }

    // UI glue only: PasswordBox cannot be data-bound by design, so hand the value to the view-model.
    private void OnPasswordChanged(object sender, RoutedEventArgs e)
    {
        if (DataContext is ObsViewModel vm && sender is PasswordBox pb && pb.Password.Length > 0) vm.SetPassword(pb.Password);
    }
}
