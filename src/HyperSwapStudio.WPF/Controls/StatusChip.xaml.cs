using System.Windows;
using System.Windows.Controls;

namespace HyperSwapStudio.WPF.Controls;

public partial class StatusChip : UserControl
{
    public static readonly DependencyProperty TextProperty = DependencyProperty.Register(nameof(Text), typeof(string), typeof(StatusChip));
    public static readonly DependencyProperty StateProperty = DependencyProperty.Register(nameof(State), typeof(string), typeof(StatusChip));
    public string Text { get => (string)GetValue(TextProperty); set => SetValue(TextProperty, value); }
    public string State { get => (string)GetValue(StateProperty); set => SetValue(StateProperty, value); }
    public StatusChip() { InitializeComponent(); }
}
