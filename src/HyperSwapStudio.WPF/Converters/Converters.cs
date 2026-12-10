using System.Globalization;
using System.Windows;
using System.Windows.Data;
using System.Windows.Media;

namespace HyperSwapStudio.WPF.Converters;

public sealed class BoolToVisibilityConverter : IValueConverter
{
    public object Convert(object value, Type targetType, object parameter, CultureInfo culture)
    {
        bool v = value is bool b && b; if (parameter as string == "invert") v = !v;
        return v ? Visibility.Visible : Visibility.Collapsed;
    }
    public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture) => throw new NotSupportedException();
}

public sealed class NullToVisibilityConverter : IValueConverter
{
    public object Convert(object value, Type targetType, object parameter, CultureInfo culture)
    {
        bool has = value is not null && !(value is string s && s.Length == 0); if (parameter as string == "invert") has = !has;
        return has ? Visibility.Visible : Visibility.Collapsed;
    }
    public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture) => throw new NotSupportedException();
}

public sealed class InverseBoolConverter : IValueConverter
{
    public object Convert(object value, Type targetType, object parameter, CultureInfo culture) => value is bool b ? !b : value;
    public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture) => value is bool b ? !b : value;
}

/// <summary>"good"/"warn"/"bad"/anything else -> status brush.</summary>
public sealed class StatusBrushConverter : IValueConverter
{
    public object Convert(object value, Type targetType, object parameter, CultureInfo culture)
    {
        var key = (value as string) switch { "good" => "GoodBrush", "warn" => "WarnBrush", "bad" => "BadBrush", _ => "MutedBrush" };
        return WpfApp.Current.TryFindResource(key) ?? Brushes.Gray;
    }
    public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture) => throw new NotSupportedException();
}

public static class Choices
{
    public static readonly int[] Intervals = { 1, 2, 3, 5, 10 };
    public static readonly int[] Threads = { 0, 2, 4, 6, 8, 10, 12, 16 };
    public static readonly int[] Days = { 1, 3, 7, 14, 30 };
    public static readonly int[] ExpressionIntervals = { 1, 2, 3, 4 };
}

