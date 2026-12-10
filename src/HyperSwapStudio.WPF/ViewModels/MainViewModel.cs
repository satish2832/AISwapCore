using CommunityToolkit.Mvvm.ComponentModel;

namespace HyperSwapStudio.WPF.ViewModels;

public sealed record NavItem(string Title, string Glyph, ViewModelBase ViewModel);

public sealed partial class MainViewModel : ObservableObject
{
    public IReadOnlyList<NavItem> Items { get; }
    [ObservableProperty] private NavItem? _current;

    public MainViewModel(DashboardViewModel dashboard, FaceProfilesViewModel profiles, ModelsViewModel models, CameraSettingsViewModel camera,
        VideoSettingsViewModel video, InferenceSettingsViewModel inference, ObsViewModel obs, PerformanceViewModel perf,
        AppSettingsViewModel app, LogsViewModel logs)
    {
        Items = new NavItem[]
        {
            new("Dashboard", "▣", dashboard), new("Face Profiles", "☺", profiles), new("AI Models", "◈", models), new("Camera Settings", "◉", camera),
            new("Video Settings", "▤", video), new("Inference Settings", "⚙", inference), new("OBS Integration", "◎", obs),
            new("Performance Monitor", "∿", perf), new("Application Settings", "☰", app), new("Logs", "≡", logs),
        };
        Current = Items[0];
    }

    partial void OnCurrentChanged(NavItem? value) => value?.ViewModel.OnNavigatedTo();
}
