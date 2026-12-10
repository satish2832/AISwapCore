using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.WPF.Services;
using Microsoft.Extensions.Logging;

namespace HyperSwapStudio.WPF.ViewModels;

public sealed partial class ObsViewModel : ViewModelBase
{
    private readonly ObsControlService _obs; private readonly ISettingsService _settings; private readonly OutputWindowService _output; private readonly IDialogService _dialogs; private readonly ILogger<ObsViewModel> _log;
    private string? _newPassword;

    public override string Title => "OBS Integration";
    public ObservableCollection<string> Scenes { get; } = new();

    [ObservableProperty] private string _host = "127.0.0.1";
    [ObservableProperty] private int _port = 4455;
    [ObservableProperty] private string _statusText = "Disconnected";
    [ObservableProperty] private string _statusState = "";
    [ObservableProperty, NotifyCanExecuteChangedFor(nameof(DisconnectCommand), nameof(RefreshScenesCommand), nameof(SwitchSceneCommand), nameof(StartStreamCommand), nameof(StopStreamCommand))] private bool _isConnected;
    [ObservableProperty] private string? _selectedScene;
    [ObservableProperty] private string _currentScene = "–";
    [ObservableProperty] private bool _streaming;
    [ObservableProperty] private bool _outputOpen;
    [ObservableProperty] private bool _hasSavedPassword;
    [ObservableProperty] private string _message = "";

    public string WindowCaptureSteps =>
        "1. Click 'Open output window' (a clean, borderless window showing only the processed video).\n" +
        "2. In OBS: Sources ▸ + ▸ Window Capture.\n" +
        "3. Window: pick \"[HyperSwapStudio.WPF.exe]: HyperSwap Output\". Capture Method: Windows 10 (1903 and up). Untick 'Capture Cursor'.\n" +
        "4. Keep the output window open and not minimised (you may cover it with other windows). Set the OBS canvas to the same resolution as the output (Video Settings).\n" +
        "Note: this is Window Capture, not a virtual camera. Apps such as Zoom/Teams need OBS's own Virtual Camera for that.";

    [ObservableProperty] private string _audioSyncAdvice = "Start processing to measure video latency.";

    public ObsViewModel(ObsControlService obs, ISettingsService settings, OutputWindowService output, IDialogService dialogs, ILogger<ObsViewModel> log, IPerformanceMonitor perf)
    {
        _obs = obs; _settings = settings; _output = output; _dialogs = dialogs; _log = log;
        var timer = new System.Windows.Threading.DispatcherTimer { Interval = TimeSpan.FromSeconds(2) };
        timer.Tick += (_, _) =>
        {
            var m = perf.Snapshot();
            AudioSyncAdvice = m.EndToEndAvgMs <= 0
                ? "Start processing to measure video latency."
                : $"This app never touches your microphone, so OBS receives the original audio untouched. Video arrives about {m.EndToEndAvgMs:F0} ms after the camera captured it " +
                  $"(measured inside the app; Window Capture adds roughly one more frame). To re-sync lips and voice, in OBS open Audio Mixer ▸ ⚙ ▸ Advanced Audio Properties and set the microphone's Sync Offset to about {Math.Round((m.EndToEndAvgMs + 35) / 10) * 10:F0} ms.";
        };
        timer.Start();
        obs.Client.StateChanged += s => Ui.Post(() => OnState(s));
        output.OpenChanged += o => Ui.Post(() => OutputOpen = o);
        Load();
    }

    public override void OnNavigatedTo() => Load();
    private void Load() { Host = _settings.Current.ObsHost; Port = _settings.Current.ObsPort; HasSavedPassword = _obs.HasSavedPassword; OutputOpen = _output.IsOpen; }

    /// <summary>Called by the view's PasswordBox; the value is encrypted (DPAPI) before it is stored and is never logged.</summary>
    public void SetPassword(string password) => _newPassword = password;

    private void OnState(ObsConnectionState s)
    {
        IsConnected = s == ObsConnectionState.Connected;
        StatusText = s switch { ObsConnectionState.Connected => "Connected", ObsConnectionState.Connecting => "Connecting…", ObsConnectionState.Failed => "Failed: " + _obs.Client.LastError, _ => "Disconnected" };
        StatusState = s switch { ObsConnectionState.Connected => "good", ObsConnectionState.Failed => "bad", ObsConnectionState.Connecting => "warn", _ => "" };
    }

    [RelayCommand]
    public async Task ConnectAsync()
    {
        _settings.Update(s => { s.ObsHost = Host.Trim(); s.ObsPort = Port; });
        if (_newPassword is not null) { _obs.SavePassword(_newPassword); _newPassword = null; HasSavedPassword = _obs.HasSavedPassword; }
        await _settings.SaveAsync().ConfigureAwait(true);
        try { await _obs.ConnectAsync().ConfigureAwait(true); await LoadSceneInfoAsync().ConfigureAwait(true); Message = ""; }
        catch (ObsException ex) { Message = ex.Message; }
        catch (Exception ex) { _log.LogError(ex, "OBS connect failed"); Message = ex.Message; }
    }

    [RelayCommand(CanExecute = nameof(IsConnected))] private async Task DisconnectAsync() { await _obs.Client.DisconnectAsync().ConfigureAwait(true); Scenes.Clear(); }

    private async Task LoadSceneInfoAsync()
    {
        var scenes = await _obs.Client.GetScenesAsync().ConfigureAwait(true);
        Scenes.Clear(); foreach (var s in scenes) Scenes.Add(s);
        CurrentScene = await _obs.Client.GetCurrentSceneAsync().ConfigureAwait(true);
        SelectedScene = CurrentScene;
        Streaming = await _obs.Client.GetStreamingActiveAsync().ConfigureAwait(true);
    }

    [RelayCommand(CanExecute = nameof(IsConnected))] private Task RefreshScenesAsync() => Guard(LoadSceneInfoAsync);
    [RelayCommand(CanExecute = nameof(IsConnected))] private Task SwitchSceneAsync() => Guard(async () => { if (SelectedScene is not null) { await _obs.Client.SetCurrentSceneAsync(SelectedScene).ConfigureAwait(true); CurrentScene = SelectedScene; } });
    [RelayCommand(CanExecute = nameof(IsConnected))]
    private Task StartStreamAsync() => Guard(async () =>
    {
        if (!_dialogs.Confirm("Start streaming", "This tells OBS to go live with its current scene and stream settings. Continue?")) return;
        try { await _obs.Client.StartStreamingAsync().ConfigureAwait(true); Streaming = true; }
        catch (ObsException ex)
        {
            // The connection is fine; OBS itself refused to go live. By far the most common cause is a missing stream destination.
            throw new ObsException("OBS could not start streaming (the connection to OBS is fine). Most often no stream destination is set: in OBS open Settings ▸ Stream, choose a service and enter your stream key (or Custom… with an RTMP server). " +
                                   "To test without going live, use OBS's Start Recording or Start Virtual Camera instead. OBS said: " + ex.Message, ex);
        }
    });
    [RelayCommand(CanExecute = nameof(IsConnected))] private Task StopStreamAsync() => Guard(async () => { await _obs.Client.StopStreamingAsync().ConfigureAwait(true); Streaming = false; });

    [RelayCommand] private void ToggleOutputWindow() => _output.Toggle();

    private async Task Guard(Func<Task> action)
    {
        try { await action().ConfigureAwait(true); Message = ""; }
        catch (ObsException ex) { Message = ex.Message; }
        catch (Exception ex) { _log.LogError(ex, "OBS operation failed"); Message = ex.Message; }
    }
}
