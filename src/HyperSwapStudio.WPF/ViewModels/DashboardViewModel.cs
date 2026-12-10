using System.Collections.ObjectModel;
using System.Windows;
using System.Windows.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CommunityToolkit.Mvvm.Messaging;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.WPF.Services;
using Microsoft.Extensions.Logging;

namespace HyperSwapStudio.WPF.ViewModels;

public sealed partial class DashboardViewModel : ViewModelBase
{
    private const string Consent =
        "HyperSwap Studio replaces a face in live video with the face from a photo.\n\n" +
        "• Only use photos of people who have given you their consent (including yourself).\n" +
        "• Do not use it to deceive viewers, impersonate someone, or bypass identity verification. Tell your audience when a face is synthetic.\n" +
        "• All processing happens locally; nothing is uploaded.\n\nDo you agree to use it responsibly?";

    private readonly StudioSession _session;
    private readonly ISettingsService _settings;
    private readonly ICameraService _camera;
    private readonly IVideoPipeline _pipeline;
    private readonly IPerformanceMonitor _perf;
    private readonly IFaceProfileStore _profiles;
    private readonly IObsClient _obs;
    private readonly OutputWindowService _output;
    private readonly IDialogService _dialogs;
    private readonly ILogger<DashboardViewModel> _log;
    private readonly DispatcherTimer _timer;

    public override string Title => "Dashboard";
    public FrameBridge Frames { get; }
    public ObservableCollection<CameraInfo> Cameras { get; } = new();
    public ObservableCollection<FaceProfile> Profiles { get; } = new();
    public ObservableCollection<string> Messages { get; } = new();
    public IReadOnlyList<PerformancePreset> Presets { get; } = Enum.GetValues<PerformancePreset>();

    [ObservableProperty] private CameraInfo? _selectedCamera;
    [ObservableProperty] private FaceProfile? _selectedProfile;
    [ObservableProperty] private PerformancePreset _selectedPreset = PerformancePreset.Balanced;

    [ObservableProperty] private string _providerText = "Not started";
    [ObservableProperty] private string _providerState = "";
    [ObservableProperty] private string _modelStatus = "Models not loaded";
    [ObservableProperty] private string _modelState = "";
    [ObservableProperty] private string _cameraStatus = "Camera off";
    [ObservableProperty] private string _cameraHealth = "";
    [ObservableProperty] private string _obsStatus = "OBS: disconnected";
    [ObservableProperty] private string _obsState = "";
    [ObservableProperty] private string _pipelineText = "Stopped";

    [ObservableProperty, NotifyCanExecuteChangedFor(nameof(StartCommand), nameof(PreviewCommand), nameof(StopCommand))] private bool _isBusy;
    [ObservableProperty, NotifyCanExecuteChangedFor(nameof(StartCommand), nameof(PreviewCommand), nameof(StopCommand))] private bool _isActive;
    [ObservableProperty] private bool _isProcessing;
    [ObservableProperty, NotifyPropertyChangedFor(nameof(OutputWindowText))] private bool _outputWindowOpen;
    public string OutputWindowText => OutputWindowOpen ? "Open" : "Closed";
    [ObservableProperty] private bool _cameraLive;

    [ObservableProperty] private string _captureFps = "–", _outputFps = "–", _inferenceFps = "–", _inferenceAvg = "–", _inferenceP95 = "–", _endToEnd = "–",
        _cpu = "–", _gpu = "n/a", _gpuMemory = "n/a", _appMemory = "–", _dropped = "0", _swapAge = "–", _mouthOpen = "–", _frameMs = "–";

    public DashboardViewModel(StudioSession session, ISettingsService settings, ICameraService camera, IVideoPipeline pipeline, IPerformanceMonitor perf,
        IFaceProfileStore profiles, IObsClient obs, FrameBridge frames, OutputWindowService output, IDialogService dialogs, ILogger<DashboardViewModel> log)
    {
        _session = session; _settings = settings; _camera = camera; _pipeline = pipeline; _perf = perf; _profiles = profiles; _obs = obs;
        Frames = frames; _output = output; _dialogs = dialogs; _log = log;

        session.StatusChanged += m => Ui.Post(() => { Add(m); ModelStatus = m; ModelState = m.StartsWith("Could not", StringComparison.Ordinal) ? "bad" : m.StartsWith("Loading", StringComparison.Ordinal) ? "warn" : "good"; });
        session.ProviderChanged += p => Ui.Post(() => { ProviderText = p is null ? "Not started" : p.DisplayName; ProviderState = p?.Kind is ProviderKind.Cuda or ProviderKind.DirectMl ? "good" : "warn"; });
        camera.StateChanged += (s, e) => Ui.Post(() => OnCameraState(s, e));
        pipeline.StateChanged += (s, e) => Ui.Post(() => OnPipelineState(s, e));
        obs.StateChanged += s => Ui.Post(() => OnObsState(s));
        output.OpenChanged += o => Ui.Post(() => OutputWindowOpen = o);
        WeakReferenceMessenger.Default.Register<ProfilesChangedMessage>(this, (_, _) => Ui.Post(ReloadProfiles));

        _timer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
        _timer.Tick += (_, _) => UpdateMetrics();
        _timer.Start();

        ReloadProfiles();
        SelectedPreset = settings.Current.Preset;
        _ = RefreshCamerasAsync();
    }

    public override void OnNavigatedTo() { ReloadProfiles(); }

    private void Add(string message)
    {
        Messages.Insert(0, $"{DateTime.Now:HH:mm:ss}  {message}");
        while (Messages.Count > 100) Messages.RemoveAt(Messages.Count - 1);
    }

    public void ReportStartup(string message) => Add(message);

    private void ReloadProfiles()
    {
        var keep = SelectedProfile?.Name ?? _settings.Current.ActiveProfile;
        Profiles.Clear();
        foreach (var p in _profiles.List()) Profiles.Add(p);
        SelectedProfile = Profiles.FirstOrDefault(p => p.Name == keep) ?? Profiles.FirstOrDefault();
    }

    [RelayCommand]
    private async Task RefreshCamerasAsync()
    {
        if (IsActive) { Add("Stop the camera before refreshing the camera list."); return; }
        try
        {
            var found = await _camera.EnumerateAsync(6).ConfigureAwait(true);
            Cameras.Clear(); foreach (var c in found) Cameras.Add(c);
            SelectedCamera = Cameras.FirstOrDefault(c => c.Index == _settings.Current.CameraIndex) ?? Cameras.FirstOrDefault();
            Add(found.Count == 0 ? "No cameras found. Check that a webcam is connected and not used by another app." : $"{found.Count} camera(s) found.");
        }
        catch (Exception ex) { _log.LogWarning(ex, "Camera enumeration failed"); Add("Camera enumeration failed: " + ex.Message); }
    }

    private bool CanStart() => !IsBusy;
    private bool CanStop() => IsActive || IsBusy;

    [RelayCommand(CanExecute = nameof(CanStart))]
    private async Task StartAsync()
    {
        if (!_settings.Current.ResponsibleUseAccepted)
        {
            if (!_dialogs.Confirm("Responsible use", Consent)) return;
            _settings.Update(s => s.ResponsibleUseAccepted = true);
        }
        if (SelectedProfile is null) { Add("Choose a source face profile first (import one on the Face Profiles page)."); return; }
        _settings.Update(s => { if (SelectedCamera is not null) s.CameraIndex = SelectedCamera.Index; s.ActiveProfile = SelectedProfile.Name; s.Preset = SelectedPreset; });
        IsBusy = true;
        try
        {
            await _session.StartProcessingAsync(msg => WpfApp.Current.Dispatcher.InvokeAsync(() => _dialogs.Confirm("Use CPU instead?", msg)).Task).ConfigureAwait(true);
            await _settings.SaveAsync().ConfigureAwait(true);
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            _log.LogError(ex, "Start failed");
            Add("Error: " + ex.Message);
            _dialogs.Error("Could not start processing", ex.Message);
        }
        finally { IsBusy = false; }
    }

    [RelayCommand(CanExecute = nameof(CanStart))]
    private async Task PreviewAsync()
    {
        if (SelectedCamera is not null) _settings.Update(s => s.CameraIndex = SelectedCamera.Index);
        IsBusy = true;
        try { await _session.StartPreviewAsync().ConfigureAwait(true); }
        catch (Exception ex) { Add("Error: " + ex.Message); _dialogs.Error("Camera preview failed", ex.Message); }
        finally { IsBusy = false; }
    }

    [RelayCommand(CanExecute = nameof(CanStop))]
    private async Task StopAsync()
    {
        IsBusy = true;
        try { await _session.StopAsync().ConfigureAwait(true); }
        finally { IsBusy = false; }
    }

    [RelayCommand] private void ToggleOutputWindow() => _output.Toggle();

    partial void OnSelectedPresetChanged(PerformancePreset value)
    {
        if (_settings.Current.Preset != value) _settings.Update(s => s.Preset = value); // applies live through StudioSession
    }

    private void OnCameraState(CameraState s, string? error)
    {
        CameraLive = s == CameraState.Streaming;
        CameraStatus = s switch
        {
            CameraState.Streaming => "Camera LIVE", CameraState.Connecting => "Camera connecting…", CameraState.Recovering => "Camera lost – reconnecting…",
            CameraState.Failed => "Camera failed", _ => "Camera off"
        };
        CameraHealth = s switch { CameraState.Streaming => "bad", CameraState.Failed => "bad", CameraState.Recovering or CameraState.Connecting => "warn", _ => "" }; // red while the camera is recording
        if (error is not null) Add(error);
    }

    private void OnPipelineState(PipelineState s, string? error)
    {
        IsActive = s is PipelineState.Running or PipelineState.Starting;
        IsProcessing = s == PipelineState.Running && _pipeline.EnableProcessing;
        PipelineText = s switch
        {
            PipelineState.Running => _pipeline.EnableProcessing ? "Processing" : "Preview only", PipelineState.Starting => "Starting…",
            PipelineState.Stopping => "Stopping…", PipelineState.Faulted => "Error", _ => "Stopped"
        };
        if (s == PipelineState.Faulted && error is not null) { Add("Pipeline error: " + error); }
    }

    private void OnObsState(ObsConnectionState s)
    {
        ObsStatus = "OBS: " + s.ToString().ToLowerInvariant();
        ObsState = s switch { ObsConnectionState.Connected => "good", ObsConnectionState.Failed => "bad", ObsConnectionState.Connecting => "warn", _ => "" };
    }

    private void UpdateMetrics()
    {
        var m = _perf.Snapshot();
        bool run = IsActive;
        CaptureFps = run ? $"{m.CaptureFps:F1}" : "–";
        OutputFps = run ? $"{m.OutputFps:F1}" : "–";
        InferenceFps = run && IsProcessing ? $"{m.InferenceFps:F1}" : "–";
        InferenceAvg = m.InferenceAvgMs > 0 ? $"{m.InferenceAvgMs:F0} ms" : "–";
        InferenceP95 = m.InferenceP95Ms > 0 ? $"{m.InferenceP95Ms:F0} ms" : "–";
        EndToEnd = run && m.EndToEndAvgMs > 0 ? $"{m.EndToEndAvgMs:F0} ms" : "–";
        Cpu = $"{m.CpuPercent:F0} %";
        Gpu = m.GpuPercent is { } g ? $"{g:F0} %" : "n/a";
        GpuMemory = m.GpuMemoryMb is { } gm ? $"{gm:F0} MB" : "n/a";
        AppMemory = $"{m.AppMemoryMb:F0} MB";
        Dropped = m.DroppedFrames.ToString();
        SwapAge = run && IsProcessing && m.SwapAgeMs > 0 ? $"{m.SwapAgeMs:F0} ms" : "–";
        MouthOpen = run && IsProcessing && m.MouthOpen > 0 ? $"{m.MouthOpen:F2}" : "–";
        FrameMs = run && IsProcessing && m.FrameProcessingMs > 0 ? $"{m.FrameProcessingMs:F0} ms" : "–";
    }
}


