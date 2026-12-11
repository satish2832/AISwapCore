using System.Collections.ObjectModel;
using System.Diagnostics;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.WPF.Services;
using Serilog.Core;
using Serilog.Events;

namespace HyperSwapStudio.WPF.ViewModels;

public sealed partial class CameraSettingsViewModel : ViewModelBase
{
    private readonly ISettingsService _settings; private readonly ICameraService _camera; private readonly StudioSession _session; private readonly IDialogService _dialogs; private readonly IVideoPipeline _pipeline;
    public override string Title => "Camera Settings";
    public ObservableCollection<CameraInfo> Cameras { get; } = new();
    public IReadOnlyList<string> Resolutions { get; } = new[] { "320x240", "640x480", "800x600", "1280x720", "1920x1080" };
    public IReadOnlyList<int> FpsOptions { get; } = new[] { 5, 10, 15, 24, 30, 60 };

    [ObservableProperty] private CameraInfo? _selectedCamera;
    [ObservableProperty] private string _resolution = "640x480";
    [ObservableProperty] private int _fps = 30;
    [ObservableProperty] private string? _testVideo;
    [ObservableProperty] private string _status = "";
    [ObservableProperty] private bool _busy;
    [ObservableProperty] private string _previewButtonText = "Start camera preview";

    public CameraSettingsViewModel(ISettingsService settings, ICameraService camera, StudioSession session, IVideoPipeline pipeline, IDialogService dialogs)
    {
        _settings = settings; _camera = camera; _session = session; _pipeline = pipeline; _dialogs = dialogs;
        pipeline.StateChanged += (s, _) => Ui.Post(() => PreviewButtonText = s is PipelineState.Running or PipelineState.Starting ? "Stop camera" : "Start camera preview");
        Load();
    }

    public override void OnNavigatedTo() => Load();

    private void Load()
    {
        var s = _settings.Current;
        Resolution = $"{s.InputWidth}x{s.InputHeight}"; if (!Resolutions.Contains(Resolution)) Resolution = "640x480";
        Fps = s.InputFps; TestVideo = s.CameraFilePath;
    }

    [RelayCommand]
    private async Task RefreshAsync()
    {
        if (_pipeline.State is PipelineState.Running or PipelineState.Starting) { Status = "Stop the camera first; a camera that is in use cannot be probed."; return; }
        Busy = true;
        try
        {
            var found = await _camera.EnumerateAsync(6).ConfigureAwait(true);
            Cameras.Clear(); foreach (var c in found) Cameras.Add(c);
            SelectedCamera = Cameras.FirstOrDefault(c => c.Index == _settings.Current.CameraIndex) ?? Cameras.FirstOrDefault();
            Status = found.Count == 0 ? "No cameras found." : $"{found.Count} camera(s) found.";
        }
        finally { Busy = false; }
    }

    [RelayCommand] private void BrowseVideo() { var f = _dialogs.PickVideo(); if (f is not null) TestVideo = f; }
    [RelayCommand] private void ClearVideo() => TestVideo = null;

    [RelayCommand]
    private async Task ApplyAsync()
    {
        var parts = Resolution.Split('x');
        _settings.Update(s => { if (SelectedCamera is not null) s.CameraIndex = SelectedCamera.Index; s.InputWidth = int.Parse(parts[0]); s.InputHeight = int.Parse(parts[1]); s.InputFps = Fps; s.CameraFilePath = string.IsNullOrWhiteSpace(TestVideo) ? null : TestVideo; });
        await _settings.SaveAsync().ConfigureAwait(true);
        Status = "Saved. Changes apply the next time the camera starts.";
    }

    [RelayCommand]
    private async Task TogglePreviewAsync()
    {
        try
        {
            if (_pipeline.State is PipelineState.Running or PipelineState.Starting) await _session.StopAsync().ConfigureAwait(true);
            else { await ApplyAsync().ConfigureAwait(true); await _session.StartPreviewAsync().ConfigureAwait(true); Status = "Preview is shown on the Dashboard."; }
        }
        catch (Exception ex) { Status = ex.Message; _dialogs.Error("Camera", ex.Message); }
    }
}

public sealed partial class VideoSettingsViewModel : ViewModelBase
{
    private readonly ISettingsService _settings; private readonly OutputWindowService _output;
    public override string Title => "Video Settings";
    public IReadOnlyList<string> OutputResolutions { get; } = new[] { "320x240", "640x360", "640x480", "960x540", "1280x720", "1920x1080" };
    public IReadOnlyList<int> FpsOptions { get; } = new[] { 5, 10, 15, 24, 30, 60 };
    public IReadOnlyList<int> ProcessingWidths { get; } = new[] { 320, 480, 640, 960, 1280 };

    [ObservableProperty] private string _outputResolution = "640x480";
    [ObservableProperty] private int _outputFps = 30;
    [ObservableProperty] private int _processingWidth = 640;
    [ObservableProperty] private bool _mirror;
    [ObservableProperty] private bool _smoothMode = true;
    [ObservableProperty] private string _status = "";

    public VideoSettingsViewModel(ISettingsService settings, OutputWindowService output) { _settings = settings; _output = output; Load(); }
    public override void OnNavigatedTo() => Load();

    private void Load()
    {
        var s = _settings.Current;
        OutputResolution = $"{s.OutputWidth}x{s.OutputHeight}"; if (!OutputResolutions.Contains(OutputResolution)) OutputResolution = "640x480";
        OutputFps = s.OutputFps; ProcessingWidth = ProcessingWidths.Contains(s.ProcessingMaxWidth) ? s.ProcessingMaxWidth : 640; Mirror = s.MirrorOutput; SmoothMode = s.ReuseSwappedFace;
    }

    [RelayCommand]
    private async Task ApplyAsync()
    {
        var p = OutputResolution.Split('x');
        _settings.Update(s => { s.OutputWidth = int.Parse(p[0]); s.OutputHeight = int.Parse(p[1]); s.OutputFps = OutputFps; s.ProcessingMaxWidth = ProcessingWidth; s.MirrorOutput = Mirror; s.ReuseSwappedFace = SmoothMode; });
        await _settings.SaveAsync().ConfigureAwait(true);
        _output.Resize();
        Status = "Saved. Output resolution and mode apply immediately; input settings need a camera restart.";
    }
}

public sealed record ProviderChoice(InferenceMode Mode, string Label);
public sealed record FaceSwapModelChoice(string ModelId, string Label);
public sealed record FaceEnhancerChoice(string ModelId, string Label);

public sealed partial class InferenceSettingsViewModel : ViewModelBase
{
    private readonly ISettingsService _settings; private readonly IInferenceProviderFactory _factory; private readonly StudioSession _session; private readonly IFaceSwapEngine _engine;
    public override string Title => "Inference Settings";
    public IReadOnlyList<FaceSwapModelChoice> Models { get; } = new FaceSwapModelChoice[]
    {
        new("hyperswap_1a_256", "HyperSwap 1A"),
        new("hyperswap_1b_256", "HyperSwap 1B"),
        new("hyperswap_1c_256", "HyperSwap 1C"),
        new("alphaface_256", "AlphaFace (non-commercial research)"),
        new("live_portrait_512", "LivePortrait 512 (Full Head + Hair + Skin + Lip Sync — MIT)")
    };
    public IReadOnlyList<FaceEnhancerChoice> Enhancers { get; } = new FaceEnhancerChoice[]
    {
        new("none", "Off (fastest)"),
        new("gpen_bfr_256", "GPEN-BFR-256 (Fast HD — recommended on Intel GPU)"),
        new("gfpgan_1.4", "GFPGAN 1.4 (512px Ultra HD — best on NVIDIA RTX)")
    };
    public IReadOnlyList<ProviderChoice> Modes { get; } = new ProviderChoice[]
    {
        new(InferenceMode.Auto, "Auto (CUDA → Intel OpenVINO GPU → DirectML GPU → CPU)"),
        new(InferenceMode.OpenVino, "Intel OpenVINO GPU (fastest on Intel Core Ultra / Arc)"),
        new(InferenceMode.DirectMl, "DirectML GPU (Intel / AMD / NVIDIA DX12)"),
        new(InferenceMode.Cpu, "CPU"),
        new(InferenceMode.NvidiaGpu, "NVIDIA GPU (CUDA)")
    };
    public IReadOnlyList<PerformancePreset> Presets { get; } = Enum.GetValues<PerformancePreset>();
    public IReadOnlyList<FaceSelectionMode> Selections { get; } = Enum.GetValues<FaceSelectionMode>();
    public ObservableCollection<ProviderRow> Providers { get; } = new();

    [ObservableProperty] private FaceSwapModelChoice _selectedModel;
    [ObservableProperty] private FaceEnhancerChoice _selectedEnhancer;
    [ObservableProperty] private double _enhancerBlend = 0.8;
    [ObservableProperty] private string _enhancerModelStatus = "";
    [ObservableProperty] private string _modelStatusText = "Model unavailable";
    [ObservableProperty] private string _modelStatusState = "warn";
    [ObservableProperty] private ProviderChoice _mode;
    [ObservableProperty] private PerformancePreset _preset;
    [ObservableProperty] private double _confidence = 0.5;
    [ObservableProperty] private FaceSelectionMode _selection;
    [ObservableProperty] private bool _tracking = true;
    [ObservableProperty] private int _detectionInterval = 1;
    [ObservableProperty] private int _cpuThreads;
    [ObservableProperty] private double _maskBlur = 0.18;
    [ObservableProperty] private double _swapWeight = 0.75;
    [ObservableProperty] private double _sharpness = 0.35;
    [ObservableProperty] private bool _expressionTracking = true;
    [ObservableProperty] private bool _liveMouth = true;
    [ObservableProperty] private bool _colorCorrection = true;
    [ObservableProperty] private bool _faceShapeMask = true;
    [ObservableProperty] private bool _occlusionMask = true;
    [ObservableProperty] private string _qualityModelStatus = "";
    [ObservableProperty] private int _expressionInterval = 2;
    [ObservableProperty] private string _expressionModelStatus = "";
    [ObservableProperty] private string _status = "";
    [ObservableProperty] private string _activeProvider = "Not started";

    public InferenceSettingsViewModel(ISettingsService settings, IInferenceProviderFactory factory, StudioSession session, IFaceSwapEngine engine)
    {
        _settings = settings; _factory = factory; _session = session; _engine = engine; _mode = Modes[0]; _selectedModel = Models[0]; _selectedEnhancer = Enhancers[0];
        session.ProviderChanged += p => Ui.Post(() => { ActiveProvider = p?.DisplayName ?? "Not started"; RefreshModelStatus(); });
        session.StatusChanged += _ => Ui.Post(RefreshModelStatus);
        Load();
    }

    partial void OnSelectedModelChanged(FaceSwapModelChoice value) => RefreshModelStatus();
    partial void OnSelectedEnhancerChanged(FaceEnhancerChoice value) => RefreshEnhancerStatus();

    private void RefreshEnhancerStatus()
    {
        var id = SelectedEnhancer?.ModelId ?? "none";
        if (string.Equals(id, "none", StringComparison.OrdinalIgnoreCase))
        {
            EnhancerModelStatus = "Face enhancer disabled (lowest latency).";
            return;
        }
        var st = new HyperSwapStudio.AI.Models.ModelManager(_settings.Current.ModelDirectory).OptionalStatus(id);
        EnhancerModelStatus = st.Problem is null
            ? $"Face enhancer ({id}) found ({st.SizeBytes / 1048576.0:F1} MB)."
            : $"Face enhancer ({id}.onnx) is missing in Models folder.";
    }

    public override void OnNavigatedTo() { Load(); _ = ProbeAsync(); }

    private void RefreshModelStatus()
    {
        var s = _settings.Current;
        var modelId = SelectedModel?.ModelId ?? s.ModelVersion;
        var st = _engine.GetEngineStatus();
        if (st.State == EngineState.Faulted && string.Equals(_engine.ModelName, modelId, StringComparison.OrdinalIgnoreCase))
        {
            ModelStatusText = $"Model initialization failed: {st.Message}";
            ModelStatusState = "bad";
            return;
        }
        if (st.State == EngineState.Ready && string.Equals(_engine.ModelName, modelId, StringComparison.OrdinalIgnoreCase))
        {
            ModelStatusText = $"Model loaded ({modelId} on {st.ActiveProvider ?? "active provider"})";
            ModelStatusState = "good";
            return;
        }
        var mm = new HyperSwapStudio.AI.Models.ModelManager(s.ModelDirectory);
        var missing = mm.Validate(modelId, false).Where(m => m.Problem is not null).ToList();
        if (missing.Count == 0)
        {
            ModelStatusText = $"Ready to load ({modelId} files present)";
            ModelStatusState = "good";
        }
        else
        {
            ModelStatusText = $"Model unavailable (missing: {string.Join(", ", missing.Select(m => m.Name))})";
            ModelStatusState = "bad";
        }
    }

    private void Load()
    {
        var s = _settings.Current;
        SelectedModel = Models.FirstOrDefault(m => string.Equals(m.ModelId, s.ModelVersion, StringComparison.OrdinalIgnoreCase)) ?? Models[0];
        SelectedEnhancer = Enhancers.FirstOrDefault(e => string.Equals(e.ModelId, s.FaceEnhancer, StringComparison.OrdinalIgnoreCase)) ?? Enhancers[0];
        EnhancerBlend = s.EnhancerBlend;
        Mode = Modes.FirstOrDefault(m => m.Mode == s.InferenceMode) ?? Modes[0]; Preset = s.Preset; Confidence = s.DetectionConfidence; Selection = s.FaceSelection; Tracking = s.FaceTracking;
        DetectionInterval = s.DetectionInterval; CpuThreads = s.CpuThreads; MaskBlur = s.MaskBlur; SwapWeight = s.SwapWeight; Sharpness = s.Sharpness;
        ExpressionTracking = s.ExpressionTracking; LiveMouth = s.LiveMouth; ExpressionInterval = s.ExpressionInterval;
        ColorCorrection = s.ColorCorrection; FaceShapeMask = s.FaceShapeMask; OcclusionMask = s.OcclusionMask;
        var occ = new HyperSwapStudio.AI.Models.ModelManager(s.ModelDirectory).OptionalStatus(HyperSwapStudio.AI.Models.ModelManager.OccluderModel);
        QualityModelStatus = occ.Problem is null ? "Occlusion model (xseg_1) found." : "Occlusion model (xseg_1.onnx) is missing, so hands, glasses and microphones in front of the face will be swapped over. See MODEL_SETUP.md.";
        var lm = new HyperSwapStudio.AI.Models.ModelManager(s.ModelDirectory).OptionalStatus(HyperSwapStudio.AI.Models.ModelManager.LandmarkModel);
        ExpressionModelStatus = lm.Problem is null ? "Mouth-tracking model (peppa_wutz) found." : "Mouth-tracking model (peppa_wutz.onnx) is missing, so live mouth is unavailable. See MODEL_SETUP.md.";
        RefreshModelStatus();
        RefreshEnhancerStatus();
    }

    [RelayCommand]
    private async Task ProbeAsync()
    {
        var infos = await _factory.ProbeAllAsync(null).ConfigureAwait(true);
        Providers.Clear();
        foreach (var i in infos) Providers.Add(new ProviderRow(i.DisplayName, i.IsAvailable ? "Available" : "Not available", i.IsAvailable ? i.Details : (i.Error ?? i.Details), i.IsAvailable ? "good" : "warn"));
    }

    [RelayCommand]
    private async Task ApplyAsync()
    {
        _settings.Update(s => { s.ModelVersion = SelectedModel.ModelId; s.FaceEnhancer = SelectedEnhancer.ModelId; s.EnhancerBlend = (float)EnhancerBlend; s.InferenceMode = Mode.Mode; s.Preset = Preset; s.DetectionConfidence = (float)Confidence; s.FaceSelection = Selection; s.FaceTracking = Tracking; s.DetectionInterval = DetectionInterval; s.CpuThreads = CpuThreads; s.MaskBlur = (float)MaskBlur; s.SwapWeight = (float)SwapWeight; s.Sharpness = (float)Sharpness; s.ExpressionTracking = ExpressionTracking; s.LiveMouth = LiveMouth; s.ColorCorrection = ColorCorrection; s.FaceShapeMask = FaceShapeMask; s.OcclusionMask = OcclusionMask; s.ExpressionInterval = ExpressionInterval; });
        await _settings.SaveAsync().ConfigureAwait(true);
        RefreshModelStatus();
        RefreshEnhancerStatus();
        Status = "Saved. Model, enhancer, provider and thread changes take effect the next time processing starts; the other values apply live.";
    }
}

public sealed partial class AppSettingsViewModel : ViewModelBase
{
    private readonly ISettingsService _settings; private readonly LoggingLevelSwitch _level; private readonly IDialogService _dialogs;
    public override string Title => "Application Settings";
    public IReadOnlyList<string> Levels { get; } = new[] { "Debug", "Information", "Warning", "Error" };
    [ObservableProperty] private string _logLevel = "Information";
    [ObservableProperty] private int _retainedDays = 7;
    [ObservableProperty] private bool _obsAutoConnect;
    [ObservableProperty] private bool _consent;
    [ObservableProperty] private string _status = "";
    public string SettingsPath => _settings.SettingsPath;
    public string LogFolder => Program.LogDirectory;
    public string Guidance =>
        "Responsible use: only swap in faces of people who consented. Do not use this to deceive viewers, impersonate people, or bypass identity checks; disclose synthetic video to your audience. " +
        "Privacy: video, face images and embeddings are processed locally and never uploaded; logs never contain images, embeddings or passwords.";

    public AppSettingsViewModel(ISettingsService settings, LoggingLevelSwitch level, IDialogService dialogs) { _settings = settings; _level = level; _dialogs = dialogs; Load(); }
    public override void OnNavigatedTo() => Load();
    private void Load() { var s = _settings.Current; LogLevel = s.LogLevel; RetainedDays = s.LogRetainedDays; ObsAutoConnect = s.ObsAutoConnect; Consent = s.ResponsibleUseAccepted; }

    [RelayCommand]
    private async Task ApplyAsync()
    {
        _settings.Update(s => { s.LogLevel = LogLevel; s.LogRetainedDays = RetainedDays; s.ObsAutoConnect = ObsAutoConnect; s.ResponsibleUseAccepted = Consent; });
        if (Enum.TryParse<LogEventLevel>(LogLevel, out var l)) _level.MinimumLevel = l;
        await _settings.SaveAsync().ConfigureAwait(true);
        Status = "Saved. The log retention count applies on the next start.";
    }

    [RelayCommand] private void OpenLogFolder() => Process.Start(new ProcessStartInfo("explorer.exe", $"\"{LogFolder}\"") { UseShellExecute = true });
    [RelayCommand] private void OpenSettingsFolder() => Process.Start(new ProcessStartInfo("explorer.exe", $"\"{System.IO.Path.GetDirectoryName(SettingsPath)}\"") { UseShellExecute = true });
}

public sealed partial class LogsViewModel : ViewModelBase
{
    public override string Title => "Logs";
    public LogBuffer Buffer { get; }
    public LogsViewModel(LogBuffer buffer) { Buffer = buffer; }
    [RelayCommand] private void Clear() => Buffer.Lines.Clear();
    [RelayCommand] private void Copy() { try { System.Windows.Clipboard.SetText(string.Join(Environment.NewLine, Buffer.Lines.Select(l => l.Text))); } catch { } }
    [RelayCommand] private void OpenFolder() => Process.Start(new ProcessStartInfo("explorer.exe", $"\"{Program.LogDirectory}\"") { UseShellExecute = true });
}



