using System.Diagnostics;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace HyperSwapStudio.Application.Services;

/// <summary>
/// Use cases "start/stop processing". Owns the inference provider and engine lifetime so models stay loaded between runs
/// and are only reloaded when a relevant setting changes.
/// </summary>
public sealed class StudioSession : IAsyncDisposable
{
    private readonly ISettingsService _settings;
    private readonly IInferenceProviderFactory _providers;
    private readonly IFaceSwapEngine _engine;
    private readonly IFaceProfileStore _profiles;
    private readonly IVideoPipeline _pipeline;
    private readonly IPerformanceMonitor _perf;
    private readonly ILogger _log;
    private readonly SemaphoreSlim _gate = new(1, 1);

    private IInferenceProvider? _provider;
    private string? _engineKey;
    private string? _loadedProfile;

    public StudioSession(ISettingsService settings, IInferenceProviderFactory providers, IFaceSwapEngine engine,
        IFaceProfileStore profiles, IVideoPipeline pipeline, IPerformanceMonitor perf, ILogger<StudioSession>? logger = null)
    {
        _settings = settings; _providers = providers; _engine = engine; _profiles = profiles; _pipeline = pipeline; _perf = perf;
        _log = (ILogger?)logger ?? NullLogger.Instance;
        _settings.Changed += OnSettingsChanged;
    }

    public ProviderInfo? ActiveProvider { get; private set; }
    public string Status { get; private set; } = "Idle";
    public bool IsEngineReady => _engine.GetEngineStatus().State == EngineState.Ready;
    public event Action<string>? StatusChanged;
    public event Action<ProviderInfo?>? ProviderChanged;

    private void Report(string s) { Status = s; _log.LogInformation("{Status}", s); StatusChanged?.Invoke(s); }

    private void OnSettingsChanged(AppSettings s)
    {
        if (IsEngineReady) _engine.UpdateOptions(EngineOptionsFactory.Create(s)); // live-tunable values (confidence, mask, selection…)
    }

    /// <summary>Camera preview only (no AI).</summary>
    public async Task StartPreviewAsync(CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            await _pipeline.StopAsync().ConfigureAwait(false);
            _pipeline.EnableProcessing = false;
            await _pipeline.StartAsync(ct).ConfigureAwait(false);
            Report("Camera preview running");
        }
        finally { _gate.Release(); }
    }

    /// <param name="confirmCpuFallback">Asked when the user explicitly chose NVIDIA GPU but it cannot be used. Return true to continue on CPU.</param>
    public async Task StartProcessingAsync(Func<string, Task<bool>>? confirmCpuFallback = null, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            await _pipeline.StopAsync().ConfigureAwait(false);
            var s = _settings.Current;
            if (string.IsNullOrWhiteSpace(s.ActiveProfile)) throw new HyperSwapException("Select a source face profile first (Face Profiles page).");

            await EnsureEngineAsync(s, confirmCpuFallback, ct).ConfigureAwait(false);
            await EnsureSourceAsync(s, ct).ConfigureAwait(false);

            _pipeline.EnableProcessing = true;
            Report("Starting camera…");
            await _pipeline.StartAsync(ct).ConfigureAwait(false);
            Report($"Processing on {ActiveProvider?.DisplayName}");
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Report($"Could not start: {ex.Message}");
            throw;
        }
        finally { _gate.Release(); }
    }

    private async Task EnsureEngineAsync(AppSettings s, Func<string, Task<bool>>? confirm, CancellationToken ct)
    {
        var key = $"{s.ModelDirectory}|{s.ModelVersion}|{s.FaceEnhancer}|{s.InferenceMode}|{s.CpuThreads}";
        if (IsEngineReady && key == _engineKey) return;

        await _engine.ReleaseAsync().ConfigureAwait(false);
        if (_provider is not null) { await _provider.DisposeAsync().ConfigureAwait(false); _provider = null; }
        _loadedProfile = null;

        var mm = new ModelManager(s.ModelDirectory);
        mm.EnsureReady(s.ModelVersion);

        Report("Selecting inference provider…");
        var probePath = mm.PrimaryModelPath(s.ModelVersion);
        var sel = await _providers.SelectAsync(s.InferenceMode, probePath, allowCpuFallback: false, ct).ConfigureAwait(false);
        if (sel.NeedsUserDecision)
        {
            bool ok = confirm is not null && await confirm(sel.Message ?? "The selected provider is unavailable. Use CPU instead?").ConfigureAwait(false);
            if (!ok) throw new ProviderUnavailableException(sel.Info.Error ?? "The selected inference provider is unavailable.");
            sel = await _providers.SelectAsync(s.InferenceMode, probePath, allowCpuFallback: true, ct).ConfigureAwait(false);
        }
        if (sel.Provider is null) throw new ProviderUnavailableException(sel.Message ?? "No inference provider could be initialised.");
        if (sel.Message is not null) Report(sel.Message);

        _provider = sel.Provider;
        ActiveProvider = sel.Info;
        ProviderChanged?.Invoke(ActiveProvider);

        Report($"Loading models on {sel.Info.DisplayName}…");
        var sw = Stopwatch.StartNew();
        await _engine.InitializeAsync(_provider, EngineOptionsFactory.CreateConfig(s), ct).ConfigureAwait(false);
        _perf.SetModelInitMs(sw.Elapsed.TotalMilliseconds);
        _engineKey = key;
    }

    private async Task EnsureSourceAsync(AppSettings s, CancellationToken ct)
    {
        if (_loadedProfile == s.ActiveProfile && _engine.GetEngineStatus().SourceLoaded) return;
        Report($"Preparing source face '{s.ActiveProfile}'…");
        var images = _profiles.LoadImages(s.ActiveProfile!);
        try { await _engine.LoadSourceFacesAsync(images, ct).ConfigureAwait(false); }
        finally { foreach (var m in images) m.Dispose(); }
        _loadedProfile = s.ActiveProfile;
    }

    /// <summary>Switches the source face while running.</summary>
    public async Task ChangeProfileAsync(string profileName, CancellationToken ct = default)
    {
        _settings.Update(x => x.ActiveProfile = profileName);
        if (!IsEngineReady) return;
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        try { await EnsureSourceAsync(_settings.Current, ct).ConfigureAwait(false); }
        finally { _gate.Release(); }
    }

    /// <summary>Re-reads the active profile's photos (after a photo was added) without restarting.</summary>
    public async Task ReloadSourceAsync(CancellationToken ct = default)
    {
        if (!IsEngineReady || string.IsNullOrWhiteSpace(_settings.Current.ActiveProfile)) return;
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        try { _loadedProfile = null; await EnsureSourceAsync(_settings.Current, ct).ConfigureAwait(false); }
        finally { _gate.Release(); }
    }

    public async Task StopAsync()
    {
        await _pipeline.StopAsync().ConfigureAwait(false);
        Report(IsEngineReady ? "Camera stopped; models stay loaded" : "Camera stopped");
    }

    public async ValueTask DisposeAsync()
    {
        _settings.Changed -= OnSettingsChanged;
        await _pipeline.StopAsync().ConfigureAwait(false);
        await _engine.ReleaseAsync().ConfigureAwait(false);
        if (_provider is not null) await _provider.DisposeAsync().ConfigureAwait(false);
    }
}

