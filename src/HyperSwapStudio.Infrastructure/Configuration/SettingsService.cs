using System.Text.Json;
using System.Text.Json.Serialization;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace HyperSwapStudio.Infrastructure.Configuration;

public sealed class SettingsService : ISettingsService
{
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true, Converters = { new JsonStringEnumConverter() }, PropertyNameCaseInsensitive = true };
    private readonly ILogger _log;
    private readonly object _gate = new();
    private readonly SemaphoreSlim _io = new(1, 1);

    public SettingsService(string? path = null, ILogger<SettingsService>? logger = null)
    {
        SettingsPath = path ?? DefaultPath;
        _log = (ILogger?)logger ?? NullLogger.Instance;
        Current = new AppSettings();
    }

    public static string DefaultPath => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "HyperSwapStudio", "settings.json");
    public AppSettings Current { get; private set; }
    public string SettingsPath { get; }
    public event Action<AppSettings>? Changed;

    public async Task LoadAsync(CancellationToken ct = default)
    {
        await _io.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            if (!File.Exists(SettingsPath)) { Current = new AppSettings(); return; }
            try
            {
                await using var s = File.OpenRead(SettingsPath);
                var loaded = await JsonSerializer.DeserializeAsync<AppSettings>(s, Json, ct).ConfigureAwait(false);
                Current = Sanitize(loaded ?? new AppSettings());
            }
            catch (JsonException ex)
            {
                var backup = SettingsPath + ".corrupt";
                try { File.Copy(SettingsPath, backup, true); } catch { /* best effort */ }
                _log.LogError(ex, "Settings file was corrupt; defaults restored (backup: {Backup})", backup);
                Current = new AppSettings();
            }
        }
        finally { _io.Release(); }
    }

    public async Task SaveAsync(CancellationToken ct = default)
    {
        await _io.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(SettingsPath)!);
            string json; lock (_gate) json = JsonSerializer.Serialize(Current, Json);
            var tmp = SettingsPath + ".tmp";
            await File.WriteAllTextAsync(tmp, json, ct).ConfigureAwait(false);
            File.Move(tmp, SettingsPath, overwrite: true);
        }
        finally { _io.Release(); }
    }

    public void Update(Action<AppSettings> mutate)
    {
        AppSettings snapshot;
        lock (_gate) { var c = Current.Clone(); mutate(c); Current = Sanitize(c); snapshot = Current; }
        Changed?.Invoke(snapshot);
    }

    /// <summary>Clamps hand-edited or stale values into supported ranges.</summary>
    private static AppSettings Sanitize(AppSettings s)
    {
        s.InputWidth = Math.Clamp(s.InputWidth, 160, 3840); s.InputHeight = Math.Clamp(s.InputHeight, 120, 2160);
        s.OutputWidth = Math.Clamp(s.OutputWidth, 160, 3840); s.OutputHeight = Math.Clamp(s.OutputHeight, 120, 2160);
        s.InputFps = Math.Clamp(s.InputFps, 1, 120); s.OutputFps = Math.Clamp(s.OutputFps, 1, 120);
        s.DetectionConfidence = Math.Clamp(s.DetectionConfidence, 0.1f, 0.99f);
        s.DetectionInterval = Math.Clamp(s.DetectionInterval, 1, 30);
        s.CpuThreads = Math.Clamp(s.CpuThreads, 0, 64);
        s.MaskBlur = Math.Clamp(s.MaskBlur, 0f, 1f);
        s.SwapWeight = Math.Clamp(s.SwapWeight, 0f, 1f);
        s.Sharpness = Math.Clamp(s.Sharpness, 0f, 1f);
        s.EnhancerBlend = Math.Clamp(s.EnhancerBlend, 0f, 1f);
        if (string.IsNullOrWhiteSpace(s.FaceEnhancer)) s.FaceEnhancer = "none";
        s.ExpressionInterval = Math.Clamp(s.ExpressionInterval, 1, 6);
        s.ProcessingMaxWidth = Math.Clamp(s.ProcessingMaxWidth, 160, 3840);
        s.ObsPort = s.ObsPort is < 1 or > 65535 ? 4455 : s.ObsPort;
        s.CameraIndex = Math.Max(0, s.CameraIndex);
        return s;
    }
}

