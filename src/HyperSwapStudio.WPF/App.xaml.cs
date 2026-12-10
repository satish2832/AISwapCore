using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows;
using HyperSwapStudio.AI;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Application.Orchestration;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Infrastructure.Camera;
using HyperSwapStudio.Infrastructure.Configuration;
using HyperSwapStudio.Infrastructure.Monitoring;
using HyperSwapStudio.Infrastructure.OBS;
using HyperSwapStudio.Infrastructure.Storage;
using HyperSwapStudio.WPF.Services;
using HyperSwapStudio.WPF.ViewModels;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Serilog;
using Serilog.Core;
using Serilog.Events;

namespace HyperSwapStudio.WPF;

/// <summary>Paths shared by the app and its view-models.</summary>
public static class Program
{
    public static string LogDirectory { get; } = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperSwapStudio", "Logs");
}

public partial class App : System.Windows.Application
{
    private IHost? _host;

    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        DispatcherUnhandledException += (_, ex) =>
        {
            Log.Error(ex.Exception, "Unhandled UI exception");
            MessageBox.Show($"An unexpected error occurred:\n\n{ex.Exception.Message}\n\nDetails were written to the log.", "HyperSwap Studio", MessageBoxButton.OK, MessageBoxImage.Error);
            ex.Handled = true; // keep the app (and its shutdown path that stops the camera) alive
        };
        AppDomain.CurrentDomain.UnhandledException += (_, ex) => Log.Fatal(ex.ExceptionObject as Exception, "Fatal unhandled exception");
        TaskScheduler.UnobservedTaskException += (_, ex) => { Log.Error(ex.Exception, "Unobserved task exception"); ex.SetObserved(); };

        var settings = new SettingsService();
        settings.LoadAsync().GetAwaiter().GetResult();
        var s = settings.Current;
        var levelSwitch = new LoggingLevelSwitch(Enum.TryParse<LogEventLevel>(s.LogLevel, out var lvl) ? lvl : LogEventLevel.Information);
        var buffer = new LogBuffer();
        Log.Logger = new LoggerConfiguration()
            .MinimumLevel.ControlledBy(levelSwitch)
            .WriteTo.File(Path.Combine(Program.LogDirectory, "hyperswap-.log"), rollingInterval: RollingInterval.Day, retainedFileCountLimit: Math.Max(1, s.LogRetainedDays),
                outputTemplate: "{Timestamp:yyyy-MM-dd HH:mm:ss.fff} [{Level:u3}] {Message:lj}{NewLine}{Exception}")
            .WriteTo.Sink(buffer)
            .CreateLogger();

        var builder = Host.CreateApplicationBuilder();
        builder.Logging.ClearProviders();
        builder.Logging.AddSerilog(Log.Logger, dispose: true);
        var sv = builder.Services;
        sv.AddSingleton<ISettingsService>(settings);
        sv.AddSingleton(levelSwitch);
        sv.AddSingleton(buffer);
        sv.AddSingleton<ISecretProtector, DpapiSecretProtector>();
        sv.AddSingleton<IFaceProfileStore>(_ => new FaceProfileStore(settings.Current.ProfilesDirectory));
        sv.AddSingleton<ICameraService, CameraService>();
        sv.AddSingleton<IPerformanceMonitor, PerformanceMonitor>();
        sv.AddSingleton<IObsClient, ObsWebSocketClient>();
        sv.AddSingleton<IInferenceProviderFactory, InferenceProviderFactory>();
        sv.AddSingleton<IFaceSwapEngineFactory>(p => new FaceSwapEngineFactory(p.GetService<ILoggerFactory>()));
        sv.AddSingleton<IFaceSwapEngine, SwitchableFaceSwapEngine>();
        sv.AddSingleton<IFaceImageValidator>(p => new FaceImageValidator(() => new ModelManager(settings.Current.ModelDirectory), p.GetService<ILogger<FaceImageValidator>>()));
        sv.AddSingleton<IVideoPipeline, VideoPipeline>();
        sv.AddSingleton<StudioSession>();
        sv.AddSingleton<FaceProfileService>();
        sv.AddSingleton<ObsControlService>();
        sv.AddSingleton<IDialogService, DialogService>();
        sv.AddSingleton<FrameBridge>();
        sv.AddSingleton<OutputWindowService>();
        sv.AddSingleton<DashboardViewModel>(); sv.AddSingleton<FaceProfilesViewModel>(); sv.AddSingleton<ModelsViewModel>(); sv.AddSingleton<CameraSettingsViewModel>();
        sv.AddSingleton<VideoSettingsViewModel>(); sv.AddSingleton<InferenceSettingsViewModel>(); sv.AddSingleton<ObsViewModel>(); sv.AddSingleton<PerformanceViewModel>();
        sv.AddSingleton<AppSettingsViewModel>(); sv.AddSingleton<LogsViewModel>(); sv.AddSingleton<MainViewModel>();
        sv.AddSingleton<MainWindow>();
        _host = builder.Build();

        var window = _host.Services.GetRequiredService<MainWindow>();
        MainWindow = window;
        window.Show();
        _ = StartupDiagnosticsAsync(_host.Services);
    }

    /// <summary>Never blocks or fails startup: reports environment facts and model/provider readiness to the log and dashboard.</summary>
    private static async Task StartupDiagnosticsAsync(IServiceProvider sp)
    {
        var log = sp.GetRequiredService<ILogger<App>>();
        var dash = sp.GetRequiredService<DashboardViewModel>();
        var settings = sp.GetRequiredService<ISettingsService>().Current;
        try
        {
            var ver = Assembly.GetExecutingAssembly().GetName().Version;
            log.LogInformation("HyperSwap Studio {Version} starting on {Os}, {Runtime}, {Cores} logical cores", ver, RuntimeInformation.OSDescription, RuntimeInformation.FrameworkDescription, Environment.ProcessorCount);
            var mm = new ModelManager(settings.ModelDirectory);
            var bad = mm.Validate(settings.ModelVersion, false).Where(m => m.Problem is not null).ToList();
            var msg = bad.Count == 0 ? "Model files found." : $"Model files missing in {mm.ModelDirectory}: {string.Join(", ", bad.Select(b => b.Name))}. See AI Models page.";
            if (bad.Count == 0) log.LogInformation("{Message}", msg); else log.LogWarning("{Message}", msg);
            Ui.Post(() => dash.ReportStartup(msg));

            var providers = await sp.GetRequiredService<IInferenceProviderFactory>().ProbeAllAsync(null);
            foreach (var p in providers)
            {
                log.LogInformation("Provider {Name}: {State} {Detail}", p.DisplayName, p.IsAvailable ? "available" : "not available", p.IsAvailable ? p.Details : p.Error);
                var m = $"{p.DisplayName}: {(p.IsAvailable ? "available" : "not available")}";
                Ui.Post(() => dash.ReportStartup(m));
            }

            var obs = sp.GetRequiredService<ObsViewModel>();
            if (settings.ObsAutoConnect) await obs.ConnectAsync();
        }
        catch (Exception ex) { log.LogError(ex, "Startup diagnostics failed"); }
    }

    protected override void OnExit(ExitEventArgs e)
    {
        try
        {
            if (_host is not null)
            {
                _host.Services.GetService<FrameBridge>()?.Dispose();
                _host.Services.GetRequiredService<StudioSession>().DisposeAsync().AsTask().Wait(5000);
                _host.Services.GetRequiredService<IObsClient>().DisposeAsync().AsTask().Wait(3000);
                _host.Services.GetRequiredService<IPerformanceMonitor>().Dispose();
                _host.Dispose();
            }
        }
        catch (Exception ex) { Log.Error(ex, "Error during shutdown"); }
        Log.CloseAndFlush();
        base.OnExit(e);
    }
}
