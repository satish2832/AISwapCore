using System.Windows;
using System.Windows.Media;
using System.Windows.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using HyperSwapStudio.Core.Interfaces;

namespace HyperSwapStudio.WPF.ViewModels;

public sealed partial class PerformanceViewModel : ViewModelBase
{
    private const int Points = 60;
    private readonly IPerformanceMonitor _perf;
    private readonly DispatcherTimer _timer;
    private readonly Queue<double> _out = new(), _inf = new(), _lat = new(), _cpu = new();

    public override string Title => "Performance Monitor";

    [ObservableProperty] private PointCollection _outputFpsLine = new();
    [ObservableProperty] private PointCollection _inferenceMsLine = new();
    [ObservableProperty] private PointCollection _latencyLine = new();
    [ObservableProperty] private PointCollection _cpuLine = new();
    [ObservableProperty] private string _summary = "Start processing to see live measurements.";
    [ObservableProperty] private double _cpuPercent, _gpuPercent, _memoryMb;
    [ObservableProperty] private string _gpuText = "No NVIDIA GPU data (nvidia-smi not found)";
    [ObservableProperty] private string _initText = "–";

    public PerformanceViewModel(IPerformanceMonitor perf)
    {
        _perf = perf;
        _timer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
        _timer.Tick += (_, _) => Tick();
        _timer.Start();
    }

    private static PointCollection Build(Queue<double> q, double max)
    {
        var pc = new PointCollection(); int i = 0; double step = 300.0 / (Points - 1);
        foreach (var v in q) pc.Add(new Point(i++ * step, 80 - Math.Clamp(v / Math.Max(max, 1e-6), 0, 1) * 78));
        pc.Freeze(); return pc;
    }

    private static void Push(Queue<double> q, double v) { q.Enqueue(v); while (q.Count > Points) q.Dequeue(); }

    private void Tick()
    {
        var m = _perf.Snapshot();
        Push(_out, m.OutputFps); Push(_inf, m.InferenceAvgMs); Push(_lat, m.EndToEndAvgMs); Push(_cpu, m.CpuPercent);
        OutputFpsLine = Build(_out, Math.Max(30, _out.Max())); InferenceMsLine = Build(_inf, Math.Max(100, _inf.Max()));
        LatencyLine = Build(_lat, Math.Max(100, _lat.Max())); CpuLine = Build(_cpu, 100);
        CpuPercent = m.CpuPercent; MemoryMb = m.AppMemoryMb; GpuPercent = m.GpuPercent ?? 0;
        GpuText = m.GpuPercent is null ? "No NVIDIA GPU data (nvidia-smi not found)" : $"GPU {m.GpuPercent:F0} %  ·  {m.GpuMemoryMb:F0} MB used";
        InitText = m.ModelInitMs > 0 ? $"{m.ModelInitMs / 1000:F1} s" : "–";
        Summary = $"Capture {m.CaptureFps:F1} fps · Output {m.OutputFps:F1} fps · Inference {m.InferenceFps:F2}/s (avg {m.InferenceAvgMs:F0} ms, p50 {m.InferenceP50Ms:F0}, p95 {m.InferenceP95Ms:F0}) · End-to-end {m.EndToEndAvgMs:F0} ms · Dropped {m.DroppedFrames}";
    }
}
