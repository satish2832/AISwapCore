using System.Diagnostics;
using System.Runtime.InteropServices;
using HyperSwapStudio.Core.Hardware;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;

namespace HyperSwapStudio.Infrastructure.Monitoring;

public sealed class PerformanceMonitor : IPerformanceMonitor
{
    private const double WindowSeconds = 3.0;
    private const int Samples = 120;

    private readonly object _gate = new();
    private readonly Queue<long> _capture = new(), _output = new(), _infer = new();
    private readonly double[] _inferMs = new double[Samples], _e2eMs = new double[Samples];
    private int _inferN, _e2eN;
    private long _dropped;
    private double _modelInit;
    private double _swapAge, _frameMs; private float _mouth;
    private readonly Timer _timer;
    private double _cpu; private double? _gpu, _gpuMem; private bool _gpuProbed, _gpuPresent;
    private ulong _prevIdle, _prevKernel, _prevUser;

    public PerformanceMonitor() { _timer = new Timer(_ => Sample(), null, 500, 2000); }

    [DllImport("kernel32.dll")] private static extern bool GetSystemTimes(out long idle, out long kernel, out long user);

    private void Sample()
    {
        try
        {
            if (GetSystemTimes(out var i, out var k, out var u))
            {
                ulong idle = (ulong)i, kernel = (ulong)k, user = (ulong)u;
                if (_prevKernel != 0)
                {
                    ulong total = (kernel - _prevKernel) + (user - _prevUser); // kernel time includes idle
                    ulong busy = total - (idle - _prevIdle);
                    if (total > 0) _cpu = Math.Clamp(100.0 * busy / total, 0, 100);
                }
                _prevIdle = idle; _prevKernel = kernel; _prevUser = user;
            }
            if (!_gpuProbed || _gpuPresent)
            {
                var g = NvidiaSmi.Query();
                _gpuProbed = true; _gpuPresent = g is not null;
                _gpu = g?.UtilizationPercent; _gpuMem = g?.MemoryUsedMb;
            }
        }
        catch { /* monitoring must never take the app down */ }
    }

    private static void Trim(Queue<long> q, long now) { long cutoff = now - (long)(WindowSeconds * Stopwatch.Frequency); while (q.Count > 0 && q.Peek() < cutoff) q.Dequeue(); }
    private static double Rate(Queue<long> q) => q.Count < 2 ? 0 : (q.Count - 1) / ((q.Last() - q.Peek()) / (double)Stopwatch.Frequency);

    public void RecordCapture() { lock (_gate) { _capture.Enqueue(Stopwatch.GetTimestamp()); } }
    public void RecordOutput(long captureTimestamp)
    {
        long now = Stopwatch.GetTimestamp();
        lock (_gate)
        {
            _output.Enqueue(now);
            _e2eMs[_e2eN++ % Samples] = (now - captureTimestamp) * 1000.0 / Stopwatch.Frequency;
        }
    }
    public void RecordInference(double ms) { lock (_gate) { _infer.Enqueue(Stopwatch.GetTimestamp()); _inferMs[_inferN++ % Samples] = ms; } }
    public void RecordDropped(int count = 1) => Interlocked.Add(ref _dropped, count);
    public void SetModelInitMs(double ms) => _modelInit = ms;
    public void RecordSwapAge(double ms) => _swapAge = _swapAge <= 0 ? ms : _swapAge * 0.9 + ms * 0.1;
    public void RecordMouthOpen(float open) => _mouth = open;
    public void RecordFrameProcessing(double ms) => _frameMs = _frameMs <= 0 ? ms : _frameMs * 0.9 + ms * 0.1;

    public void Reset()
    {
        lock (_gate) { _capture.Clear(); _output.Clear(); _infer.Clear(); _inferN = 0; _e2eN = 0; }
        Interlocked.Exchange(ref _dropped, 0); _swapAge = 0; _mouth = 0; _frameMs = 0;
    }

    public PerformanceSnapshot Snapshot()
    {
        long now = Stopwatch.GetTimestamp();
        double capFps, outFps, infFps, avg = 0, p50 = 0, p95 = 0, e2e = 0;
        lock (_gate)
        {
            Trim(_capture, now); Trim(_output, now); Trim(_infer, now);
            capFps = Rate(_capture); outFps = Rate(_output); infFps = Rate(_infer);
            int n = Math.Min(_inferN, Samples);
            if (n > 0) { var s = _inferMs.Take(n).OrderBy(x => x).ToArray(); avg = s.Average(); p50 = s[n / 2]; p95 = s[Math.Min(n - 1, (int)(n * 0.95))]; }
            int m = Math.Min(_e2eN, Samples);
            if (m > 0) e2e = _e2eMs.Take(m).Average();
        }
        return new PerformanceSnapshot(capFps, outFps, infFps, avg, p50, p95, e2e, Interlocked.Read(ref _dropped), _cpu, _gpu, _gpuMem,
            Process.GetCurrentProcess().WorkingSet64 / 1048576.0, _modelInit, _swapAge, _mouth, _frameMs);
    }

    public void Dispose() => _timer.Dispose();
}


