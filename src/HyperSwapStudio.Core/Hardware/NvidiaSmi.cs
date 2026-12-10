using System.Diagnostics;
using System.Globalization;

namespace HyperSwapStudio.Core.Hardware;

public sealed record GpuStatus(string Name, string DriverVersion, double UtilizationPercent, double MemoryUsedMb, double MemoryTotalMb);

/// <summary>Reads NVIDIA GPU facts through nvidia-smi if a driver is installed. Returns null when unavailable; never throws.</summary>
public static class NvidiaSmi
{
    public static GpuStatus? Query(int timeoutMs = 2000)
    {
        try
        {
            var psi = new ProcessStartInfo("nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits")
            { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
            using var p = Process.Start(psi);
            if (p is null) return null;
            if (!p.WaitForExit(timeoutMs)) { try { p.Kill(true); } catch { } return null; }
            if (p.ExitCode != 0) return null;
            var line = p.StandardOutput.ReadLine();
            if (string.IsNullOrWhiteSpace(line)) return null;
            var parts = line.Split(',', StringSplitOptions.TrimEntries);
            if (parts.Length < 5) return null;
            double D(string s) => double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : 0;
            return new GpuStatus(parts[0], parts[1], D(parts[2]), D(parts[3]), D(parts[4]));
        }
        catch { return null; }
    }
}
