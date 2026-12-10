using System.Runtime.InteropServices;

namespace HyperSwapStudio.AI.InferenceProviders;

/// <summary>
/// Reads the CPU's core classes from Windows (GetSystemCpuSetInformation.EfficiencyClass; higher = faster core).
/// On hybrid Intel CPUs this separates P-core threads from E-core threads. Measured on an i5-1350P: pinning ONNX Runtime's
/// threads to the P-core threads made a HyperSwap inference 2.3x faster (1.6 s to 0.7 s) and far more consistent.
/// </summary>
public static class CpuTopology
{
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetSystemCpuSetInformation(IntPtr information, uint bufferLength, out uint returnedLength, IntPtr process, uint flags);

    private static readonly Lazy<(int[] perf, int[] eff)> Cached = new(Read);

    /// <summary>Logical processor indices of the fastest class; empty when the CPU is not hybrid or the topology is unknown.</summary>
    public static IReadOnlyList<int> PerformanceProcessors => Cached.Value.perf;

    /// <summary>Logical processor indices of the slowest class; empty when the CPU is not hybrid or the topology is unknown.</summary>
    public static IReadOnlyList<int> EfficiencyProcessors => Cached.Value.eff;

    private static (int[] perf, int[] eff) Read()
    {
        var none = (Array.Empty<int>(), Array.Empty<int>());
        try
        {
            if (!OperatingSystem.IsWindows()) return none;
            GetSystemCpuSetInformation(IntPtr.Zero, 0, out var needed, IntPtr.Zero, 0);
            if (needed == 0) return none;
            var buf = Marshal.AllocHGlobal((int)needed);
            try
            {
                if (!GetSystemCpuSetInformation(buf, needed, out var got, IntPtr.Zero, 0)) return none;
                var entries = new List<(int index, int eff, int group)>();
                for (uint off = 0; off + 24 <= got;)
                {
                    uint size = (uint)Marshal.ReadInt32(buf, (int)off);
                    if (size < 24) break;
                    if (Marshal.ReadInt32(buf, (int)off + 4) == 0) // CpuSetInformation
                        entries.Add((Marshal.ReadByte(buf, (int)off + 14), Marshal.ReadByte(buf, (int)off + 18), Marshal.ReadInt16(buf, (int)off + 12)));
                    off += size;
                }
                return Split(entries.Select(e => (e.index, e.eff)).ToList(), entries.Any(e => e.group != 0));
            }
            finally { Marshal.FreeHGlobal(buf); }
        }
        catch { return none; }
    }

    /// <summary>Pure classification step. Returns empty sets for homogeneous CPUs or multi-group (more than 64 thread) systems.</summary>
    public static (int[] perf, int[] eff) Split(IReadOnlyList<(int index, int eff)> cpus, bool multiGroup = false)
    {
        if (multiGroup || cpus.Count == 0) return (Array.Empty<int>(), Array.Empty<int>());
        int max = cpus.Max(c => c.eff), min = cpus.Min(c => c.eff);
        if (max == min) return (Array.Empty<int>(), Array.Empty<int>());
        return (cpus.Where(c => c.eff == max).Select(c => c.index).OrderBy(i => i).ToArray(),
                cpus.Where(c => c.eff == min).Select(c => c.index).OrderBy(i => i).ToArray());
    }

    /// <summary>
    /// ORT "session.intra_op_thread_affinities" string for the requested thread count: the calling thread is not pinned and each worker
    /// gets one distinct processor from the pool. Returns the usable thread count and the string (null = do not pin).
    /// </summary>
    public static (int threads, string? affinities) BuildAffinities(int requestedThreads, IReadOnlyList<int> pool)
    {
        if (pool.Count < 2) return (requestedThreads, null);
        int threads = Math.Clamp(requestedThreads <= 0 ? pool.Count : requestedThreads, 1, pool.Count);
        if (threads == 1) return (1, null);
        return (threads, string.Join(";", pool.Skip(1).Take(threads - 1)));
    }
}
