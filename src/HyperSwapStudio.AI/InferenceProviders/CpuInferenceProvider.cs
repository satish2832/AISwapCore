using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;

namespace HyperSwapStudio.AI.InferenceProviders;

/// <summary>ONNX Runtime CPU execution provider. Needs no NVIDIA software and is always available.</summary>
public sealed class CpuInferenceProvider : OnnxProviderBase
{
    public CpuInferenceProvider(ILogger? logger = null) : base(logger, ProviderKind.Cpu, "CPU") { }

    public override Task<ProviderInfo> InitializeAsync(CancellationToken ct = default)
    {
        var hybrid = CpuTopology.PerformanceProcessors.Count > 0
            ? $", hybrid: {CpuTopology.PerformanceProcessors.Count} P-core threads + {CpuTopology.EfficiencyProcessors.Count} E-core threads"
            : "";
        Info = new ProviderInfo(ProviderKind.Cpu, "CPU", true,
            $"ONNX Runtime {OrtEnv.Instance().GetVersionString()} CPU EP, {Environment.ProcessorCount} logical cores{hybrid}");
        return Task.FromResult(Info);
    }

    protected override void ConfigureSession(SessionOptions options, ModelLoadOptions load)
    {
        int threads = load.IntraOpThreads;
        string? affinities = null;
        IReadOnlyList<int> pool = load.Cores switch
        {
            CoreClass.Performance => CpuTopology.PerformanceProcessors,
            CoreClass.Efficiency => CpuTopology.EfficiencyProcessors,
            _ => Array.Empty<int>()
        };
        if (pool.Count >= 2) (threads, affinities) = CpuTopology.BuildAffinities(threads, pool);
        if (threads > 0) options.IntraOpNumThreads = threads;
        if (affinities is not null) options.AddSessionConfigEntry("session.intra_op_thread_affinities", affinities);
        // Spinning worker threads would burn CPU that another model needs.
        options.AddSessionConfigEntry("session.intra_op.allow_spinning", "0");
        Logger.LogInformation("CPU session: {Threads} threads, cores {Cores}, affinities {Aff}", threads == 0 ? "auto" : threads.ToString(), load.Cores, affinities ?? "none");
    }

    /// <summary>If core pinning is rejected, retry without it rather than failing to load.</summary>
    protected override ModelLoadOptions? Fallback(ModelLoadOptions options) => options.Cores == CoreClass.Any ? null : options with { Cores = CoreClass.Any };
}
