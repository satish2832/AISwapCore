using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace HyperSwapStudio.AI.InferenceProviders;

public sealed class InferenceProviderFactory : IInferenceProviderFactory
{
    private readonly ILogger _log;
    private readonly Func<IInferenceProvider> _cpuFactory;
    private readonly Func<IInferenceProvider> _directMlFactory;
    private readonly Func<IInferenceProvider> _openVinoFactory;
    private readonly Func<IInferenceProvider> _cudaFactory;

    public InferenceProviderFactory(ILogger<InferenceProviderFactory>? logger = null,
        Func<IInferenceProvider>? cpuFactory = null, Func<IInferenceProvider>? cudaFactory = null, Func<IInferenceProvider>? directMlFactory = null,
        Func<IInferenceProvider>? openVinoFactory = null)
    {
        _log = (ILogger?)logger ?? NullLogger.Instance;
        _cpuFactory = cpuFactory ?? (() => new CpuInferenceProvider(_log));
        _directMlFactory = directMlFactory ?? (() => new DirectMlInferenceProvider(0, _log));
        _openVinoFactory = openVinoFactory ?? (() => new OpenVinoInferenceProvider("GPU", _log));
        _cudaFactory = cudaFactory ?? (() => new CudaInferenceProvider(0, _log));
    }

    public async Task<IReadOnlyList<ProviderInfo>> ProbeAllAsync(string? validationModelPath, CancellationToken ct = default)
    {
        var result = new List<ProviderInfo>();
        await using var cpu = _cpuFactory();
        result.Add(await cpu.InitializeAsync(ct));
        await using var ov = _openVinoFactory();
        result.Add(await ov.InitializeAsync(ct));
        await using var dml = _directMlFactory();
        result.Add(await dml.InitializeAsync(ct));
        await using var cuda = _cudaFactory();
        result.Add(await cuda.InitializeAsync(ct));
        return result;
    }

    public async Task<ProviderSelection> SelectAsync(InferenceMode mode, string validationModelPath, bool allowCpuFallback, CancellationToken ct = default)
    {
        if (mode == InferenceMode.Cpu) return await SelectCpuAsync(false, null, ct);

        if (mode == InferenceMode.OpenVino)
        {
            var (ovSel, ovFail, ovInfo) = await TryProviderAsync(_openVinoFactory, "Intel OpenVINO GPU", validationModelPath, ct);
            if (ovSel is not null) return ovSel;
            var failedInfo = ovInfo with { IsAvailable = false, Error = ovFail };
            if (allowCpuFallback) return await SelectCpuAsync(true, $"Intel OpenVINO GPU mode unavailable: {ovFail} Using CPU instead.", ct);
            return new ProviderSelection(null, failedInfo, false,
                $"Intel OpenVINO GPU mode was selected but is unavailable: {ovFail}\nDo you want to fall back to CPU?", NeedsUserDecision: true);
        }

        if (mode == InferenceMode.DirectMl)
        {
            var (dmlSel, dmlFail, dmlInfo) = await TryProviderAsync(_directMlFactory, "DirectML GPU", validationModelPath, ct);
            if (dmlSel is not null) return dmlSel;
            var failedInfo = dmlInfo with { IsAvailable = false, Error = dmlFail };
            if (allowCpuFallback) return await SelectCpuAsync(true, $"DirectML GPU mode unavailable: {dmlFail} Using CPU instead.", ct);
            return new ProviderSelection(null, failedInfo, false,
                $"DirectML GPU mode was selected but is unavailable: {dmlFail}\nDo you want to fall back to CPU?", NeedsUserDecision: true);
        }

        // Auto or NvidiaGpu: try CUDA first.
        var (cudaSel, cudaFail, cudaInfo) = await TryProviderAsync(_cudaFactory, "CUDA", validationModelPath, ct);
        if (cudaSel is not null) return cudaSel;

        if (mode == InferenceMode.Auto)
        {
            var (ovSel, ovFail, _) = await TryProviderAsync(_openVinoFactory, "Intel OpenVINO GPU", validationModelPath, ct);
            if (ovSel is not null) return ovSel;
            var (dmlSel, dmlFail, _) = await TryProviderAsync(_directMlFactory, "DirectML GPU", validationModelPath, ct);
            if (dmlSel is not null) return dmlSel;
            return await SelectCpuAsync(true, $"GPU not used (CUDA: {cudaFail}; OpenVINO: {ovFail}; DirectML: {dmlFail})", ct, silent: true);
        }

        // NvidiaGpu explicitly requested but unusable.
        var failedCuda = cudaInfo with { IsAvailable = false, Error = cudaFail };
        if (allowCpuFallback) return await SelectCpuAsync(true, $"NVIDIA GPU mode unavailable: {cudaFail} Using CPU instead.", ct);
        return new ProviderSelection(null, failedCuda, false,
            $"NVIDIA GPU mode was selected but is unavailable: {cudaFail}\nDo you want to fall back to CPU?", NeedsUserDecision: true);
    }

    private async Task<(ProviderSelection? Selection, string? Failure, ProviderInfo Info)> TryProviderAsync(
        Func<IInferenceProvider> factory, string label, string validationModelPath, CancellationToken ct)
    {
        var provider = factory();
        var info = await provider.InitializeAsync(ct);
        string? failure = info.IsAvailable ? null : info.Error;
        if (info.IsAvailable)
        {
            try
            {
                await ValidateAsync(provider, validationModelPath, ct);
                _log.LogInformation("{Label} provider validated: {Info}", label, info.Details);
                return (new ProviderSelection(provider, provider.GetProviderInfo(), false, null), null, info);
            }
            catch (Exception ex) when (ex is HyperSwapException or InvalidOperationException)
            {
                failure = ex.Message;
                _log.LogWarning(ex, "{Label} provider failed validation", label);
            }
        }
        await provider.DisposeAsync();
        return (null, failure, info);
    }

    private async Task<ProviderSelection> SelectCpuAsync(bool fellBack, string? message, CancellationToken ct, bool silent = false)
    {
        var cpu = _cpuFactory();
        var info = await cpu.InitializeAsync(ct);
        return new ProviderSelection(cpu, info, fellBack && !silent, message);
    }

    /// <summary>Proves the provider really works: loads the real model and, for GPU, runs a zero-input inference.</summary>
    private static async Task ValidateAsync(IInferenceProvider provider, string modelPath, CancellationToken ct)
    {
        var model = await provider.LoadModelAsync(modelPath, new ModelLoadOptions(), ct);
        var inputs = model.Inputs.ToDictionary(i => i.Name, i => TensorData.Create(i.Shape.Select(d => d > 0 ? d : 1).ToArray()));
        await provider.RunInferenceAsync(model, inputs, ct);
    }
}
