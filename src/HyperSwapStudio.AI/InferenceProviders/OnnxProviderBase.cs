using System.Collections.Concurrent;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML.OnnxRuntime;

namespace HyperSwapStudio.AI.InferenceProviders;

/// <summary>Shared ONNX Runtime plumbing. Subclasses decide which execution provider is attached.</summary>
public abstract class OnnxProviderBase : IInferenceProvider
{
    private readonly ConcurrentDictionary<string, Lazy<OnnxModel>> _models = new();
    private readonly SemaphoreSlim _loadGate = new(1, 1);
    protected readonly ILogger Logger;
    protected ProviderInfo Info;
    private bool _disposed;

    protected OnnxProviderBase(ILogger? logger, ProviderKind kind, string displayName)
    {
        Logger = logger ?? NullLogger.Instance;
        Kind = kind;
        Info = new ProviderInfo(kind, displayName, false, "Not initialised");
    }

    public ProviderKind Kind { get; }

    public abstract Task<ProviderInfo> InitializeAsync(CancellationToken ct = default);
    protected abstract void ConfigureSession(SessionOptions options, ModelLoadOptions load);
    /// <summary>Simpler options to retry with when a session cannot be created; null = no retry.</summary>
    protected virtual ModelLoadOptions? Fallback(ModelLoadOptions options) => null;
    protected virtual Exception TranslateLoadFailure(string path, Exception ex) => new ModelIncompatibleException($"Could not load '{Path.GetFileName(path)}': {ex.Message}", ex);

    public ProviderInfo GetProviderInfo() => Info;
    public virtual bool IsAvailable() => Info.IsAvailable;

    public async Task<IInferenceModel> LoadModelAsync(string modelPath, ModelLoadOptions options, CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!File.Exists(modelPath)) throw new ModelMissingException($"Model file not found: {modelPath}");
        if (!IsAvailable()) throw new ProviderUnavailableException(Info.Error ?? $"{Info.DisplayName} is not available.");
        var key = $"{Path.GetFullPath(modelPath)}|{options.IntraOpThreads}|{options.EnableOptimizations}";
        await _loadGate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            var lazy = _models.GetOrAdd(key, _ => new Lazy<OnnxModel>(() => Create(modelPath, options)));
            try { return await Task.Run(() => lazy.Value, ct).ConfigureAwait(false); }
            catch { _models.TryRemove(key, out _); throw; }
        }
        finally { _loadGate.Release(); }
    }

    private OnnxModel Create(string modelPath, ModelLoadOptions options)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            using var so = new SessionOptions
            {
                GraphOptimizationLevel = options.EnableOptimizations ? GraphOptimizationLevel.ORT_ENABLE_ALL : GraphOptimizationLevel.ORT_DISABLE_ALL,
                ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                InterOpNumThreads = 1,
            };
            ConfigureSession(so, options);
            var session = new InferenceSession(modelPath, so);
            Logger.LogInformation("Loaded {Model} on {Provider} in {Ms:F0} ms", Path.GetFileName(modelPath), Info.DisplayName, sw.Elapsed.TotalMilliseconds);
            return new OnnxModel(Path.GetFileNameWithoutExtension(modelPath), session);
        }
        catch (Exception ex) when (ex is not HyperSwapException && Fallback(options) is not null)
        {
            Logger.LogWarning(ex, "Loading {Model} failed; retrying with simpler options", Path.GetFileName(modelPath));
            return Create(modelPath, Fallback(options)!);
        }
        catch (Exception ex) when (ex is not HyperSwapException)
        {
            Logger.LogError(ex, "Failed to load {Model} on {Provider}", Path.GetFileName(modelPath), Info.DisplayName);
            throw TranslateLoadFailure(modelPath, ex);
        }
    }

    public Task<IReadOnlyList<TensorData>> RunInferenceAsync(IInferenceModel model, IReadOnlyDictionary<string, TensorData> inputs, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return Task.Run(() => model.Run(inputs), ct);
    }

    public virtual ValueTask DisposeAsync()
    {
        if (_disposed) return ValueTask.CompletedTask;
        _disposed = true;
        foreach (var l in _models.Values) if (l.IsValueCreated) l.Value.Dispose();
        _models.Clear();
        _loadGate.Dispose();
        return ValueTask.CompletedTask;
    }
}
