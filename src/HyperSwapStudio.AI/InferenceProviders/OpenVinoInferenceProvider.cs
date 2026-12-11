using System.Collections.Concurrent;
using System.Diagnostics;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
#if OPENVINO
using Sdcb.OpenVINO;
#endif

namespace HyperSwapStudio.AI.InferenceProviders;

/// <summary>
/// Native Intel OpenVINO GPU execution provider (FP16 with persistent kernel cache).
/// Unlocks Intel Arc / Core Ultra XMX engines (up to 6x faster LivePortrait 512 and 2x faster HyperSwap vs DirectML).
/// </summary>
public sealed class OpenVinoInferenceProvider : IInferenceProvider
{
    private readonly string _device;
    private readonly ILogger _log;
    private readonly ConcurrentDictionary<string, IInferenceModel> _models = new(StringComparer.OrdinalIgnoreCase);
    private ProviderInfo _info;
    private bool _initialized;

    public OpenVinoInferenceProvider(string device = "GPU", ILogger? logger = null)
    {
        _device = device;
        _log = logger ?? NullLogger.Instance;
        _info = new(ProviderKind.OpenVino, $"Intel OpenVINO ({device})", false, "Not initialised");
    }

    public ProviderKind Kind => ProviderKind.OpenVino;
    public ProviderInfo GetProviderInfo() => _info;
    public bool IsAvailable() => _initialized && _info.IsAvailable;

    public Task<ProviderInfo> InitializeAsync(CancellationToken ct = default)
    {
#if OPENVINO
        try
        {
            var core = OVCore.Shared;
            var devices = core.AvailableDevices;
            if (devices.Contains(_device, StringComparer.OrdinalIgnoreCase))
            {
                string fullName = _device;
                try { fullName = core.GetProperty(_device, PropertyKeys.DeviceFullName); } catch { }
                try
                {
                    var cacheDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperSwapStudio", "OpenVinoCache");
                    Directory.CreateDirectory(cacheDir);
                    core.SetDeviceProperty(_device, PropertyKeys.CacheDir, cacheDir);
                }
                catch (Exception ex) { _log.LogDebug(ex, "Could not configure OpenVINO disk cache"); }

                _initialized = true;
                _info = new ProviderInfo(ProviderKind.OpenVino, $"Intel OpenVINO ({_device})", true, $"OpenVINO {OVCore.Version.BuildNumber} {_device}: {fullName}");
                return Task.FromResult(_info);
            }

            _info = new ProviderInfo(ProviderKind.OpenVino, $"Intel OpenVINO ({_device})", false,
                $"OpenVINO {_device} not detected (found: {string.Join(", ", devices)})",
                $"No Intel OpenVINO {_device} device was detected on this machine.");
            return Task.FromResult(_info);
        }
        catch (Exception ex)
        {
            _log.LogWarning(ex, "OpenVINO probe failed");
            _info = new ProviderInfo(ProviderKind.OpenVino, $"Intel OpenVINO ({_device})", false, "OpenVINO unavailable", ex.Message);
            return Task.FromResult(_info);
        }
#else
        _info = new ProviderInfo(ProviderKind.OpenVino, $"Intel OpenVINO ({_device})", false,
            "OpenVINO provider not present in this build",
            "This build does not include OpenVINO (build with default DirectMl flavor for Intel OpenVINO GPU support).");
        return Task.FromResult(_info);
#endif
    }

    public Task<IInferenceModel> LoadModelAsync(string modelPath, ModelLoadOptions options, CancellationToken ct = default)
    {
        if (!_initialized || !_info.IsAvailable) throw new ProviderUnavailableException(_info.Error ?? "OpenVINO provider is not initialised.");
        if (!File.Exists(modelPath)) throw new ModelMissingException($"Model file not found: {modelPath}");
        var full = Path.GetFullPath(modelPath);
        if (_models.TryGetValue(full, out var cached)) return Task.FromResult(cached);

#if OPENVINO
        return Task.Run<IInferenceModel>(() =>
        {
            ct.ThrowIfCancellationRequested();
            var sw = Stopwatch.StartNew();
            try
            {
                var core = OVCore.Shared;
                using var model = core.ReadModel(full);

                // Fix dynamic batch axis (e.g. bisenet_resnet_18/34 has ['batch_size', 3, 512, 512]) to static batch=1 for GPU compilation.
                if (model.Inputs.Count == 1)
                {
                    var ps = model.Inputs.Primary.PartialShape;
                    if (ps.IsDynamic && !ps.Rank.IsDynamic && ps.Rank.Min == 4)
                    {
                        var dims = new Dimension[4];
                        bool allFixedAfterBatch = true;
                        dims[0] = new Dimension(1);
                        for (int i = 1; i < 4; i++)
                        {
                            if (ps.Dimensions[i].IsDynamic) { allFixedAfterBatch = false; break; }
                            dims[i] = ps.Dimensions[i];
                        }
                        if (allFixedAfterBatch)
                            model.ReshapePrimaryInput(new PartialShape(dims));
                    }
                }

                var cfg = new Dictionary<string, string>
                {
                    ["PERFORMANCE_HINT"] = "LATENCY",
                    ["INFERENCE_PRECISION_HINT"] = "f16",
                };
                var compiled = core.CompileModel(model, _device, cfg);
                var wrapped = new OpenVinoModel(Path.GetFileNameWithoutExtension(full), compiled);
                if (_models.TryAdd(full, wrapped))
                {
                    _log.LogInformation("Loaded {Model} on OpenVINO {Device} in {Ms} ms", Path.GetFileName(full), _device, sw.ElapsedMilliseconds);
                    return wrapped;
                }
                wrapped.Dispose();
                return _models[full];
            }
            catch (Exception ex) when (ex is not HyperSwapException)
            {
                throw new ProviderUnavailableException($"OpenVINO {_device} failed to compile '{Path.GetFileName(full)}': {ex.Message}", ex);
            }
        }, ct);
#else
        throw new ProviderUnavailableException("OpenVINO provider is not included in this build.");
#endif
    }

    public Task<IReadOnlyList<TensorData>> RunInferenceAsync(IInferenceModel model, IReadOnlyDictionary<string, TensorData> inputs, CancellationToken ct = default)
        => Task.Run(() => { ct.ThrowIfCancellationRequested(); return model.Run(inputs); }, ct);

    public ValueTask DisposeAsync()
    {
        foreach (var m in _models.Values) m.Dispose();
        _models.Clear();
        _initialized = false;
        return ValueTask.CompletedTask;
    }

#if OPENVINO
    private sealed class OpenVinoModel : IInferenceModel
    {
        private readonly CompiledModel _compiled;
        private readonly InferRequest _request;
        private readonly object _gate = new();
        private readonly int _inputCount;
        private readonly int _outputCount;
        private readonly string[] _inputNames;
        private readonly int[][] _outputShapes;
        private bool _disposed;

        public OpenVinoModel(string name, CompiledModel compiled)
        {
            Name = name;
            _compiled = compiled;
            _request = compiled.CreateInferRequest();
            _inputCount = compiled.Inputs.Count;
            _outputCount = compiled.Outputs.Count;

            var ins = new List<TensorMeta>(_inputCount);
            _inputNames = new string[_inputCount];
            for (int i = 0; i < _inputCount; i++)
            {
                var p = compiled.Inputs[i];
                _inputNames[i] = p.Name;
                ins.Add(new TensorMeta(p.Name, p.Shape.Dimensions.Select(d => (int)d).ToArray(), p.ElementType.ToString()));
            }
            Inputs = ins;

            var outs = new List<TensorMeta>(_outputCount);
            _outputShapes = new int[_outputCount][];
            for (int i = 0; i < _outputCount; i++)
            {
                var p = compiled.Outputs[i];
                var shape = p.Shape.Dimensions.Select(d => (int)d).ToArray();
                _outputShapes[i] = shape;
                outs.Add(new TensorMeta(p.Name, shape, p.ElementType.ToString()));
            }
            Outputs = outs;
        }

        public string Name { get; }
        public IReadOnlyList<TensorMeta> Inputs { get; }
        public IReadOnlyList<TensorMeta> Outputs { get; }

        public IReadOnlyList<TensorData> Run(IReadOnlyDictionary<string, TensorData> inputs)
        {
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                for (int i = 0; i < _inputCount; i++)
                {
                    var key = _inputNames[i];
                    if (!inputs.TryGetValue(key, out var td))
                        throw new HyperSwapException($"Missing input tensor '{key}' for OpenVINO model '{Name}'.");
                    var dst = _request.Inputs[i].GetData<float>();
                    td.Data.AsSpan(0, dst.Length).CopyTo(dst);
                }

                _request.Run();

                var results = new List<TensorData>(_outputCount);
                for (int i = 0; i < _outputCount; i++)
                {
                    var src = _request.Outputs[i].GetData<float>();
                    var arr = new float[src.Length];
                    src.CopyTo(arr);
                    results.Add(new TensorData(arr, _outputShapes[i]));
                }
                return results;
            }
        }

        public void Dispose()
        {
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                _request.Dispose();
                _compiled.Dispose();
            }
        }
    }
#endif
}
