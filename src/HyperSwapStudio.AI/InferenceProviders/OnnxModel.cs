using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace HyperSwapStudio.AI.InferenceProviders;

internal sealed class OnnxModel : IInferenceModel
{
    private readonly InferenceSession _session;
    private readonly string[] _outputNames;

    public string Name { get; }
    public IReadOnlyList<TensorMeta> Inputs { get; }
    public IReadOnlyList<TensorMeta> Outputs { get; }

    public OnnxModel(string name, InferenceSession session)
    {
        Name = name;
        _session = session;
        Inputs = session.InputMetadata.Select(kv => new TensorMeta(kv.Key, kv.Value.Dimensions, kv.Value.ElementType.Name)).ToArray();
        Outputs = session.OutputMetadata.Select(kv => new TensorMeta(kv.Key, kv.Value.Dimensions, kv.Value.ElementType.Name)).ToArray();
        _outputNames = Outputs.Select(o => o.Name).ToArray();
    }

    public IReadOnlyList<TensorData> Run(IReadOnlyDictionary<string, TensorData> inputs)
    {
        var values = new List<NamedOnnxValue>(inputs.Count);
        foreach (var meta in Inputs)
        {
            if (!inputs.TryGetValue(meta.Name, out var t))
                throw new ModelIncompatibleException($"Model '{Name}' requires input '{meta.Name}', which was not supplied.");
            // Wraps the caller's array without copying.
            values.Add(NamedOnnxValue.CreateFromTensor(meta.Name, new DenseTensor<float>(new Memory<float>(t.Data), t.Shape)));
        }
        using var results = _session.Run(values, _outputNames);
        var list = new List<TensorData>(results.Count);
        foreach (var r in results)
        {
            var tensor = r.AsTensor<float>();
            list.Add(new TensorData(tensor.ToArray(), tensor.Dimensions.ToArray()));
        }
        return list;
    }

    public void Dispose() => _session.Dispose();
}
