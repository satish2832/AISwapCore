using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>Detects and aligns the face in a candidate source image. Uses its own small CPU detector, independent of the swap engine's state.</summary>
public sealed class FaceImageValidator : IFaceImageValidator, IAsyncDisposable
{
    private readonly Func<IModelManager> _models;
    private readonly ILogger _log;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private CpuInferenceProvider? _provider;
    private ScrfdFaceDetector? _detector;
    private string? _loadedFrom;

    public FaceImageValidator(Func<IModelManager> models, ILogger<FaceImageValidator>? logger = null)
    { _models = models; _log = (ILogger?)logger ?? NullLogger.Instance; }

    public async Task<FaceValidationResult> ValidateAsync(Mat bgrImage, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            var path = _models().PathOf(ModelManager.DetectorModel);
            if (_detector is null || _loadedFrom != path)
            {
                if (_provider is not null) await _provider.DisposeAsync();
                _provider = new CpuInferenceProvider(_log);
                await _provider.InitializeAsync(ct);
                var model = await _provider.LoadModelAsync(path, new ModelLoadOptions(4), ct);
                _detector = new ScrfdFaceDetector(model, 640);
                _loadedFrom = path;
            }
            return await Task.Run(() =>
            {
                var faces = _detector.Detect(bgrImage, 0.5f);
                if (faces.Count == 0) return new FaceValidationResult { FaceCount = 0, Warning = "No face was detected in this image." };
                var best = faces.OrderByDescending(f => f.Box.Area).First();
                string? warn = faces.Count > 1 ? $"{faces.Count} faces found; the largest one will be used." : null;
                if (Math.Min(best.Box.Width, best.Box.Height) < 96) warn = (warn is null ? "" : warn + " ") + "The face is small; a larger, sharper photo gives better results.";
                var affine = FaceAligner.EstimateAffine(best.Landmarks5, FaceAligner.Arcface128, 256);
                return new FaceValidationResult { FaceCount = faces.Count, Score = best.Score, Box = best.Box, AlignedPreview = FaceAligner.WarpCrop(bgrImage, affine, 256), Warning = warn };
            }, ct).ConfigureAwait(false);
        }
        finally { _gate.Release(); }
    }

    public async ValueTask DisposeAsync() { if (_provider is not null) await _provider.DisposeAsync(); }
}
