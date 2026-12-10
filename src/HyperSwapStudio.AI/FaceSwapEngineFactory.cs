using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using OpenCvSharp;

namespace HyperSwapStudio.AI;

/// <summary>Creates the appropriate independent face-swap engine for the selected model version.</summary>
public sealed class FaceSwapEngineFactory : IFaceSwapEngineFactory
{
    private readonly ILoggerFactory? _loggerFactory;
    private readonly Func<string?, IModelManager>? _managerFactory;

    public FaceSwapEngineFactory(ILoggerFactory? loggerFactory = null, Func<string?, IModelManager>? managerFactory = null)
    {
        _loggerFactory = loggerFactory;
        _managerFactory = managerFactory;
    }

    public IFaceSwapEngine Create(string modelVersion) =>
        ModelManager.IsAlphaFace(modelVersion)
            ? new AlphaFaceEngine(_managerFactory, _loggerFactory?.CreateLogger<AlphaFaceEngine>())
            : new HyperSwapEngine(_managerFactory, _loggerFactory?.CreateLogger<HyperSwapEngine>());
}

/// <summary>
/// Transparently switches between HyperSwapEngine and AlphaFaceEngine on InitializeAsync without touching
/// VideoPipeline, camera capture, or OBS integration.
/// </summary>
public sealed class SwitchableFaceSwapEngine : IFaceSwapEngine
{
    private readonly IFaceSwapEngineFactory _factory;
    private IFaceSwapEngine _current;

    public SwitchableFaceSwapEngine(IFaceSwapEngineFactory factory)
    {
        _factory = factory;
        _current = factory.Create("hyperswap_1a_256");
    }

    public string ModelName => _current.ModelName;
    public bool NeedsDetection => _current.NeedsDetection;
    public bool ExpressionAvailable => _current.ExpressionAvailable;

    public async Task InitializeAsync(IInferenceProvider provider, EngineConfig config, CancellationToken ct = default)
    {
        bool wantAlpha = ModelManager.IsAlphaFace(config.SwapModelName);
        bool haveAlpha = _current is AlphaFaceEngine;
        if (wantAlpha != haveAlpha)
        {
            await _current.DisposeAsync().ConfigureAwait(false);
            _current = _factory.Create(config.SwapModelName);
        }
        await _current.InitializeAsync(provider, config, ct).ConfigureAwait(false);
    }

    public Task LoadSourceFaceAsync(Mat sourceImage, CancellationToken ct = default) => _current.LoadSourceFaceAsync(sourceImage, ct);
    public Task<int> LoadSourceFacesAsync(IReadOnlyList<Mat> sourceImages, CancellationToken ct = default) => _current.LoadSourceFacesAsync(sourceImages, ct);
    public Task<VideoFrame> ProcessFrameAsync(VideoFrame frame, CancellationToken ct = default) => _current.ProcessFrameAsync(frame, ct);
    public Task<FaceSwapResult> SwapAsync(FaceSwapRequest request, CancellationToken ct = default) => _current.SwapAsync(request, ct);
    public IReadOnlyList<TrackedFace> DetectFaces(Mat frame, bool runDetector) => _current.DetectFaces(frame, runDetector);
    public SwappedCrop SwapFace(Mat frame, TrackedFace face) => _current.SwapFace(frame, face);
    public void Composite(Mat frame, SwappedCrop crop, TrackedFace face) => _current.Composite(frame, crop, face);
    public void ApplyLiveMouth(Mat composite, Mat original, SwappedCrop crop, TrackedFace face) => _current.ApplyLiveMouth(composite, original, crop, face);
    public void UpdateOptions(EngineOptions options) => _current.UpdateOptions(options);
    public Task ReleaseAsync() => _current.ReleaseAsync();
    public EngineStatus GetEngineStatus() => _current.GetEngineStatus();
    public ValueTask DisposeAsync() => _current.DisposeAsync();
}
