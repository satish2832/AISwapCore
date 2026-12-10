using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.Core.Interfaces;

public interface IInferenceModel : IDisposable
{
    string Name { get; }
    IReadOnlyList<TensorMeta> Inputs { get; }
    IReadOnlyList<TensorMeta> Outputs { get; }
    /// <summary>Synchronous run; the model must be used by one thread at a time per call but sessions are thread-safe.</summary>
    IReadOnlyList<TensorData> Run(IReadOnlyDictionary<string, TensorData> inputs);
}

public interface IInferenceProvider : IAsyncDisposable
{
    ProviderKind Kind { get; }
    Task<ProviderInfo> InitializeAsync(CancellationToken ct = default);
    Task<IInferenceModel> LoadModelAsync(string modelPath, ModelLoadOptions options, CancellationToken ct = default);
    Task<IReadOnlyList<TensorData>> RunInferenceAsync(IInferenceModel model, IReadOnlyDictionary<string, TensorData> inputs, CancellationToken ct = default);
    ProviderInfo GetProviderInfo();
    bool IsAvailable();
}

public sealed record ProviderSelection(IInferenceProvider? Provider, ProviderInfo Info, bool FellBack, string? Message, bool NeedsUserDecision = false);

public interface IInferenceProviderFactory
{
    /// <summary>Probes providers, validates them against the real model and picks one according to the mode.</summary>
    Task<ProviderSelection> SelectAsync(InferenceMode mode, string validationModelPath, bool allowCpuFallback, CancellationToken ct = default);
    Task<IReadOnlyList<ProviderInfo>> ProbeAllAsync(string? validationModelPath, CancellationToken ct = default);
}

public interface IModelManager
{
    string ModelDirectory { get; }
    string PathOf(string modelName);
    IReadOnlyList<ModelFileStatus> Validate(string swapModelName, bool verifyHashes);
    void EnsureReady(string swapModelName);
}

public interface IFaceDetector
{
    IReadOnlyList<DetectedFace> Detect(Mat bgrFrame, float minScore);
}

public interface IFaceEmbedder
{
    /// <summary>L2-normalised 512-d identity embedding of an aligned face.</summary>
    float[] Embed(Mat bgrFrame, System.Numerics.Vector2[] landmarks5);
}

public interface IFaceSwapEngine : IAsyncDisposable
{
    /// <summary>Identifier of the active swap model (e.g. hyperswap_1c_256 or alphaface_256).</summary>
    string ModelName { get; }
    Task InitializeAsync(IInferenceProvider provider, EngineConfig config, CancellationToken ct = default);
    Task LoadSourceFaceAsync(Mat sourceImage, CancellationToken ct = default);
    /// <summary>Identity from several photos of the same person: each photo is embedded and the L2-normalised embeddings are averaged. Photos without a detectable face are skipped (at least one is required).</summary>
    Task<int> LoadSourceFacesAsync(IReadOnlyList<Mat> sourceImages, CancellationToken ct = default);
    /// <summary>Full synchronous path: detect, align, infer, blend. Returns a new frame; the input is not modified.</summary>
    Task<VideoFrame> ProcessFrameAsync(VideoFrame frame, CancellationToken ct = default);
    /// <summary>Model-independent swap entry point returning the swapped frame, inference timing and active model name.</summary>
    Task<FaceSwapResult> SwapAsync(FaceSwapRequest request, CancellationToken ct = default);
    /// <summary>Stage 1: detect (when skipped, landmarks are advanced with optical flow) and track faces, filtered by the selection mode.</summary>
    IReadOnlyList<TrackedFace> DetectFaces(Mat frame, bool runDetector);
    /// <summary>True when the tracker lost a face or has none, so the caller should run the detector on the next frame regardless of its interval.</summary>
    bool NeedsDetection { get; }
    /// <summary>Stage 2: align and run the active swap model for one face.</summary>
    SwappedCrop SwapFace(Mat frame, TrackedFace face);
    /// <summary>Stage 3: blend a swapped crop into the frame in place, using the face's current alignment.</summary>
    void Composite(Mat frame, SwappedCrop crop, TrackedFace face);
    /// <summary>Smooth mode only: blends the live mouth region of <paramref name="original"/> over <paramref name="composite"/> (and erases the stale swapped mouth) so speech follows the speaker between swaps.</summary>
    void ApplyLiveMouth(Mat composite, Mat original, SwappedCrop crop, TrackedFace face);
    /// <summary>True when the optional landmark model is loaded so expression/mouth tracking is available.</summary>
    bool ExpressionAvailable { get; }
    void UpdateOptions(EngineOptions options);
    Task ReleaseAsync();
    EngineStatus GetEngineStatus();
}

public interface IFaceSwapEngineFactory
{
    IFaceSwapEngine Create(string modelVersion);
}

public interface ICameraService : IAsyncDisposable
{
    CameraState State { get; }
    string? LastError { get; }
    event Action<CameraState, string?>? StateChanged;
    /// <summary>Raised on the capture thread for each frame. Handlers must Retain() the frame to keep it past the callback.</summary>
    event Action<VideoFrame>? FrameCaptured;
    Task<IReadOnlyList<CameraInfo>> EnumerateAsync(int maxIndex, CancellationToken ct = default);
    Task StartAsync(CameraSettings settings, CancellationToken ct = default);
    Task StopAsync();
    double CaptureFps { get; }
}

public interface ISettingsService
{
    AppSettings Current { get; }
    string SettingsPath { get; }
    event Action<AppSettings>? Changed;
    Task LoadAsync(CancellationToken ct = default);
    Task SaveAsync(CancellationToken ct = default);
    void Update(Action<AppSettings> mutate);
}

public interface ISecretProtector
{
    string Protect(string plainText);
    string? Unprotect(string? protectedText);
}

public interface IFaceProfileStore
{
    string RootDirectory { get; }
    IReadOnlyList<FaceProfile> List();
    /// <summary>Validates, re-encodes (strips metadata) and saves a profile. Throws ProfileValidationException.</summary>
    Task<FaceProfile> ImportAsync(string name, string imagePath, CancellationToken ct = default);
    FaceProfile Rename(string oldName, string newName);
    void Delete(string name);
    Mat LoadImage(string name);
    /// <summary>All photos of a profile (main photo first).</summary>
    IReadOnlyList<Mat> LoadImages(string name);
    int PhotoCount(string name);
    /// <summary>Adds another photo (validated, metadata stripped) to an existing profile. Maximum 8 photos.</summary>
    Task AddPhotoAsync(string name, string imagePath, CancellationToken ct = default);
}

public interface IObsClient : IAsyncDisposable
{
    ObsConnectionState State { get; }
    string? LastError { get; }
    event Action<ObsConnectionState>? StateChanged;
    Task ConnectAsync(string host, int port, string? password, CancellationToken ct = default);
    Task DisconnectAsync();
    Task<IReadOnlyList<string>> GetScenesAsync(CancellationToken ct = default);
    Task<string> GetCurrentSceneAsync(CancellationToken ct = default);
    Task SetCurrentSceneAsync(string scene, CancellationToken ct = default);
    Task StartStreamingAsync(CancellationToken ct = default);
    Task StopStreamingAsync(CancellationToken ct = default);
    Task<bool> GetStreamingActiveAsync(CancellationToken ct = default);
}

public interface IPerformanceMonitor : IDisposable
{
    PerformanceSnapshot Snapshot();
    void RecordCapture();
    void RecordOutput(long captureTimestamp);
    void RecordInference(double ms);
    void RecordDropped(int count = 1);
    void SetModelInitMs(double ms);
    /// <summary>Age of the swapped crop that was composited into a published frame (how stale the swapped expression is).</summary>
    void RecordSwapAge(double ms);
    void RecordMouthOpen(float open);
    /// <summary>Wall time the fast loop spent on one frame (detect/track, landmarks, composite, publish).</summary>
    void RecordFrameProcessing(double ms);
    void Reset();
}

public interface IVideoPipeline : IAsyncDisposable
{
    PipelineState State { get; }
    string? LastError { get; }
    /// <summary>When false the pipeline only previews the camera (no AI). Set before StartAsync.</summary>
    bool EnableProcessing { get; set; }
    event Action<PipelineState, string?>? StateChanged;
    /// <summary>Raw camera frame for the preview (already retained for the handler; it must Dispose it).</summary>
    event Action<VideoFrame>? RawFrameReady;
    /// <summary>Processed frame (retained for the handler; it must Dispose it).</summary>
    event Action<VideoFrame>? ProcessedFrameReady;
    Task StartAsync(CancellationToken ct = default);
    Task StopAsync();
}


public sealed class FaceValidationResult : IDisposable
{
    public int FaceCount { get; init; }
    public float Score { get; init; }
    public FaceBox? Box { get; init; }
    /// <summary>256x256 aligned crop (as the swap model will see it) for preview; null if no face.</summary>
    public Mat? AlignedPreview { get; init; }
    public string? Warning { get; init; }
    public void Dispose() => AlignedPreview?.Dispose();
}

public interface IFaceImageValidator
{
    Task<FaceValidationResult> ValidateAsync(Mat bgrImage, CancellationToken ct = default);
}






