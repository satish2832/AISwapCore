using System.Diagnostics;
using System.Numerics;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using OpenCvSharp;

namespace HyperSwapStudio.AI;

/// <summary>
/// Shared face-swap pipeline base: SCRFD detection -> tracking + optical flow -> 68-pt expression tracking ->
/// alignment -> model-specific preprocessing / inference / postprocessing -> quality masks -> paste-back.
/// Concrete engines (HyperSwapEngine, AlphaFaceEngine) stay independent and only override model-specific hooks.
/// </summary>
public abstract class FaceSwapEngineBase : IFaceSwapEngine
{
    protected const int CropSize = 256;
    private readonly Func<string?, IModelManager> _managerFactory;
    private IModelManager _models = null!;
    protected readonly ILogger Log;
    private readonly object _trackGate = new();
    private readonly object _swapGate = new();   // serialises inference + its shared input buffer
    private readonly object _maskGate = new();   // separate on purpose: Composite must never wait for a running inference
    private readonly FaceTracker _tracker = new() { MatchIou = 0.2f, GraceMissed = 2 };

    private EngineConfig _config = null!;
    private IInferenceProvider? _provider;
    private CpuInferenceProvider? _auxCpuProvider;
    private IInferenceModel? _swapModel;
    private ScrfdFaceDetector? _detector;
    private IInferenceModel? _detectorModel;
    private ArcFaceEmbedder? _embedder;
    private float[]? _sourceUnitEmb;             // raw L2-normalised ArcFace identity embedding of the source profile
    private TensorData? _sourceTensor;           // model-ready source tensor (after TransformSourceEmbedding)
    private TensorData? _balancedSourceTensor;
    private TensorData? _targetTensor;
    private readonly Dictionary<int, (float[] Emb, int Uses)> _targetEmbCache = new();
    private readonly Dictionary<(int Size, int BlurMilli), Mat> _boxMasks = new();
    private int _lockedTrack = -1;
    private FaceLandmarker68? _landmarker;
    private FaceOccluder? _occluder;
    private FaceEnhancer? _enhancer;
    private readonly LandmarkSmoother _smoother = new();
    private readonly Dictionary<int, Vector2[]> _lmLast = new();
    private Mat? _lmPrevGray;
    private long _lmFrame;
    private readonly long _clock0 = Stopwatch.GetTimestamp();
    private Mat? _prevGray;
    private volatile bool _needsDetection = true;
    private EngineStatus _status = new(EngineState.NotInitialized, "Not initialised", false, null, 0);

    protected FaceSwapEngineBase(Func<string?, IModelManager>? managerFactory = null, ILogger? logger = null)
    {
        _managerFactory = managerFactory ?? (dir => new ModelManager(dir));
        Log = logger ?? NullLogger.Instance;
    }

    public string ModelName => _config?.SwapModelName ?? DefaultModelName;
    protected abstract string DefaultModelName { get; }
    protected abstract Vector2[] AlignmentTemplate { get; }
    protected abstract void ValidateSwapModel(IInferenceModel model);
    protected abstract void PreprocessTargetCrop(Mat cropBgr8, float[] targetBuffer);
    protected abstract void PostprocessOutputCrop(float[] outputBuffer, Mat resultBgr32);
    protected virtual Task OnAfterModelsLoadedAsync(IModelManager models, CancellationToken ct) => Task.CompletedTask;
    protected virtual float[] TransformSourceEmbedding(float[] unitEmbedding) => unitEmbedding;
    protected virtual void OnReleased() { }

    public EngineStatus GetEngineStatus() => _status;

    public async Task InitializeAsync(IInferenceProvider provider, EngineConfig config, CancellationToken ct = default)
    {
        _config = config;
        _models = _managerFactory(config.ModelDirectory);
        _status = new(EngineState.Initializing, $"Loading {config.SwapModelName}…", false, provider.GetProviderInfo().DisplayName, 0);
        var sw = Stopwatch.StartNew();
        try
        {
            _models.EnsureReady(_config.SwapModelName);
            _provider = provider;
            bool cpu = provider.Kind == ProviderKind.Cpu;
            bool splitAux = provider.Kind is ProviderKind.DirectMl or ProviderKind.OpenVino;
            // On DirectML / OpenVINO, the swap model owns the GPU while dynamic-shape / lightweight aux models run on the idle CPU.
            IInferenceProvider auxProvider = provider;
            if (splitAux)
            {
                _auxCpuProvider = new CpuInferenceProvider(Log);
                await _auxCpuProvider.InitializeAsync(ct);
                auxProvider = _auxCpuProvider;
            }
            bool auxCpu = auxProvider.Kind == ProviderKind.Cpu;
            var swapOpts = new ModelLoadOptions(cpu ? _config.SwapThreads : 0, true, cpu ? CoreClass.Performance : CoreClass.Any);
            var auxOpts = new ModelLoadOptions(auxCpu ? _config.AuxThreads : 0, true, cpu ? CoreClass.Efficiency : CoreClass.Any);

            _swapModel = await provider.LoadModelAsync(_models.PathOf(_config.SwapModelName), swapOpts, ct);
            ValidateSwapModel(_swapModel);
            _detectorModel = await auxProvider.LoadModelAsync(_models.PathOf(ModelManager.DetectorModel), auxOpts, ct);
            var embModel = await auxProvider.LoadModelAsync(_models.PathOf(ModelManager.EmbeddingModel), auxOpts, ct);

            await OnAfterModelsLoadedAsync(_models, ct).ConfigureAwait(false);

            var lmPath = _models.PathOf(ModelManager.LandmarkModel);
            if (File.Exists(lmPath))
            {
                try { var lmOpts = new ModelLoadOptions(auxCpu ? Math.Min(2, _config.AuxThreads) : 0, true, cpu ? CoreClass.Efficiency : CoreClass.Any); _landmarker = new FaceLandmarker68(await auxProvider.LoadModelAsync(lmPath, lmOpts, ct)); }
                catch (Exception ex) when (ex is HyperSwapException) { _landmarker = null; Log.LogWarning(ex, "Landmark model could not be loaded; mouth tracking disabled"); }
            }
            else Log.LogWarning("Optional model {Model}.onnx not found in {Dir}: mouth/expression tracking is disabled (see MODEL_SETUP.md)", ModelManager.LandmarkModel, _models.ModelDirectory);
            var occPath = _models.PathOf(ModelManager.OccluderModel);
            if (File.Exists(occPath))
            {
                try { _occluder = new FaceOccluder(await auxProvider.LoadModelAsync(occPath, new ModelLoadOptions(auxCpu ? 2 : 0, true, cpu ? CoreClass.Efficiency : CoreClass.Any), ct)); }
                catch (Exception ex) when (ex is HyperSwapException) { _occluder = null; Log.LogWarning(ex, "Occlusion model could not be loaded; occlusion masking disabled"); }
            }
            else Log.LogWarning("Optional model {Model}.onnx not found: hands/glasses in front of the face will be swapped over (see MODEL_SETUP.md)", ModelManager.OccluderModel);

            var enhName = _config.EnhancerModelName;
            if (!string.IsNullOrWhiteSpace(enhName))
            {
                var enhPath = _models.PathOf(enhName);
                if (File.Exists(enhPath))
                {
                    try
                    {
                        var enhModel = await provider.LoadModelAsync(enhPath, swapOpts, ct);
                        _enhancer = new FaceEnhancer(enhModel);
                        Log.LogInformation("Face enhancer {Model} ({Size}x{Size}) loaded on {Provider}", enhName, _enhancer.Size, _enhancer.Size, provider.GetProviderInfo().DisplayName);
                    }
                    catch (Exception ex) when (ex is HyperSwapException)
                    {
                        _enhancer = null;
                        Log.LogWarning(ex, "Face enhancer {Model} could not be loaded; continuing without enhancement", enhName);
                    }
                }
                else Log.LogWarning("Face enhancer {Model}.onnx not found in {Dir}; continuing without enhancement", enhName, _models.ModelDirectory);
            }

            _detector = new ScrfdFaceDetector(_detectorModel, _config.Options.DetectorSize);
            _embedder = new ArcFaceEmbedder(embModel);
            _targetTensor = TensorData.Create(1, 3, CropSize, CropSize);
            ApplyTrackerOptions();
            sw.Stop();
            _status = new(EngineState.Ready, $"Loaded {ModelName}", _sourceTensor is not null, provider.GetProviderInfo().DisplayName, sw.Elapsed.TotalMilliseconds);
            Log.LogInformation("{Engine} ({Model}) ready on {Provider} in {Ms:F0} ms", GetType().Name, ModelName, provider.GetProviderInfo().DisplayName, sw.Elapsed.TotalMilliseconds);
        }
        catch (Exception ex)
        {
            _status = new(EngineState.Faulted, ex.Message, false, provider.GetProviderInfo().DisplayName, 0);
            throw;
        }
    }

    public void UpdateOptions(EngineOptions options)
    {
        lock (_trackGate)
        {
            bool sizeChanged = options.DetectorSize != _config.Options.DetectorSize;
            _config = _config with { Options = options };
            ApplyTrackerOptions();
            if (sizeChanged && _detectorModel is not null) _detector = new ScrfdFaceDetector(_detectorModel, options.DetectorSize);
        }
    }

    private void ApplyTrackerOptions() => _tracker.SmoothingAlpha = _config.Options.UseSmoothedLandmarks ? 0.65f : 1f;

    public async Task LoadSourceFaceAsync(Mat sourceImage, CancellationToken ct = default)
    {
        if (await LoadSourceFacesAsync(new[] { sourceImage }, ct).ConfigureAwait(false) == 0)
            throw new FaceNotFoundException("No face was detected in the source image.");
    }

    public Task<int> LoadSourceFacesAsync(IReadOnlyList<Mat> sourceImages, CancellationToken ct = default)
    {
        if (_detector is null || _embedder is null) throw new InvalidOperationException("Engine is not initialised.");
        return Task.Run(() =>
        {
            var embeddings = new List<float[]>();
            foreach (var img in sourceImages)
            {
                ct.ThrowIfCancellationRequested();
                var faces = _detector.Detect(img, Math.Min(_config.Options.DetectionConfidence, 0.5f));
                if (faces.Count == 0) continue;
                embeddings.Add(_embedder.Embed(img, faces.OrderByDescending(f => f.Box.Area).First().Landmarks5));
            }
            if (embeddings.Count == 0) throw new FaceNotFoundException(sourceImages.Count == 1 ? "No face was detected in the source image." : "No face was detected in any of the source photos.");
            var avg = AverageEmbedding(embeddings);
            var modelEmb = TransformSourceEmbedding(avg);
            var t = TensorData.Create(1, 512); Array.Copy(modelEmb, t.Data, 512);
            _sourceUnitEmb = avg;
            _sourceTensor = t;
            _status = _status with { SourceLoaded = true };
            Log.LogInformation("Source identity loaded for {Model} from {Used} of {Total} photo(s)", ModelName, embeddings.Count, sourceImages.Count);
            return embeddings.Count;
        }, ct);
    }

    /// <summary>Mean of unit embeddings, re-normalised (what FaceFusion's get_average_face does for the identity).</summary>
    public static float[] AverageEmbedding(IReadOnlyList<float[]> unitEmbeddings)
    {
        var sum = new double[unitEmbeddings[0].Length];
        foreach (var e in unitEmbeddings) for (int i = 0; i < sum.Length; i++) sum[i] += e[i];
        double n = Math.Sqrt(sum.Sum(v => v * v)); if (n < 1e-9) throw new InvalidOperationException("Embeddings cancel out; the photos do not show the same person.");
        return sum.Select(v => (float)(v / n)).ToArray();
    }

    /// <summary>
    /// FaceFusion 3.5.0 balance_source_embedding: maps swapWeight in [0..1] to w in [+0.35..-0.35] and computes
    /// source * (1 - w) + target * w. At 0.5 this is the unmodified source embedding; toward 1.0 it pushes identity
    /// away from the target face for stronger source likeness.
    /// </summary>
    public static float[] BalanceSourceEmbedding(float[] sourceUnit, float[] targetUnit, float swapWeight)
    {
        float w = 0.35f - 0.70f * Math.Clamp(swapWeight, 0f, 1f);
        float s = 1f - w;
        var o = new float[sourceUnit.Length];
        for (int i = 0; i < o.Length; i++) o[i] = sourceUnit[i] * s + targetUnit[i] * w;
        return o;
    }

    public bool NeedsDetection => _needsDetection;
    public bool ExpressionAvailable => _landmarker is not null && _config?.Options.ExpressionTracking == true;

    public IReadOnlyList<TrackedFace> DetectFaces(Mat frame, bool runDetector)
    {
        if (_detector is null) throw new InvalidOperationException("Engine is not initialised.");
        lock (_trackGate)
        {
            var o = _config.Options;
            var gray = new Mat();
            Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);
            bool sameSize = _prevGray is not null && _prevGray.Size() == gray.Size();
            bool shouldDetect = runDetector || !sameSize || !o.Tracking;
            if (!shouldDetect && !AdvanceWithOpticalFlow(gray)) shouldDetect = true;
            if (shouldDetect)
            {
                var det = _detector.Detect(frame, o.DetectionConfidence);
                if (!o.Tracking || !sameSize) _tracker.Reset();
                _tracker.Update(det);
                _needsDetection = false;
            }
            _prevGray?.Dispose(); _prevGray = gray;
            var template = AlignmentTemplate;
            var faces = _tracker.Current
                .Select(t => new TrackedFace(t.Id, t.Box, t.Score, t.Landmarks, FaceAligner.EstimateAffine(t.Landmarks, template, CropSize)))
                .ToList();
            var selected = Select(faces, frame.Width, frame.Height, o);
            return ExpressionAvailable ? AttachExpression(frame, selected) : selected;
        }
    }

    private IReadOnlyList<TrackedFace> AttachExpression(Mat frame, IReadOnlyList<TrackedFace> faces)
    {
        double now = (Stopwatch.GetTimestamp() - _clock0) / (double)Stopwatch.Frequency;
        int every = Math.Max(1, _config.Options.ExpressionInterval);
        bool modelFrame = _lmFrame++ % every == 0;
        var gray = new Mat(); Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);
        bool canFlow = _lmPrevGray is not null && _lmPrevGray.Size() == gray.Size();
        var result = new List<TrackedFace>(faces.Count);
        foreach (var f in faces)
        {
            Vector2[]? raw = null;
            bool haveLast = _lmLast.TryGetValue(f.TrackId, out var last);
            if (modelFrame || !haveLast || !canFlow)
            {
                try { raw = _landmarker!.Detect(frame, f.Box, out var score); if (score < 0.5f) raw = null; }
                catch (Exception ex) { Log.LogDebug(ex, "Landmark detection failed for one frame"); }
            }
            else raw = FlowPoints(_lmPrevGray!, gray, last!);
            var sm = _smoother.Update(f.TrackId, raw, f.Box.Width, now);
            if (sm is not null) _lmLast[f.TrackId] = sm; else _lmLast.Remove(f.TrackId);
            result.Add(sm is null ? f : f with { Landmarks68 = sm, Mouth = MouthState.From(sm) });
        }
        var live = result.Select(r => r.TrackId).ToHashSet();
        _smoother.KeepOnly(live);
        foreach (var k in _lmLast.Keys.Where(k => !live.Contains(k)).ToList()) _lmLast.Remove(k);
        _lmPrevGray?.Dispose(); _lmPrevGray = gray;
        return result;
    }

    private static Vector2[]? FlowPoints(Mat prev, Mat next, Vector2[] pts)
    {
        var p0 = pts.Select(p => new Point2f(p.X, p.Y)).ToArray(); var p1 = new Point2f[p0.Length];
        Cv2.CalcOpticalFlowPyrLK(prev, next, p0, ref p1, out var status, out var err, new Size(15, 15), 2);
        if (status.Any(s => s != 1) || err.Any(e => e > 40)) return null;
        return p1.Select(p => new Vector2(p.X, p.Y)).ToArray();
    }

    private bool AdvanceWithOpticalFlow(Mat gray)
    {
        var active = _tracker.Active();
        if (active.Count == 0) { _needsDetection = true; return false; }
        bool allOk = true;
        foreach (var (id, lm) in active)
        {
            var prev = lm.Select(p => new Point2f(p.X, p.Y)).ToArray();
            var next = new Point2f[prev.Length];
            Cv2.CalcOpticalFlowPyrLK(_prevGray!, gray, prev, ref next, out var status, out var err, new Size(21, 21), 3);
            double scale = Math.Max(1, Math.Abs(lm[1].X - lm[0].X));
            bool ok = status.All(s => s == 1) && err.All(e => e < 45);
            if (ok)
            {
                var d = new Vector2(
                    (next[0].X + next[1].X + next[2].X - prev[0].X - prev[1].X - prev[2].X) / 3f,
                    (next[0].Y + next[1].Y + next[2].Y - prev[0].Y - prev[1].Y - prev[2].Y) / 3f);
                for (int i = 0; i < 5 && ok; i++)
                {
                    if (Vector2.Distance(new Vector2(next[i].X - prev[i].X, next[i].Y - prev[i].Y), d) > 0.35 * scale) ok = false;
                }
            }
            if (ok) _tracker.Move(id, next.Select(p => new Vector2(p.X, p.Y)).ToArray());
            else { allOk = false; _needsDetection = true; }
        }
        return allOk;
    }

    private IReadOnlyList<TrackedFace> Select(List<TrackedFace> faces, int w, int h, EngineOptions o)
    {
        if (faces.Count == 0) { _lockedTrack = -1; return faces; }
        if (o.Selection == FaceSelectionMode.All) return faces;
        TrackedFace? pick = o.Tracking && _lockedTrack >= 0 ? faces.FirstOrDefault(f => f.TrackId == _lockedTrack) : null;
        pick ??= o.Selection == FaceSelectionMode.CenterMost
            ? faces.OrderBy(f => Vector2.DistanceSquared(f.Box.Center, new Vector2(w / 2f, h / 2f))).First()
            : faces.OrderByDescending(f => f.Box.Area).First();
        _lockedTrack = pick.TrackId;
        return new[] { pick };
    }

    public unsafe SwappedCrop SwapFace(Mat frame, TrackedFace face)
    {
        if (_swapModel is null || _targetTensor is null) throw new InvalidOperationException("Engine is not initialised.");
        if (_sourceTensor is null || _sourceUnitEmb is null) throw new HyperSwapException("No source face is loaded. Select a face profile first.");

        using var crop = FaceAligner.WarpCrop(frame, face.Affine, CropSize);
        var opts = _config.Options;
        var occTask = _occluder is not null && opts.Occlusion ? Task.Run(() => _occluder.Create(crop)) : null;

        bool useWeight = Math.Abs(opts.SwapWeight - 0.5f) > 0.005f && _embedder is not null;
        float[]? targetEmb = null;
        if (useWeight)
        {
            bool needEmbed;
            lock (_targetEmbCache)
            {
                if (opts.Tracking && _targetEmbCache.TryGetValue(face.TrackId, out var cached) && cached.Uses < 15)
                {
                    targetEmb = cached.Emb;
                    _targetEmbCache[face.TrackId] = (cached.Emb, cached.Uses + 1);
                    needEmbed = false;
                }
                else needEmbed = true;
            }
            if (needEmbed)
            {
                try
                {
                    targetEmb = _embedder!.Embed(frame, face.Landmarks5);
                    if (opts.Tracking)
                        lock (_targetEmbCache)
                        {
                            if (_targetEmbCache.Count > 16) _targetEmbCache.Clear();
                            _targetEmbCache[face.TrackId] = (targetEmb, 1);
                        }
                }
                catch (Exception ex) { Log.LogDebug(ex, "Target embedding failed; falling back to neutral swap weight"); }
            }
        }

        lock (_swapGate)
        {
            PreprocessTargetCrop(crop, _targetTensor.Data);
            var srcInput = _sourceTensor;
            if (targetEmb is not null)
            {
                _balancedSourceTensor ??= TensorData.Create(1, 512);
                var balancedUnit = BalanceSourceEmbedding(_sourceUnitEmb, targetEmb, opts.SwapWeight);
                var modelEmb = TransformSourceEmbedding(balancedUnit);
                Array.Copy(modelEmb, _balancedSourceTensor.Data, 512);
                srcInput = _balancedSourceTensor;
            }
            var sw = Stopwatch.StartNew();
            var outputs = _swapModel.Run(new Dictionary<string, TensorData> { ["source"] = srcInput, ["target"] = _targetTensor });
            double ms = sw.Elapsed.TotalMilliseconds;

            var result = new Mat(CropSize, CropSize, MatType.CV_32FC3);
            PostprocessOutputCrop(outputs[0].Data, result);

            int plane = CropSize * CropSize;
            Mat? modelMask = null;
            if (outputs.Count > 1 && outputs[1].Data.Length >= plane)
            {
                modelMask = new Mat(CropSize, CropSize, MatType.CV_32FC1);
                float* mm = (float*)modelMask.Data.ToPointer(); var md = outputs[1].Data;
                for (int i = 0; i < plane; i++) mm[i] = Math.Clamp(md[i], 0f, 1f);
            }
            Mat? finalMask = null;
            Mat? occMask = null;
            try
            {
                bool runEnhancer = _enhancer is not null && opts.EnhancerBlend > 0.005f;
                finalMask = BuildMask(crop, result, face, opts, occTask, keepOcc: runEnhancer, out occMask);
                if (!runEnhancer)
                    return new SwappedCrop(result, face.TrackId, Stopwatch.GetTimestamp(), ms, MouthToCrop(face, face.Affine), finalMask) { ModelMask = modelMask };

                var enh = _enhancer!;
                using var swappedFrame = frame.Clone();
                FaceBlender.PasteBack(swappedFrame, result, finalMask ?? GetBoxMask(CropSize, opts.MaskBlur), face.Affine);

                var ffhqAffine = FaceAligner.EstimateAffine(face.Landmarks5, FaceAligner.Ffhq512, enh.Size);
                using var enhInput8 = FaceAligner.WarpCrop(swappedFrame, ffhqAffine, enh.Size);
                var swEnh = Stopwatch.StartNew();
                using var enhOut32 = enh.Enhance(enhInput8);
                ms += swEnh.Elapsed.TotalMilliseconds;

                float blend = Math.Clamp(opts.EnhancerBlend, 0f, 1f);
                var blended32 = new Mat();
                Mat? enhMask = null;
                try
                {
                    using (var enhInput32 = new Mat())
                    {
                        enhInput8.ConvertTo(enhInput32, MatType.CV_32FC3);
                        Cv2.AddWeighted(enhInput32, 1.0 - blend, enhOut32, blend, 0.0, blended32);
                    }
                    enhMask = BuildEnhancedMask(face, ffhqAffine, enh.Size, opts, occMask);
                    result.Dispose();
                    finalMask?.Dispose();
                    modelMask?.Dispose();
                    return new SwappedCrop(blended32, face.TrackId, Stopwatch.GetTimestamp(), ms, MouthToCrop(face, ffhqAffine), enhMask) { AlignmentTemplate = FaceAligner.Ffhq512 };
                }
                catch
                {
                    blended32.Dispose();
                    enhMask?.Dispose();
                    throw;
                }
            }
            catch { result.Dispose(); finalMask?.Dispose(); modelMask?.Dispose(); throw; }
            finally { occMask?.Dispose(); }
        }
    }

    private Mat GetBoxMask(int size, float blur)
    {
        int key = (int)Math.Round(blur * 1000f);
        lock (_maskGate)
        {
            if (_boxMasks.TryGetValue((size, key), out var cached)) return cached;
            var created = FaceBlender.CreateBoxMask(size, blur);
            _boxMasks[(size, key)] = created;
            return created;
        }
    }

    private Mat? BuildMask(Mat targetCrop, Mat result, TrackedFace face, EngineOptions opts, Task<Mat>? occTask, bool keepOcc, out Mat? occOut)
    {
        Mat? shape = null, occ = null;
        occOut = null;
        try
        {
            if (opts.FaceShape && face.Landmarks68 is not null)
            {
                var a = face.Affine;
                var lm = face.Landmarks68.Select(p => new Vector2((float)(a[0] * p.X + a[1] * p.Y + a[2]), (float)(a[3] * p.X + a[4] * p.Y + a[5]))).ToArray();
                shape = FaceShapeMask.Create(lm, CropSize, opts.MaskBlur);
            }
            if (occTask is not null) { try { occ = occTask.GetAwaiter().GetResult(); } catch (Exception ex) { Log.LogDebug(ex, "Occlusion mask failed for one swap"); } }

            var box = GetBoxMask(CropSize, opts.MaskBlur);
            if (shape is null && occ is null)
            {
                if (opts.ColorCorrection) ColorTransfer.Match(result, targetCrop, box);
                FaceSharpen.Apply(result, opts.Sharpness);
                return null;
            }
            var final = new Mat(); Cv2.Min(box, shape ?? box, final);
            if (opts.ColorCorrection) ColorTransfer.Match(result, targetCrop, final);
            FaceSharpen.Apply(result, opts.Sharpness);
            if (occ is not null) Cv2.Min(final, occ, final);
            if (keepOcc && occ is not null) { occOut = occ; occ = null; }
            return final;
        }
        finally { shape?.Dispose(); occ?.Dispose(); }
    }

    private Mat? BuildEnhancedMask(TrackedFace face, double[] ffhqAffine, int size, EngineOptions opts, Mat? occInSwapCrop)
    {
        Mat? shape = null, occWarped = null;
        try
        {
            if (opts.FaceShape && face.Landmarks68 is not null)
            {
                var lm = face.Landmarks68.Select(p => new Vector2(
                    (float)(ffhqAffine[0] * p.X + ffhqAffine[1] * p.Y + ffhqAffine[2]),
                    (float)(ffhqAffine[3] * p.X + ffhqAffine[4] * p.Y + ffhqAffine[5]))).ToArray();
                shape = FaceShapeMask.Create(lm, size, opts.MaskBlur);
            }
            if (occInSwapCrop is not null)
            {
                var inv = FaceAligner.Invert(face.Affine);
                var m = new[]
                {
                    ffhqAffine[0] * inv[0] + ffhqAffine[1] * inv[3],
                    ffhqAffine[0] * inv[1] + ffhqAffine[1] * inv[4],
                    ffhqAffine[0] * inv[2] + ffhqAffine[1] * inv[5] + ffhqAffine[2],
                    ffhqAffine[3] * inv[0] + ffhqAffine[4] * inv[3],
                    ffhqAffine[3] * inv[1] + ffhqAffine[4] * inv[4],
                    ffhqAffine[3] * inv[2] + ffhqAffine[4] * inv[5] + ffhqAffine[5],
                };
                using var mMat = FaceAligner.ToMat(m);
                occWarped = new Mat();
                Cv2.WarpAffine(occInSwapCrop, occWarped, mMat, new Size(size, size), InterpolationFlags.Linear, BorderTypes.Constant, Scalar.All(1.0));
            }
            if (shape is null && occWarped is null) return null;
            var box = GetBoxMask(size, opts.MaskBlur);
            var final = new Mat();
            Cv2.Min(box, shape ?? box, final);
            if (occWarped is not null) Cv2.Min(final, occWarped, final);
            return final;
        }
        finally { shape?.Dispose(); occWarped?.Dispose(); }
    }

    private static Vector2[]? MouthToCrop(TrackedFace face, double[] affine)
    {
        if (face.Landmarks68 is null) return null;
        return MouthCompositor.OuterLip.Select(i => { var p = face.Landmarks68[i]; return new Vector2((float)(affine[0] * p.X + affine[1] * p.Y + affine[2]), (float)(affine[3] * p.X + affine[4] * p.Y + affine[5])); }).ToArray();
    }

    public void ApplyLiveMouth(Mat composite, Mat original, SwappedCrop crop, TrackedFace face)
    {
        if (!_config.Options.LiveMouth || face.Landmarks68 is null) return;
        Vector2[]? stale = null;
        if (crop.MouthInCrop is not null)
        {
            var affine = crop.AlignmentTemplate is not null
                ? FaceAligner.EstimateAffine(face.Landmarks5, crop.AlignmentTemplate, crop.Crop.Width)
                : face.Affine;
            var inv = FaceAligner.Invert(affine);
            stale = crop.MouthInCrop.Select(p => new Vector2((float)(inv[0] * p.X + inv[1] * p.Y + inv[2]), (float)(inv[3] * p.X + inv[4] * p.Y + inv[5]))).ToArray();
        }
        MouthCompositor.Apply(composite, original, face.Landmarks68, stale);
    }

    public void Composite(Mat frame, SwappedCrop crop, TrackedFace face)
    {
        var mask = crop.Mask ?? GetBoxMask(crop.Crop.Width, _config.Options.MaskBlur);
        var affine = crop.AlignmentTemplate is not null
            ? FaceAligner.EstimateAffine(face.Landmarks5, crop.AlignmentTemplate, crop.Crop.Width)
            : face.Affine;
        FaceBlender.PasteBack(frame, crop.Crop, mask, affine);
    }

    public Task<FaceSwapResult> SwapAsync(FaceSwapRequest request, CancellationToken ct = default)
    {
        if (_sourceTensor is null) throw new HyperSwapException("No source face is loaded. Select a face profile first.");
        return Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();
            var output = request.Frame.Image.Clone();
            double totalMs = 0;
            try
            {
                var faces = request.TargetFace is not null
                    ? new[] { request.TargetFace }
                    : DetectFaces(output, runDetector: true);
                foreach (var face in faces)
                {
                    ct.ThrowIfCancellationRequested();
                    using var swapped = SwapFace(request.Frame.Image, face);
                    totalMs += swapped.InferenceMs;
                    Composite(output, swapped, face);
                }
                return new FaceSwapResult(new VideoFrame(output, request.Frame.Id, request.Frame.CaptureTimestamp), totalMs, ModelName);
            }
            catch { output.Dispose(); throw; }
        }, ct);
    }

    public async Task<VideoFrame> ProcessFrameAsync(VideoFrame frame, CancellationToken ct = default)
    {
        var res = await SwapAsync(new FaceSwapRequest(frame), ct).ConfigureAwait(false);
        return res.Frame;
    }

    public async Task ReleaseAsync()
    {
        _swapModel = null; _detector = null; _detectorModel = null; _embedder = null; _sourceUnitEmb = null; _sourceTensor = null; _balancedSourceTensor = null;
        _landmarker = null; _occluder = null; _enhancer = null; _smoother.Clear(); _lmLast.Clear(); _lmPrevGray?.Dispose(); _lmPrevGray = null;
        lock (_targetEmbCache) _targetEmbCache.Clear();
        lock (_maskGate) { foreach (var m in _boxMasks.Values) m.Dispose(); _boxMasks.Clear(); }
        if (_auxCpuProvider is not null) { await _auxCpuProvider.DisposeAsync().ConfigureAwait(false); _auxCpuProvider = null; }
        lock (_trackGate) { _tracker.Reset(); _prevGray?.Dispose(); _prevGray = null; _needsDetection = true; }
        OnReleased();
        _status = new(EngineState.NotInitialized, "Released", false, null, 0);
    }

    public async ValueTask DisposeAsync() => await ReleaseAsync();
}
