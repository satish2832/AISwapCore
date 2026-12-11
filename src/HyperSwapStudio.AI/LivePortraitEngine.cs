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
/// Math helpers for KwaiVGI/LivePortrait (MIT license) following FaceFusion 3.3.0 live_portrait.py.
/// </summary>
public static class LivePortraitMath
{
    private static readonly float[] ExpressionMin =
    {
        -2.88067125e-02f, -8.12731311e-02f, -1.70541159e-03f,
        -4.88598682e-02f, -3.32196616e-02f, -1.67431499e-04f,
        -6.75425082e-02f, -4.28681746e-02f, -1.98950816e-04f,
        -7.23103955e-02f, -3.28503326e-02f, -7.31324719e-04f,
        -3.87073644e-02f, -6.01546466e-02f, -5.50269964e-04f,
        -6.38048723e-02f, -2.23840728e-01f, -7.13261834e-04f,
        -3.02710701e-02f, -3.93195450e-02f, -8.24086510e-06f,
        -2.95799859e-02f, -5.39318882e-02f, -1.74219604e-04f,
        -2.92359516e-02f, -1.53050944e-02f, -6.30460854e-05f,
        -5.56493877e-03f, -2.34344602e-02f, -1.26858242e-04f,
        -4.37593013e-02f, -2.77768299e-02f, -2.70503685e-02f,
        -1.76926646e-02f, -1.91676542e-02f, -1.15090821e-04f,
        -8.34268332e-03f, -3.99775570e-03f, -3.27481248e-05f,
        -3.40162888e-02f, -2.81868968e-02f, -1.96679524e-04f,
        -2.91855410e-02f, -3.97511162e-02f, -2.81230678e-05f,
        -1.50395725e-02f, -2.49494594e-02f, -9.42573533e-05f,
        -1.67938769e-02f, -2.00953931e-02f, -4.00750607e-04f,
        -1.86435618e-02f, -2.48535164e-02f, -2.74416432e-02f,
        -4.61211195e-03f, -1.21660791e-02f, -2.93173041e-04f,
        -4.10017073e-02f, -7.43824020e-02f, -4.42762971e-02f,
        -1.90370996e-02f, -3.74363363e-02f, -1.34740388e-02f,
    };

    private static readonly float[] ExpressionMax =
    {
        4.46682945e-02f, 7.08772913e-02f, 4.08344204e-04f,
        2.14308221e-02f, 6.15894832e-02f, 4.85319615e-05f,
        3.02363783e-02f, 4.45043296e-02f, 1.28298725e-05f,
        3.05869691e-02f, 3.79812494e-02f, 6.57040102e-04f,
        4.45670523e-02f, 3.97259220e-02f, 7.10966764e-04f,
        9.43699256e-02f, 9.85926315e-02f, 2.02551950e-04f,
        1.61131397e-02f, 2.92906128e-02f, 3.44733417e-06f,
        5.23825921e-02f, 1.07065082e-01f, 6.61510974e-04f,
        2.85718683e-03f, 8.32320191e-03f, 2.39314613e-04f,
        2.57947259e-02f, 1.60935968e-02f, 2.41853559e-05f,
        4.90833223e-02f, 3.43903080e-02f, 3.22353356e-02f,
        1.44766076e-02f, 3.39248963e-02f, 1.42291479e-04f,
        8.75749043e-04f, 6.82212645e-03f, 2.76097053e-05f,
        1.86958015e-02f, 3.84016186e-02f, 7.33085908e-05f,
        2.01714113e-02f, 4.90544215e-02f, 2.34028921e-05f,
        2.46518422e-02f, 3.29151377e-02f, 3.48571630e-05f,
        2.22457591e-02f, 1.21796541e-02f, 1.56396593e-04f,
        1.72109623e-02f, 3.01626958e-02f, 1.36556877e-02f,
        1.83460284e-02f, 1.61141958e-02f, 2.87440169e-04f,
        3.57594155e-02f, 1.80554688e-01f, 2.75554154e-02f,
        2.17450950e-02f, 8.66811201e-02f, 3.34241726e-02f,
    };

    /// <summary>Scales 5-point landmarks around the nose tip (index 2) to frame the full head + hair + ears.</summary>
    public static Vector2[] ScaleLandmarks5(Vector2[] landmarks5, float scale = 1.5f)
    {
        var center = landmarks5[2];
        var scaled = new Vector2[5];
        for (int i = 0; i < 5; i++) scaled[i] = (landmarks5[i] - center) * scale + center;
        return scaled;
    }

    /// <summary>Extrinsic XYZ Euler rotation matrix matching scipy.spatial.transform.Rotation.from_euler('xyz', [pitch, yaw, roll], degrees=True).</summary>
    public static float[,] CreateRotation(float pitchDeg, float yawDeg, float rollDeg)
    {
        float rx = pitchDeg * (MathF.PI / 180f);
        float ry = yawDeg * (MathF.PI / 180f);
        float rz = rollDeg * (MathF.PI / 180f);
        float cx = MathF.Cos(rx), sx = MathF.Sin(rx);
        float cy = MathF.Cos(ry), sy = MathF.Sin(ry);
        float cz = MathF.Cos(rz), sz = MathF.Sin(rz);
        return new float[3, 3]
        {
            { cy * cz,  cz * sx * sy - cx * sz,  cx * cz * sy + sx * sz },
            { cy * sz,  cx * cz + sx * sy * sz,  cx * sy * sz - cz * sx },
            { -sy,      cy * sx,                 cx * cy                },
        };
    }

    public static float[] LimitExpression(float[] expression)
    {
        var clamped = new float[63];
        for (int i = 0; i < 63; i++) clamped[i] = Math.Clamp(expression[i], ExpressionMin[i], ExpressionMax[i]);
        return clamped;
    }

    /// <summary>Computes scale * (kp @ rot.T + exp) + trans for the 21x3 implicit keypoints.</summary>
    public static TensorData TransformKeypoints(float[] canonicalKp, float[,] rot, float[] expression, float scale, float[] translation)
    {
        var t = TensorData.Create(1, 21, 3);
        var d = t.Data;
        for (int k = 0; k < 21; k++)
        {
            int o = k * 3;
            float x = canonicalKp[o], y = canonicalKp[o + 1], z = canonicalKp[o + 2];
            float rx = x * rot[0, 0] + y * rot[0, 1] + z * rot[0, 2];
            float ry = x * rot[1, 0] + y * rot[1, 1] + z * rot[1, 2];
            float rz = x * rot[2, 0] + y * rot[2, 1] + z * rot[2, 2];
            d[o] = scale * (rx + expression[o]) + translation[0];
            d[o + 1] = scale * (ry + expression[o + 1]) + translation[1];
            d[o + 2] = scale * (rz + expression[o + 2]) + translation[2];
        }
        return t;
    }
}

/// <summary>
/// Full-head portrait animation engine based on KwaiVGI/LivePortrait (MIT license).
/// Animates 100% of the source portrait (hair, skin color, head shape, jawline, ears, background) directly from live webcam
/// head pose, eye gaze/blinks, and lip movements.
/// </summary>
public sealed class LivePortraitEngine : IFaceSwapEngine
{
    private const int CropSize = 512;
    private const int MotionSize = 256;
    private const float HeadScale = 1.5f;

    private readonly Func<string?, IModelManager> _managerFactory;
    private readonly ILogger _log;
    private readonly object _trackGate = new();
    private readonly object _inferGate = new();
    private readonly object _maskGate = new();
    private readonly FaceTracker _tracker = new() { MatchIou = 0.2f, GraceMissed = 2 };

    private EngineConfig _config = null!;
    private IModelManager _models = null!;
    private CpuInferenceProvider? _auxCpuProvider;
    private IInferenceModel? _detectorModel;
    private ScrfdFaceDetector? _detector;
    private IInferenceModel? _featureModel;
    private IInferenceModel? _motionModel;
    private IInferenceModel? _stitcherModel;
    private IInferenceModel? _generatorModel;
    private FaceParser? _parser;

    // Cached source portrait state (computed once on LoadSourceFaceAsync)
    private Mat? _sourcePortrait;
    private double[]? _srcAffine;
    private TensorData? _srcFeatureVolume;
    private float _srcScale;
    private float[]? _srcTranslation;
    private float[]? _srcCanonicalKp;
    private TensorData? _srcOrigKp;
    private TensorData? _motionInput;

    private Mat? _boxMask;
    private float _boxMaskBlur = -1f;
    private Mat? _prevAlphaMask;
    private int _prevMaskTrackId = -1;
    private bool _hasPoseHistory;
    private float _smoothPitch, _smoothYaw, _smoothRoll;
    private Mat? _prevGray;
    private int _lockedTrack = -1;
    private volatile bool _needsDetection = true;
    private EngineStatus _status = new(EngineState.NotInitialized, "Not initialised", false, null, 0);

    public LivePortraitEngine(Func<string?, IModelManager>? managerFactory = null, ILogger<LivePortraitEngine>? logger = null)
    {
        _managerFactory = managerFactory ?? (dir => new ModelManager(dir));
        _log = (ILogger?)logger ?? NullLogger.Instance;
    }

    public string ModelName => _config?.SwapModelName ?? ModelManager.LivePortraitModel;
    public bool NeedsDetection => _needsDetection;
    public bool ExpressionAvailable => false;
    public EngineStatus GetEngineStatus() => _status;

    public async Task InitializeAsync(IInferenceProvider provider, EngineConfig config, CancellationToken ct = default)
    {
        _config = config;
        _models = _managerFactory(config.ModelDirectory);
        _status = new(EngineState.Initializing, "Loading LivePortrait 512…", false, provider.GetProviderInfo().DisplayName, 0);
        var sw = Stopwatch.StartNew();
        try
        {
            _models.EnsureReady(_config.SwapModelName);
            bool cpu = provider.Kind == ProviderKind.Cpu;
            bool splitAux = provider.Kind is ProviderKind.DirectMl or ProviderKind.OpenVino;

            IInferenceProvider auxProvider = provider;
            if (splitAux)
            {
                _auxCpuProvider = new CpuInferenceProvider(_log);
                await _auxCpuProvider.InitializeAsync(ct).ConfigureAwait(false);
                auxProvider = _auxCpuProvider;
            }
            bool auxCpu = auxProvider.Kind == ProviderKind.Cpu;
            var heavyOpts = new ModelLoadOptions(cpu ? _config.SwapThreads : 0, true, cpu ? CoreClass.Performance : CoreClass.Any);
            var auxOpts = new ModelLoadOptions(auxCpu ? _config.AuxThreads : 0, true, cpu ? CoreClass.Efficiency : CoreClass.Any);

            _detectorModel = await auxProvider.LoadModelAsync(_models.PathOf(ModelManager.DetectorModel), auxOpts, ct).ConfigureAwait(false);
            _featureModel = await provider.LoadModelAsync(_models.PathOf(ModelManager.LivePortraitFeatureExtractor), heavyOpts, ct).ConfigureAwait(false);
            _motionModel = await provider.LoadModelAsync(_models.PathOf(ModelManager.LivePortraitMotionExtractor), heavyOpts, ct).ConfigureAwait(false);
            // The stitcher is a tiny 0.18 MB MLP (~0.3 ms on CPU); keeping it on CPU avoids GPU dispatch overhead.
            _stitcherModel = await auxProvider.LoadModelAsync(_models.PathOf(ModelManager.LivePortraitStitcher), new ModelLoadOptions(auxCpu ? 2 : 0, true, CoreClass.Any), ct).ConfigureAwait(false);

            var genPath = _models.PathOf(ModelManager.LivePortraitGenerator);
            if (provider.Kind == ProviderKind.OpenVino)
            {
                var ovGenPath = _models.PathOf(ModelManager.LivePortraitGeneratorOpenVino);
                if (File.Exists(ovGenPath)) genPath = ovGenPath;
            }
            _generatorModel = await provider.LoadModelAsync(genPath, heavyOpts, ct).ConfigureAwait(false);

            // Prefer higher-accuracy bisenet_resnet_34 (clean hair & collar edges, ~50 ms on OpenVINO / ~4 ms on RTX),
            // falling back to bisenet_resnet_18 if bisenet_resnet_34 is not installed.
            string? parserName = File.Exists(_models.PathOf(ModelManager.FaceParserModel))
                ? ModelManager.FaceParserModel
                : File.Exists(_models.PathOf(ModelManager.FaceParserFastModel)) ? ModelManager.FaceParserFastModel : null;
            if (parserName is not null)
            {
                try
                {
                    var pm = await provider.LoadModelAsync(_models.PathOf(parserName), heavyOpts, ct).ConfigureAwait(false);
                    _parser = new FaceParser(pm);
                    _log.LogInformation("Face parser {Model} loaded on {Provider} for live-background compositing", parserName, provider.GetProviderInfo().DisplayName);
                }
                catch (Exception ex) when (ex is HyperSwapException)
                {
                    _parser = null;
                    _log.LogWarning(ex, "Face parser {Model} could not be loaded; LivePortrait will render on the source portrait canvas", parserName);
                }
            }
            else _log.LogWarning("Optional face parser ({Fast}.onnx or {Full}.onnx) not found: LivePortrait will render on the source portrait background", ModelManager.FaceParserFastModel, ModelManager.FaceParserModel);

            _detector = new ScrfdFaceDetector(_detectorModel, _config.Options.DetectorSize);
            _motionInput = TensorData.Create(1, 3, MotionSize, MotionSize);
            ApplyTrackerOptions();
            sw.Stop();
            _status = new(EngineState.Ready, $"Loaded {ModelName}", _srcFeatureVolume is not null, provider.GetProviderInfo().DisplayName, sw.Elapsed.TotalMilliseconds);
            _log.LogInformation("LivePortraitEngine ({Model}) ready on {Provider} in {Ms:F0} ms", ModelName, provider.GetProviderInfo().DisplayName, sw.Elapsed.TotalMilliseconds);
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
            throw new FaceNotFoundException("No face was detected in the source portrait.");
    }

    public Task<int> LoadSourceFacesAsync(IReadOnlyList<Mat> sourceImages, CancellationToken ct = default)
    {
        if (_detector is null || _featureModel is null || _motionModel is null)
            throw new InvalidOperationException("Engine is not initialised.");

        return Task.Run(() =>
        {
            Mat? chosen = null;
            DetectedFace? chosenFace = null;
            foreach (var img in sourceImages)
            {
                ct.ThrowIfCancellationRequested();
                var faces = _detector.Detect(img, Math.Min(_config.Options.DetectionConfidence, 0.5f));
                if (faces.Count == 0) continue;
                chosen = img;
                chosenFace = faces.OrderByDescending(f => f.Box.Area).First();
                break;
            }
            if (chosen is null || chosenFace is null)
                throw new FaceNotFoundException("No face was detected in the source portrait.");

            var srcAffine = FaceAligner.EstimateAffine(LivePortraitMath.ScaleLandmarks5(chosenFace.Landmarks5, HeadScale), FaceAligner.Ffhq512, CropSize);
            using var srcCrop = FaceAligner.WarpCrop(chosen, srcAffine, CropSize);
            var inp = TensorData.Create(1, 3, MotionSize, MotionSize);
            FillMotionInput(srcCrop, inp.Data);

            TensorData featVol;
            IReadOnlyList<TensorData> mSrc;
            lock (_inferGate)
            {
                featVol = _featureModel.Run(new Dictionary<string, TensorData> { ["input"] = inp })[0];
                mSrc = _motionModel.Run(new Dictionary<string, TensorData> { ["input"] = inp });
            }

            float pS = mSrc[0].Data[0], yS = mSrc[1].Data[0], rS = mSrc[2].Data[0], scS = mSrc[3].Data[0];
            float[] tS = (float[])mSrc[4].Data.Clone();
            float[] expS = (float[])mSrc[5].Data.Clone();
            float[] kpS = (float[])mSrc[6].Data.Clone();
            var kpOrig = LivePortraitMath.TransformKeypoints(kpS, LivePortraitMath.CreateRotation(pS, yS, rS), expS, scS, tS);

            var portraitCopy = chosen.Clone();
            lock (_inferGate)
            {
                _sourcePortrait?.Dispose();
                _sourcePortrait = portraitCopy;
                _srcAffine = srcAffine;
                _srcFeatureVolume = featVol;
                _srcScale = scS;
                _srcTranslation = tS;
                _srcCanonicalKp = kpS;
                _srcOrigKp = kpOrig;
                _prevAlphaMask?.Dispose();
                _prevAlphaMask = null;
                _prevMaskTrackId = -1;
                _hasPoseHistory = false;
            }

            _status = _status with { SourceLoaded = true };
            _log.LogInformation("LivePortrait source portrait prepared ({W}x{H}, pose pitch={P:F1} yaw={Y:F1} roll={R:F1})", chosen.Width, chosen.Height, pS, yS, rS);
            return 1;
        }, ct);
    }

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
            _prevGray?.Dispose();
            _prevGray = gray;

            var faces = _tracker.Current
                .Select(t => new TrackedFace(
                    t.Id, t.Box, t.Score, t.Landmarks,
                    FaceAligner.EstimateAffine(LivePortraitMath.ScaleLandmarks5(t.Landmarks, HeadScale), FaceAligner.Ffhq512, CropSize)))
                .ToList();
            return Select(faces, frame.Width, frame.Height, o);
        }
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
                    if (Vector2.Distance(new Vector2(next[i].X - prev[i].X, next[i].Y - prev[i].Y), d) > 0.35 * scale) ok = false;
            }
            if (ok) _tracker.Move(id, next.Select(p => new Vector2(p.X, p.Y)).ToArray());
            else { allOk = false; _needsDetection = true; }
        }
        return allOk;
    }

    private IReadOnlyList<TrackedFace> Select(List<TrackedFace> faces, int w, int h, EngineOptions o)
    {
        if (faces.Count == 0) { _lockedTrack = -1; return faces; }
        TrackedFace? pick = o.Tracking && _lockedTrack >= 0 ? faces.FirstOrDefault(f => f.TrackId == _lockedTrack) : null;
        pick ??= o.Selection == FaceSelectionMode.CenterMost
            ? faces.OrderBy(f => Vector2.DistanceSquared(f.Box.Center, new Vector2(w / 2f, h / 2f))).First()
            : faces.OrderByDescending(f => f.Box.Area).First();
        _lockedTrack = pick.TrackId;
        return new[] { pick };
    }

    public unsafe SwappedCrop SwapFace(Mat frame, TrackedFace face)
    {
        if (_motionModel is null || _stitcherModel is null || _generatorModel is null || _motionInput is null)
            throw new InvalidOperationException("Engine is not initialised.");
        if (_srcFeatureVolume is null || _srcCanonicalKp is null || _srcTranslation is null || _srcOrigKp is null)
            throw new HyperSwapException("No source face is loaded. Select a face profile first.");

        using var drvCrop = FaceAligner.WarpCrop(frame, face.Affine, CropSize);
        lock (_inferGate)
        {
            FillMotionInput(drvCrop, _motionInput.Data);
            var sw = Stopwatch.StartNew();
            var mDrv = _motionModel.Run(new Dictionary<string, TensorData> { ["input"] = _motionInput });
            float rawPitch = Math.Clamp(mDrv[0].Data[0], -30f, 30f);
            float rawYaw = Math.Clamp(mDrv[1].Data[0], -50f, 50f);
            // face.Affine already un-rotates live head roll, so damp residual roll to prevent double-rotation wobble.
            float rawRoll = Math.Clamp(mDrv[2].Data[0], -10f, 10f) * 0.4f;
            if (!_hasPoseHistory || _prevMaskTrackId != face.TrackId)
            {
                _smoothPitch = rawPitch; _smoothYaw = rawYaw; _smoothRoll = rawRoll;
                _hasPoseHistory = true;
            }
            else
            {
                const float poseAlpha = 0.72f;
                _smoothPitch = poseAlpha * rawPitch + (1f - poseAlpha) * _smoothPitch;
                _smoothYaw = poseAlpha * rawYaw + (1f - poseAlpha) * _smoothYaw;
                _smoothRoll = poseAlpha * rawRoll + (1f - poseAlpha) * _smoothRoll;
            }
            // Keep facial expressions (lips, jaw, blinks, eyebrows) un-smoothed for crisp, immediate lip sync.
            var exp = LivePortraitMath.LimitExpression(mDrv[5].Data);

            var kpDriven = LivePortraitMath.TransformKeypoints(_srcCanonicalKp, LivePortraitMath.CreateRotation(_smoothPitch, _smoothYaw, _smoothRoll), exp, _srcScale, _srcTranslation);
            var kpStitched = _stitcherModel.Run(new Dictionary<string, TensorData> { ["source"] = kpDriven, ["target"] = _srcOrigKp })[0];
            var genOut = _generatorModel.Run(new Dictionary<string, TensorData>
            {
                ["feature_volume"] = _srcFeatureVolume,
                ["source"] = kpStitched,
                ["target"] = _srcOrigKp,
            })[0];
            double ms = sw.Elapsed.TotalMilliseconds;

            var result = new Mat(CropSize, CropSize, MatType.CV_32FC3);
            int plane = CropSize * CropSize;
            float* dst = (float*)result.Data.ToPointer();
            var d = genOut.Data;
            for (int i = 0, p = 0; i < plane; i++, p += 3)
            {
                dst[p] = Math.Clamp(d[2 * plane + i], 0f, 1f) * 255f;     // B
                dst[p + 1] = Math.Clamp(d[plane + i], 0f, 1f) * 255f;     // G
                dst[p + 2] = Math.Clamp(d[i], 0f, 1f) * 255f;             // R
            }

            if (_parser is null)
                return new SwappedCrop(result, face.TrackId, Stopwatch.GetTimestamp(), ms);

            Mat? finalMask = null;
            Mat? excessMask = null;
            try
            {
                var swParse = Stopwatch.StartNew();
                using var anim8 = new Mat();
                result.ConvertTo(anim8, MatType.CV_8UC3);
                var (animHeadBin, animNeckBin) = _parser.ParseHeadAndNeck(anim8);
                using var _ah = animHeadBin;
                using var _an = animNeckBin;
                using var drvHeadBin = _parser.ParseHeadHairMask(drvCrop, includeNeck: false);
                ms += swParse.Elapsed.TotalMilliseconds;

                // Crisp hair/head alpha + softly feathered neck bottom so the collar transition melts smoothly into the live shirt.
                using var headF = new Mat();
                animHeadBin.ConvertTo(headF, MatType.CV_32FC1, 1.0 / 255.0);
                Cv2.GaussianBlur(headF, headF, new Size(5, 5), 1.5);

                using var neckF = new Mat();
                animNeckBin.ConvertTo(neckF, MatType.CV_32FC1, 1.0 / 255.0);
                ApplyBottomFade(neckF, animNeckBin);
                Cv2.GaussianBlur(neckF, neckF, new Size(15, 15), 4.5);

                using var combinedF = new Mat();
                Cv2.Max(headF, neckF, combinedF);

                var borderMask = GetBoxMask(0.06f);
                finalMask = new Mat();
                Cv2.Min(combinedF, borderMask, finalMask);

                // Temporal EMA on the canonical 512x512 alpha mask removes frame-to-frame hair/collar edge shimmer.
                if (_prevAlphaMask is not null && _prevMaskTrackId == face.TrackId)
                {
                    Cv2.AddWeighted(finalMask, 0.72, _prevAlphaMask, 0.28, 0.0, finalMask);
                }
                _prevAlphaMask?.Dispose();
                _prevAlphaMask = finalMask.Clone();
                _prevMaskTrackId = face.TrackId;

                // Conservative excess-hair rim (head+hair only, never shoulders/collar) to prevent background smear glitches.
                using var animCombinedBin = new Mat();
                Cv2.BitwiseOr(animHeadBin, animNeckBin, animCombinedBin);
                excessMask = new Mat();
                Cv2.Subtract(drvHeadBin, animCombinedBin, excessMask);
                int rawExcess = Cv2.CountNonZero(excessMask);
                if (rawExcess > 80 && rawExcess < 40_000)
                {
                    using var kDil = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(7, 7));
                    Cv2.Dilate(excessMask, excessMask, kDil);
                }
                else
                {
                    excessMask.Dispose();
                    excessMask = null;
                }

                return new SwappedCrop(result, face.TrackId, Stopwatch.GetTimestamp(), ms, null, finalMask) { ModelMask = excessMask };
            }
            catch
            {
                result.Dispose();
                finalMask?.Dispose();
                excessMask?.Dispose();
                throw;
            }
        }
    }

    public void Composite(Mat frame, SwappedCrop crop, TrackedFace face)
    {
        // Live-background mode: composite animated head + hair + ears + neck directly onto the original live video frame!
        if (crop.Mask is not null)
        {
            if (crop.ModelMask is not null && !crop.ModelMask.Empty() && Cv2.CountNonZero(crop.ModelMask) > 20)
                InpaintExcessHairRim(frame, crop.ModelMask, face.Affine);

            FaceBlender.PasteBack(frame, crop.Crop, crop.Mask, face.Affine);
            return;
        }

        // Fallback when bisenet_resnet_34.onnx is not installed: render onto the source portrait canvas.
        Mat? portrait;
        double[]? affine;
        lock (_inferGate)
        {
            if (_sourcePortrait is null || _srcAffine is null) return;
            portrait = _sourcePortrait.Clone();
            affine = _srcAffine;
        }
        using (portrait)
        {
            var mask = GetBoxMask(Math.Max(_config.Options.MaskBlur, 0.12f));
            FaceBlender.PasteBack(portrait, crop.Crop, mask, affine);
            FitInto(portrait, frame);
        }
    }

    private static void InpaintExcessHairRim(Mat frame, Mat excess512, double[] affine)
    {
        var inv = FaceAligner.Invert(affine);
        var xs = new[] { 0.0, CropSize, CropSize, 0 };
        var ys = new[] { 0.0, 0, CropSize, CropSize };
        double minX = double.MaxValue, minY = double.MaxValue, maxX = double.MinValue, maxY = double.MinValue;
        for (int i = 0; i < 4; i++)
        {
            double x = inv[0] * xs[i] + inv[1] * ys[i] + inv[2];
            double y = inv[3] * xs[i] + inv[4] * ys[i] + inv[5];
            minX = Math.Min(minX, x); maxX = Math.Max(maxX, x);
            minY = Math.Min(minY, y); maxY = Math.Max(maxY, y);
        }
        const int pad = 24;
        int x0 = Math.Clamp((int)Math.Floor(minX) - pad, 0, frame.Width);
        int y0 = Math.Clamp((int)Math.Floor(minY) - pad, 0, frame.Height);
        int x1 = Math.Clamp((int)Math.Ceiling(maxX) + pad, 0, frame.Width);
        int y1 = Math.Clamp((int)Math.Ceiling(maxY) + pad, 0, frame.Height);
        int rw = x1 - x0, rh = y1 - y0;
        if (rw < 16 || rh < 16) return;

        var pm = (double[])inv.Clone();
        pm[2] -= x0;
        pm[5] -= y0;
        using var m = FaceAligner.ToMat(pm);
        using var roiMask = new Mat();
        Cv2.WarpAffine(excess512, roiMask, m, new Size(rw, rh), InterpolationFlags.Nearest, BorderTypes.Constant, Scalar.All(0));
        if (Cv2.CountNonZero(roiMask) < 20) return;

        using var roi = new Mat(frame, new Rect(x0, y0, rw, rh));
        int sw = Math.Max(8, rw / 2), sh = Math.Max(8, rh / 2);
        using var smallImg = new Mat();
        using var smallMask = new Mat();
        using var smallOut = new Mat();
        Cv2.Resize(roi, smallImg, new Size(sw, sh), 0, 0, InterpolationFlags.Area);
        Cv2.Resize(roiMask, smallMask, new Size(sw, sh), 0, 0, InterpolationFlags.Nearest);
        Cv2.Inpaint(smallImg, smallMask, smallOut, 5, InpaintTypes.Telea);
        using var fullOut = new Mat();
        Cv2.Resize(smallOut, fullOut, new Size(rw, rh), 0, 0, InterpolationFlags.Linear);
        // Feather the inpainted rim gently so there is no hard step against the live background.
        using var softMask = new Mat();
        roiMask.ConvertTo(softMask, MatType.CV_32FC1, 1.0 / 255.0);
        Cv2.GaussianBlur(softMask, softMask, new Size(5, 5), 1.5);
        BlendInPlace(roi, fullOut, softMask);
    }

    private static unsafe void BlendInPlace(Mat dst8, Mat src8, Mat alpha32)
    {
        int h = dst8.Rows, w = dst8.Cols;
        byte* dp0 = (byte*)dst8.Data.ToPointer(); long ds = dst8.Step();
        byte* sp0 = (byte*)src8.Data.ToPointer(); long ss = src8.Step();
        byte* ap0 = (byte*)alpha32.Data.ToPointer(); long astep = alpha32.Step();
        for (int y = 0; y < h; y++)
        {
            byte* d = dp0 + y * ds; byte* s = sp0 + y * ss; float* a = (float*)(ap0 + y * astep);
            for (int x = 0; x < w; x++)
            {
                float wgt = Math.Clamp(a[x], 0f, 1f);
                if (wgt <= 0.005f) continue;
                int o = x * 3;
                d[o] = (byte)(d[o] * (1f - wgt) + s[o] * wgt);
                d[o + 1] = (byte)(d[o + 1] * (1f - wgt) + s[o + 1] * wgt);
                d[o + 2] = (byte)(d[o + 2] * (1f - wgt) + s[o + 2] * wgt);
            }
        }
    }

    /// <summary>Fades out the lowest 25% of the neck mask smoothly so the neck melts naturally into the live collar/shirt.</summary>
    private static unsafe void ApplyBottomFade(Mat neckF, Mat neckBin)
    {
        var bbox = Cv2.BoundingRect(neckBin);
        if (bbox.Height < 12) return;
        int fadeStart = bbox.Y + (int)(bbox.Height * 0.72f);
        int fadeEnd = Math.Min(neckF.Rows - 1, bbox.Y + bbox.Height);
        int span = Math.Max(1, fadeEnd - fadeStart);
        byte* p0 = (byte*)neckF.Data.ToPointer();
        long step = neckF.Step();
        int cols = neckF.Cols;
        for (int y = fadeStart; y <= fadeEnd; y++)
        {
            float factor = 1f - (float)(y - fadeStart) / span;
            float* row = (float*)(p0 + y * step);
            for (int x = bbox.X; x < Math.Min(cols, bbox.X + bbox.Width); x++)
                row[x] *= factor;
        }
    }

    public void ApplyLiveMouth(Mat composite, Mat original, SwappedCrop crop, TrackedFace face)
    {
        // LivePortrait synthesises the entire animated head, lips, teeth and skin directly; live mouth overlay is not needed.
    }

    public Task<FaceSwapResult> SwapAsync(FaceSwapRequest request, CancellationToken ct = default)
    {
        if (_srcFeatureVolume is null) throw new HyperSwapException("No source face is loaded. Select a face profile first.");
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
                if (faces.Count > 0)
                {
                    var face = faces[0];
                    using var swapped = SwapFace(request.Frame.Image, face);
                    totalMs = swapped.InferenceMs;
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

    private Mat GetBoxMask(float blur)
    {
        lock (_maskGate)
        {
            if (_boxMask is null || Math.Abs(_boxMaskBlur - blur) > 1e-4f)
            {
                _boxMask?.Dispose();
                _boxMask = FaceBlender.CreateBoxMask(CropSize, blur);
                _boxMaskBlur = blur;
            }
            return _boxMask;
        }
    }

    private static unsafe void FillMotionInput(Mat crop512Bgr8, float[] dst)
    {
        using var r256 = new Mat();
        Cv2.Resize(crop512Bgr8, r256, new Size(MotionSize, MotionSize), 0, 0, InterpolationFlags.Area);
        int plane = MotionSize * MotionSize;
        byte* p0 = (byte*)r256.Data.ToPointer();
        long step = r256.Step();
        for (int y = 0; y < MotionSize; y++)
        {
            byte* row = p0 + y * step;
            for (int x = 0; x < MotionSize; x++)
            {
                int i = y * MotionSize + x;
                byte* p = row + x * 3;
                dst[i] = p[2] * (1f / 255f);             // R
                dst[plane + i] = p[1] * (1f / 255f);     // G
                dst[2 * plane + i] = p[0] * (1f / 255f); // B
            }
        }
    }

    private static void FitInto(Mat src, Mat dst)
    {
        double scale = Math.Min((double)dst.Width / src.Width, (double)dst.Height / src.Height);
        int nw = Math.Max(1, (int)Math.Round(src.Width * scale));
        int nh = Math.Max(1, (int)Math.Round(src.Height * scale));
        using var resized = new Mat();
        Cv2.Resize(src, resized, new Size(nw, nh), 0, 0, scale < 1.0 ? InterpolationFlags.Area : InterpolationFlags.Linear);
        dst.SetTo(new Scalar(18, 20, 24));
        int ox = (dst.Width - nw) / 2;
        int oy = (dst.Height - nh) / 2;
        using var roi = new Mat(dst, new Rect(ox, oy, nw, nh));
        resized.CopyTo(roi);
    }

    public async Task ReleaseAsync()
    {
        lock (_inferGate)
        {
            _featureModel = null; _motionModel = null; _stitcherModel = null; _generatorModel = null; _parser = null;
            _srcFeatureVolume = null; _srcTranslation = null; _srcCanonicalKp = null; _srcOrigKp = null; _srcAffine = null;
            _sourcePortrait?.Dispose(); _sourcePortrait = null;
            _prevAlphaMask?.Dispose(); _prevAlphaMask = null; _prevMaskTrackId = -1; _hasPoseHistory = false;
        }
        _detector = null; _detectorModel = null;
        lock (_maskGate) { _boxMask?.Dispose(); _boxMask = null; _boxMaskBlur = -1f; }
        if (_auxCpuProvider is not null) { await _auxCpuProvider.DisposeAsync().ConfigureAwait(false); _auxCpuProvider = null; }
        lock (_trackGate) { _tracker.Reset(); _prevGray?.Dispose(); _prevGray = null; _needsDetection = true; }
        _status = new(EngineState.NotInitialized, "Released", false, null, 0);
    }

    public async ValueTask DisposeAsync() => await ReleaseAsync();
}
