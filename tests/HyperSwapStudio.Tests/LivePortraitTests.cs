using System.Numerics;
using HyperSwapStudio.AI;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.Tests;

public class LivePortraitUnitTests
{
    [Fact]
    public void CreateRotation_ZeroAngles_IsIdentity_AndOrthogonalForArbitraryAngles()
    {
        var id = LivePortraitMath.CreateRotation(0f, 0f, 0f);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                Assert.Equal(r == c ? 1f : 0f, id[r, c], 5);

        var rot = LivePortraitMath.CreateRotation(15f, -25f, 10f);
        // R * R^T == I
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
            {
                float dot = rot[i, 0] * rot[j, 0] + rot[i, 1] * rot[j, 1] + rot[i, 2] * rot[j, 2];
                Assert.Equal(i == j ? 1f : 0f, dot, 4);
            }
    }

    [Fact]
    public void ScaleLandmarks5_FixesNoseTip_AndExpandsEyeDistance()
    {
        var lm = new[]
        {
            new Vector2(100, 100), new Vector2(160, 100), new Vector2(130, 130),
            new Vector2(110, 160), new Vector2(150, 160),
        };
        var scaled = LivePortraitMath.ScaleLandmarks5(lm, 1.5f);
        Assert.Equal(lm[2], scaled[2]);
        Assert.Equal(90f, Vector2.Distance(scaled[0], scaled[1]), 3);
    }

    [Fact]
    public void LimitExpression_ClampsExtremeValues()
    {
        var huge = Enumerable.Repeat(10f, 63).ToArray();
        var clamped = LivePortraitMath.LimitExpression(huge);
        Assert.All(clamped, v => Assert.True(v < 0.25f && v > -0.25f));
    }

    [Fact]
    public void EngineFactory_CreatesLivePortraitEngine_AndModelManagerValidatesFiveFiles()
    {
        var factory = new FaceSwapEngineFactory();
        using var dir = new TempDir();
        Assert.IsType<LivePortraitEngine>(factory.Create(ModelManager.LivePortraitModel));

        var mm = new ModelManager(dir.Path);
        var checks = mm.Validate(ModelManager.LivePortraitModel, verifyHashes: false);
        Assert.Equal(5, checks.Count);
        Assert.Contains(checks, c => c.Name == ModelManager.LivePortraitFeatureExtractor);
        Assert.Contains(checks, c => c.Name == ModelManager.LivePortraitMotionExtractor);
        Assert.Contains(checks, c => c.Name == ModelManager.LivePortraitStitcher);
        Assert.Contains(checks, c => c.Name == ModelManager.LivePortraitGenerator);
        Assert.Contains(checks, c => c.Name == ModelManager.DetectorModel);
        Assert.EndsWith("live_portrait_motion_extractor.onnx", mm.PrimaryModelPath(ModelManager.LivePortraitModel));
    }
}

[Collection("RealModelHeavy")]
public class LivePortraitIntegrationTests
{
    [RequiresModelsFact]
    public async Task LivePortraitEngine_AnimatesSourcePortrait_AndSupportsSwitchableEngine()
    {
        var dir = new[] { TestAssets.ModelDir(), ModelManager.DefaultDirectory }
            .FirstOrDefault(d => d is not null
                && File.Exists(Path.Combine(d, ModelManager.LivePortraitGenerator + ".onnx"))
                && File.Exists(Path.Combine(d, ModelManager.LivePortraitMotionExtractor + ".onnx"))
                && File.Exists(Path.Combine(d, ModelManager.LivePortraitFeatureExtractor + ".onnx"))
                && File.Exists(Path.Combine(d, ModelManager.LivePortraitStitcher + ".onnx")));
        if (dir is null) return;

        var factory = new InferenceProviderFactory();
        var sel = await factory.SelectAsync(InferenceMode.Auto, Path.Combine(dir, ModelManager.LivePortraitMotionExtractor + ".onnx"), allowCpuFallback: true);
        await using var provider = sel.Provider!;

        var opts = new EngineOptions(0.5f, FaceSelectionMode.Largest, false, 1, 0.2f, 640, false, false, false, 1);
        await using var engine = new SwitchableFaceSwapEngine(new FaceSwapEngineFactory());
        await engine.InitializeAsync(provider, new EngineConfig(ModelManager.LivePortraitModel, 6, 4, opts, dir));

        using var lena = Cv2.ImRead(TestAssets.Image("lena.jpg")!);
        using var astronaut = Cv2.ImRead(TestAssets.Image("astronaut.png")!);
        await engine.LoadSourceFaceAsync(lena);

        using var inputFrame = new VideoFrame(astronaut.Clone(), 1, 0);
        using var res = await engine.SwapAsync(new FaceSwapRequest(inputFrame));
        Assert.Equal(ModelManager.LivePortraitModel, res.ModelName);
        Assert.True(res.InferenceMs > 0);
        Assert.Equal(astronaut.Width, res.Frame.Image.Width);
        Assert.Equal(astronaut.Height, res.Frame.Image.Height);

        // Second (warm) frame verifies real steady-state latency on OpenVINO GPU (< 500 ms vs ~1450 ms on DirectML)
        if (provider.Kind == ProviderKind.OpenVino)
        {
            using var inputFrame2 = new VideoFrame(astronaut.Clone(), 2, 0);
            using var res2 = await engine.SwapAsync(new FaceSwapRequest(inputFrame2));
            Assert.True(res2.InferenceMs < 500.0, $"expected fast OpenVINO GPU steady-state latency (< 500 ms), got {res2.InferenceMs:F1} ms");
        }

        // When bisenet_resnet_18 or bisenet_resnet_34 is present, the live video background (outer corners) stays bit-identical while the head+hair changes!
        bool hasParser = File.Exists(Path.Combine(dir, ModelManager.FaceParserFastModel + ".onnx"))
            || File.Exists(Path.Combine(dir, ModelManager.FaceParserModel + ".onnx"));
        if (hasParser)
        {
            var corner = new Rect(0, astronaut.Height - 64, 64, 64);
            using var bgDiff = new Mat();
            Cv2.Absdiff(new Mat(res.Frame.Image, corner), new Mat(astronaut, corner), bgDiff);
            Assert.Equal(0.0, Cv2.Sum(bgDiff).Val0);

            using var fullDiff = new Mat();
            Cv2.Absdiff(res.Frame.Image, astronaut, fullDiff);
            Assert.True(Cv2.Mean(fullDiff).Val0 > 3.0, "expected animated head+hair region to be composited onto live frame");
        }
        else
        {
            using var diffVsDrv = new Mat();
            Cv2.Absdiff(res.Frame.Image, astronaut, diffVsDrv);
            Assert.True(Cv2.Mean(diffVsDrv).Val0 > 20.0, "expected full source portrait output, not raw driving frame");
        }
    }
}
