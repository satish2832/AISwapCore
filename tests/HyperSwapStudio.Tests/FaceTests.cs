using System.Diagnostics;
using System.Numerics;
using HyperSwapStudio.AI;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.Tests;

public class FaceMathTests
{
    [Fact]
    public void Affine_OfTemplateOntoItself_IsIdentity()
    {
        var lm = FaceAligner.Arcface128.Select(p => p * 256).ToArray();
        var m = FaceAligner.EstimateAffine(lm, FaceAligner.Arcface128, 256);
        Assert.Equal(new double[] { 1, 0, 0, 0, 1, 0 }, m.Select(v => Math.Round(v, 6)).ToArray());
    }

    [Fact]
    public void Affine_RecoversKnownSimilarityTransform()
    {
        // landmarks = template rotated 20°, scaled x0.5, shifted; estimate must map them back onto the template
        double ang = 20 * Math.PI / 180, sc = 0.5;
        Vector2 Fwd(Vector2 p) { var q = p * 256; return new Vector2((float)(sc * (Math.Cos(ang) * q.X - Math.Sin(ang) * q.Y) + 100), (float)(sc * (Math.Sin(ang) * q.X + Math.Cos(ang) * q.Y) + 40)); }
        var lm = FaceAligner.Arcface128.Select(Fwd).ToArray();
        var m = FaceAligner.EstimateAffine(lm, FaceAligner.Arcface128, 256);
        for (int i = 0; i < 5; i++)
        {
            double x = m[0] * lm[i].X + m[1] * lm[i].Y + m[2], y = m[3] * lm[i].X + m[4] * lm[i].Y + m[5];
            Assert.Equal(FaceAligner.Arcface128[i].X * 256, x, 2); Assert.Equal(FaceAligner.Arcface128[i].Y * 256, y, 2);
        }
        var inv = FaceAligner.Invert(m);
        var id = new[] { m[0] * inv[0] + m[1] * inv[3], m[0] * inv[1] + m[1] * inv[4] };
        Assert.Equal(1, id[0], 6); Assert.Equal(0, id[1], 6);
    }

    [Fact]
    public void Affine_RejectsBadInput()
    {
        Assert.Throws<ArgumentException>(() => FaceAligner.EstimateAffine(new Vector2[3], FaceAligner.Arcface128, 256));
        Assert.Throws<ArgumentException>(() => FaceAligner.EstimateAffine(new Vector2[5], FaceAligner.Arcface128, 256)); // all points identical
    }

    [Fact]
    public void BoxMask_IsOneInCentre_ZeroAtEdges_AndInRange()
    {
        using var mask = FaceBlender.CreateBoxMask(256, 0.3f);
        Assert.Equal(1f, mask.At<float>(128, 128), 3);
        Assert.InRange(mask.At<float>(0, 128), 0f, 0.1f);   // feathered edge: ~0 after the Gaussian blur, as in the reference
        Assert.InRange(mask.At<float>(128, 0), 0f, 0.1f);
        Assert.InRange(mask.At<float>(40, 128), 0.3f, 1f);  // ramps up towards the centre
        Cv2.MinMaxLoc(mask, out double lo, out double hi);
        Assert.InRange(lo, 0, 0.1); Assert.InRange(hi, 0.999, 1.0001);
    }

    [Fact]
    public void PasteBack_IdentityAffine_BlendsCropIntoFrame_AndLeavesOutsideUntouched()
    {
        using var frame = new Mat(300, 300, MatType.CV_8UC3, Scalar.All(10));
        using var crop = new Mat(256, 256, MatType.CV_32FC3, Scalar.All(200));
        using var mask = new Mat(256, 256, MatType.CV_32FC1, Scalar.All(1));
        FaceBlender.PasteBack(frame, crop, mask, new double[] { 1, 0, 0, 0, 1, 0 });
        Assert.Equal(200, frame.At<Vec3b>(100, 100).Item0);
        Assert.Equal(10, frame.At<Vec3b>(280, 280).Item0);   // outside the 256x256 paste area
    }

    [Fact]
    public void PasteBack_FaceOutsideFrame_DoesNothingAndDoesNotThrow()
    {
        using var frame = new Mat(100, 100, MatType.CV_8UC3, Scalar.All(10));
        using var crop = new Mat(256, 256, MatType.CV_32FC3, Scalar.All(200));
        using var mask = new Mat(256, 256, MatType.CV_32FC1, Scalar.All(1));
        FaceBlender.PasteBack(frame, crop, mask, new double[] { 1, 0, -5000, 0, 1, -5000 });
        Assert.Equal(10, frame.At<Vec3b>(50, 50).Item0);
    }

    [Fact]
    public void PasteBack_PartiallyOffscreen_ClipsSafely()
    {
        using var frame = new Mat(100, 100, MatType.CV_8UC3, Scalar.All(10));
        using var crop = new Mat(256, 256, MatType.CV_32FC3, Scalar.All(200));
        using var mask = new Mat(256, 256, MatType.CV_32FC1, Scalar.All(1));
        FaceBlender.PasteBack(frame, crop, mask, new double[] { 1, 0, 200, 0, 1, 0 }); // crop spans x -200..56 in frame space
        Assert.Equal(200, frame.At<Vec3b>(50, 10).Item0);
        Assert.Equal(10, frame.At<Vec3b>(50, 90).Item0);
    }

    private static DetectedFace Det(float x, float y, float s = 100) => new(new FaceBox(x, y, x + s, y + s), 0.9f,
        FaceAligner.Arcface128.Select(p => new Vector2(x + p.X * s, y + p.Y * s)).ToArray());

    [Fact]
    public void Tracker_KeepsIdForSmallMotion_AssignsNewIdForNewFace_AndDropsLostTracks()
    {
        var t = new FaceTracker { MaxMissed = 2 };
        t.Update(new[] { Det(100, 100) });
        var id = t.Current.Single().Id;
        t.Update(new[] { Det(110, 104) });
        Assert.Equal(id, t.Current.Single().Id);
        t.Update(new[] { Det(110, 104), Det(400, 300) });
        Assert.Equal(2, t.Current.Count); Assert.Equal(2, t.Current.Select(c => c.Id).Distinct().Count());
        for (int i = 0; i < 4; i++) t.Update(Array.Empty<DetectedFace>());
        Assert.Empty(t.Current);
    }

    [Fact]
    public void Tracker_SmoothsJitter_ButFollowsBigJumpsImmediately()
    {
        var t = new FaceTracker { SmoothingAlpha = 0.5f };
        t.Update(new[] { Det(100, 100) });
        t.Update(new[] { Det(104, 100) });
        var x = t.Current.Single().Landmarks[0].X;
        Assert.InRange(x, Det(100, 100).Landmarks5[0].X + 0.5f, Det(104, 100).Landmarks5[0].X - 0.5f); // strictly between old and new
        t.Update(new[] { Det(150, 100) });
        Assert.Equal(Det(150, 100).Landmarks5[0].X, t.Current.Single().Landmarks[0].X, 2);
    }

    [Fact]
    public void Tracker_GracePeriod_HidesStaleTrackAfterOneMissedDetection()
    {
        var t = new FaceTracker();
        t.Update(new[] { Det(100, 100) });
        t.Update(Array.Empty<DetectedFace>()); Assert.Single(t.Current);   // grace
        t.Update(Array.Empty<DetectedFace>()); Assert.Empty(t.Current);    // gone from output
    }
}

public class RealModelIntegrationTests
{
    private static EngineConfig Config() => new("hyperswap_1a_256", 8, 2, new EngineOptions(0.5f, FaceSelectionMode.Largest, true, 1, 0.3f, 640, true), TestAssets.ModelDir());

    [RequiresModelsFact]
    public async Task Detector_FindsTheAstronautFace()
    {
        var mm = new ModelManager(TestAssets.ModelDir());
        await using var cpu = new CpuInferenceProvider(); await cpu.InitializeAsync();
        var det = new ScrfdFaceDetector(await cpu.LoadModelAsync(mm.PathOf("scrfd_2.5g"), new ModelLoadOptions(4)));
        using var img = Cv2.ImRead(TestAssets.Image("astronaut.png")!);
        var faces = det.Detect(img, 0.5f);
        var f = Assert.Single(faces);
        Assert.InRange(f.Box.Center.X, 190, 260); Assert.InRange(f.Box.Center.Y, 70, 160);   // face is upper-centre of the 512x512 portrait
        Assert.InRange(f.Box.Width, 60, 140);
        Assert.Equal(5, f.Landmarks5.Length);
        Assert.True(f.Landmarks5[0].X < f.Landmarks5[1].X, "left eye is left of right eye");
    }

    [RequiresModelsFact]
    public async Task Detector_FindsNothingInNoise()
    {
        var mm = new ModelManager(TestAssets.ModelDir());
        await using var cpu = new CpuInferenceProvider(); await cpu.InitializeAsync();
        var det = new ScrfdFaceDetector(await cpu.LoadModelAsync(mm.PathOf("scrfd_2.5g"), new ModelLoadOptions(4)));
        using var noise = new Mat(480, 640, MatType.CV_8UC3); Cv2.Randu(noise, Scalar.All(0), Scalar.All(255));
        Assert.Empty(det.Detect(noise, 0.5f));
    }

    [RequiresModelsFact]
    public async Task Swap_ActuallyTransfersIdentity_AndOnlyChangesTheFaceRegion()
    {
        var mm = new ModelManager(TestAssets.ModelDir());
        await using var cpu = new CpuInferenceProvider(); await cpu.InitializeAsync();
        await using var engine = new HyperSwapEngine();
        await engine.InitializeAsync(cpu, Config());
        using var source = Cv2.ImRead(TestAssets.Image("lena.jpg")!);
        using var target = Cv2.ImRead(TestAssets.Image("astronaut.png")!);
        await engine.LoadSourceFaceAsync(source);
        Assert.True(engine.GetEngineStatus().SourceLoaded);

        using var input = new VideoFrame(target.Clone(), 1, Stopwatch.GetTimestamp());
        using var output = await engine.ProcessFrameAsync(input);
        Assert.Equal(target.Size(), output.Image.Size());

        // 1) The input frame is not modified.
        using (var diffIn = new Mat()) { Cv2.Absdiff(input.Image, target, diffIn); Assert.Equal(0, Cv2.CountNonZero(diffIn.CvtColor(ColorConversionCodes.BGR2GRAY))); }
        // 2) Far from the face (bottom-left corner, helmet area) nothing changed; inside the face something did.
        using var diff = new Mat(); Cv2.Absdiff(output.Image, target, diff);
        using var gray = diff.CvtColor(ColorConversionCodes.BGR2GRAY);
        Assert.Equal(0, Cv2.CountNonZero(new Mat(gray, new Rect(0, 300, 512, 212))));
        Assert.True(Cv2.Mean(new Mat(gray, new Rect(190, 90, 70, 70))).Val0 > 5, "face region should visibly change");

        // 3) Identity moved: the swapped face is closer to the SOURCE identity than to the original target identity.
        var detModel = await cpu.LoadModelAsync(mm.PathOf("scrfd_2.5g"), new ModelLoadOptions(4));
        var det = new ScrfdFaceDetector(detModel);
        var emb = new ArcFaceEmbedder(await cpu.LoadModelAsync(mm.PathOf("arcface_w600k_r50"), new ModelLoadOptions(4)));
        float[] E(Mat m) { var f = det.Detect(m, 0.4f).OrderByDescending(x => x.Box.Area).First(); return emb.Embed(m, f.Landmarks5); }
        static float Cos(float[] a, float[] b) => a.Zip(b, (x, y) => x * y).Sum();
        var eSrc = E(source); var eTgt = E(target); var eOut = E(output.Image);
        float toSource = Cos(eOut, eSrc), toTarget = Cos(eOut, eTgt);
        Assert.True(toSource > toTarget + 0.15f, $"identity did not move: sim(out,source)={toSource:F2} sim(out,target)={toTarget:F2}");
    }

    [RequiresModelsFact]
    public async Task Engine_Errors_AreClear()
    {
        await using var cpu = new CpuInferenceProvider(); await cpu.InitializeAsync();
        await using var engine = new HyperSwapEngine();
        await engine.InitializeAsync(cpu, Config());
        using var frame = new VideoFrame(new Mat(240, 320, MatType.CV_8UC3, Scalar.All(0)), 1, 0);
        var ex = await Assert.ThrowsAnyAsync<Exception>(() => engine.ProcessFrameAsync(frame));
        Assert.Contains("source face", ex.Message, StringComparison.OrdinalIgnoreCase);
        using var noFace = new Mat(240, 320, MatType.CV_8UC3, Scalar.All(0));
        await Assert.ThrowsAsync<HyperSwapStudio.Core.Exceptions.FaceNotFoundException>(() => engine.LoadSourceFaceAsync(noFace));
    }

    [Fact]
    public async Task Engine_MissingModels_FailWithSetupHint()
    {
        using var t = new TempDir();
        await using var cpu = new CpuInferenceProvider(); await cpu.InitializeAsync();
        await using var engine = new HyperSwapEngine();
        var ex = await Assert.ThrowsAsync<HyperSwapStudio.Core.Exceptions.ModelMissingException>(() => engine.InitializeAsync(cpu, new EngineConfig("hyperswap_1a_256", 2, 1, Config().Options, t.Path)));
        Assert.Contains("MODEL_SETUP", ex.Message);
        Assert.Equal(EngineState.Faulted, engine.GetEngineStatus().State);
    }
}

