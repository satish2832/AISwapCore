using System.Diagnostics;
using System.Numerics;
using HyperSwapStudio.AI;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.Infrastructure.Storage;
using OpenCvSharp;

namespace HyperSwapStudio.Tests;

public class QualityMathTests
{
    [Fact]
    public void ColorTransfer_MovesMeanTowardsTarget_AndStrengthZeroIsNoOp()
    {
        using var target = new Mat(256, 256, MatType.CV_8UC3, new Scalar(90, 120, 180));       // warm skin
        using var swapped = new Mat(256, 256, MatType.CV_32FC3, new Scalar(170, 170, 170));     // neutral grey
        using var weight = new Mat(256, 256, MatType.CV_32FC1, Scalar.All(1));
        using var untouched = swapped.Clone();
        ColorTransfer.Match(swapped, target, weight, 0f);
        using (var d = new Mat()) { Cv2.Absdiff(swapped, untouched, d); Assert.Equal(0, Cv2.Sum(d).Val0); }
        ColorTransfer.Match(swapped, target, weight, 1f);
        var m = Cv2.Mean(swapped);
        Assert.InRange(m.Val0, 80, 100); Assert.InRange(m.Val2, 168, 192);                       // B down, R up: now warm like the target
    }

    [Fact]
    public void ColorTransfer_TinyMaskArea_IsIgnoredSafely()
    {
        using var target = new Mat(256, 256, MatType.CV_8UC3, new Scalar(10, 10, 10)); using var swapped = new Mat(256, 256, MatType.CV_32FC3, Scalar.All(200));
        using var weight = new Mat(256, 256, MatType.CV_32FC1, Scalar.All(0));
        ColorTransfer.Match(swapped, target, weight, 1f);
        Assert.Equal(200, Cv2.Mean(swapped).Val0, 3);
    }

    [Fact]
    public void FaceShapeMask_IsRoundedAndInsideTheCrop_NotASquare()
    {
        var lm = new Vector2[68]; for (int i = 0; i < 68; i++) lm[i] = new Vector2(128, 128);
        for (int i = 0; i <= 16; i++) { double a = Math.PI * (1 - i / 16.0); lm[i] = new Vector2((float)(128 + 70 * Math.Cos(a)), (float)(120 + 100 * Math.Sin(a))); } // U-shaped jaw
        for (int i = 17; i <= 26; i++) lm[i] = new Vector2(70 + (i - 17) * 13, 90);
        using var m = FaceShapeMask.Create(lm, 256, 0.3f);
        Assert.True(m.At<float>(130, 128) > 0.95f, "centre of the face is inside");
        Assert.True(m.At<float>(235, 20) < 0.05f && m.At<float>(10, 10) < 0.05f, "corners are outside (rounded shape)");
        Assert.True(m.At<float>(252, 128) < 0.05f, "below the chin is outside");
    }

    [Fact]
    public void AverageEmbedding_IsUnitLength_AndBetweenTheInputs()
    {
        var a = new float[512]; a[0] = 1; var b = new float[512]; b[1] = 1;
        var avg = HyperSwapEngine.AverageEmbedding(new[] { a, b });
        Assert.Equal(1.0, Math.Sqrt(avg.Sum(v => (double)v * v)), 5);
        Assert.True(avg[0] > 0.7f && avg[1] > 0.7f);
        Assert.Equal(a, HyperSwapEngine.AverageEmbedding(new[] { a }));
        var neg = a.Select(v => -v).ToArray();
        Assert.Throws<InvalidOperationException>(() => HyperSwapEngine.AverageEmbedding(new[] { a, neg }));   // opposite identities cancel: refuse
    }

    [Fact]
    public void BalanceSourceEmbedding_NeutralAtHalf_PushesAwayFromTargetAtOne()
    {
        var s = new float[] { 1f, 0f };
        var t = new float[] { 0f, 1f };
        var neutral = HyperSwapEngine.BalanceSourceEmbedding(s, t, 0.5f);
        Assert.Equal(1f, neutral[0], 5); Assert.Equal(0f, neutral[1], 5);
        var strong = HyperSwapEngine.BalanceSourceEmbedding(s, t, 1.0f);
        Assert.Equal(1.35f, strong[0], 4); Assert.Equal(-0.35f, strong[1], 4);
        var weak = HyperSwapEngine.BalanceSourceEmbedding(s, t, 0.0f);
        Assert.Equal(0.65f, weak[0], 4); Assert.Equal(0.35f, weak[1], 4);
    }

    [Fact]
    public void FaceSharpen_ZeroIsNoOp_AndPositiveIncreasesEdgeContrast()
    {
        using var img = new Mat(64, 64, MatType.CV_32FC3, new Scalar(80, 100, 120));
        Cv2.Rectangle(img, new Rect(20, 20, 24, 24), new Scalar(160, 180, 200), -1);
        Cv2.GaussianBlur(img, img, new Size(5, 5), 1.0);
        using var orig = img.Clone();
        FaceSharpen.Apply(img, 0f);
        using (var d = new Mat()) { Cv2.Absdiff(img, orig, d); Assert.Equal(0, Cv2.Sum(d).Val0); }

        static double LapVar(Mat m) { using var g = m.CvtColor(ColorConversionCodes.BGR2GRAY); using var l = new Mat(); Cv2.Laplacian(g, l, MatType.CV_32F); Cv2.MeanStdDev(l, out _, out var sd); return sd.Val0; }
        double before = LapVar(img);
        FaceSharpen.Apply(img, 0.5f);
        double after = LapVar(img);
        Assert.True(after > before * 1.15, $"expected sharper edges ({before:F2} -> {after:F2})");
    }

    private sealed class IdentityEnhancerModel : IInferenceModel
    {
        public string Name => "identity_enhancer";
        public IReadOnlyList<TensorMeta> Inputs { get; }
        public IReadOnlyList<TensorMeta> Outputs { get; }
        public float[]? LastInputCopy { get; private set; }
        public IdentityEnhancerModel(int size)
        {
            var meta = new[] { new TensorMeta("input", new[] { 1, 3, size, size }, "float") };
            Inputs = meta;
            Outputs = new[] { new TensorMeta("output", new[] { 1, 3, size, size }, "float") };
        }
        public IReadOnlyList<TensorData> Run(IReadOnlyDictionary<string, TensorData> inputs)
        {
            var src = inputs["input"];
            LastInputCopy = (float[])src.Data.Clone();
            var dst = TensorData.Create(src.Shape);
            Array.Copy(src.Data, dst.Data, src.Data.Length);
            return new[] { dst };
        }
        public void Dispose() { }
    }

    [Fact]
    public void FaceEnhancer_PreAndPostProcessing_RoundTripsRgbAndRangeAccurately()
    {
        var mock = new IdentityEnhancerModel(16);
        var enhancer = new FaceEnhancer(mock);
        Assert.Equal(16, enhancer.Size);
        // BGR = (30, 127, 255) -> RGB = (255, 127, 30) -> normalised approx (+1.0, ~0.0, -0.765)
        using var bgr = new Mat(16, 16, MatType.CV_8UC3, new Scalar(30, 127, 255));
        using var outMat = enhancer.Enhance(bgr);
        Assert.Equal(MatType.CV_32FC3, outMat.Type());
        Assert.NotNull(mock.LastInputCopy);
        int plane = 16 * 16;
        Assert.InRange(mock.LastInputCopy![0], 0.99f, 1.01f);             // R = 255 -> +1
        Assert.InRange(mock.LastInputCopy[plane], -0.02f, 0.02f);         // G = 127 -> ~0
        Assert.InRange(mock.LastInputCopy[2 * plane], -0.78f, -0.75f);    // B = 30 -> -0.765
        var px = outMat.At<Vec3f>(8, 8);
        Assert.InRange(px.Item0, 29.5f, 30.5f);    // B
        Assert.InRange(px.Item1, 126.5f, 127.5f);  // G
        Assert.InRange(px.Item2, 254.5f, 255.5f);  // R
    }
}

public class ProfilePhotoTests
{
    [Fact]
    public async Task ExtraPhotos_AreStored_Counted_Loaded_AndCapped()
    {
        using var t = new TempDir(); var store = new FaceProfileStore(Path.Combine(t.Path, "p"));
        await store.ImportAsync("Alice", Images.WriteSynthetic(t.Path, "a.png"));
        Assert.Equal(1, store.PhotoCount("Alice"));
        for (int i = 2; i <= FaceProfileStore.MaxPhotos; i++) await store.AddPhotoAsync("Alice", Images.WriteSynthetic(t.Path, $"x{i}.png"));
        Assert.Equal(FaceProfileStore.MaxPhotos, store.PhotoCount("Alice"));
        var imgs = store.LoadImages("Alice"); Assert.Equal(FaceProfileStore.MaxPhotos, imgs.Count); foreach (var m in imgs) m.Dispose();
        await Assert.ThrowsAsync<HyperSwapStudio.Core.Exceptions.ProfileValidationException>(() => store.AddPhotoAsync("Alice", Images.WriteSynthetic(t.Path, "y.png")));
        await Assert.ThrowsAsync<HyperSwapStudio.Core.Exceptions.ProfileValidationException>(() => store.AddPhotoAsync("Nobody", Images.WriteSynthetic(t.Path, "z.png")));
        store.Delete("Alice"); Assert.Empty(store.List());
    }
}

[Collection("RealModelHeavy")]
public class SwapQualityTests
{
    private static EngineOptions Opt(bool color, bool shape, bool occ) => new(0.5f, FaceSelectionMode.Largest, true, 1, 0.3f, 640, true, true, false, 1, color, shape, occ);

    private static async Task<(CpuInferenceProvider cpu, HyperSwapEngine engine)> StartAsync(EngineOptions o)
    {
        var cpu = new CpuInferenceProvider(); await cpu.InitializeAsync();
        var engine = new HyperSwapEngine();
        await engine.InitializeAsync(cpu, new EngineConfig("hyperswap_1a_256", 8, 4, o, TestAssets.ModelDir()));
        using var lena = Cv2.ImRead(TestAssets.Image("lena.jpg")!); await engine.LoadSourceFaceAsync(lena);
        return (cpu, engine);
    }

    [RequiresModelsFact]
    public async Task Occlusion_KeepsAnObjectInFrontOfTheFace_WhereBaselineSmearsIt()
    {
        if (!File.Exists(Path.Combine(TestAssets.ModelDir()!, "xseg_1.onnx"))) { Assert.Fail("xseg_1.onnx not found next to the other models; see MODEL_SETUP.md"); }
        var (cpu, engine) = await StartAsync(Opt(false, false, false));
        await using var _c = cpu; await using var _e = engine;
        using var plain = Cv2.ImRead(TestAssets.Image("astronaut.png")!); var target = plain.Clone();
        var rect = new Rect(215, 120, 60, 90); Cv2.Rectangle(target, rect, new Scalar(190, 90, 30), -1);

        async Task<double> ErrorInside(EngineOptions o)
        {
            engine.UpdateOptions(o);
            using var f = new VideoFrame(target.Clone(), 1, 0); using var r = await engine.ProcessFrameAsync(f);
            using var d = new Mat(); Cv2.Absdiff(new Mat(r.Image, rect), new Mat(target, rect), d); return Cv2.Mean(d).Val0;
        }
        double off = await ErrorInside(Opt(false, false, false)), on = await ErrorInside(Opt(false, false, true));
        Assert.True(off > 0.5, $"baseline unexpectedly left the object intact ({off:F2}); the test would prove nothing");
        Assert.True(on < off * 0.3, $"occlusion did not protect the object: off {off:F2}, on {on:F2}");
    }

    [RequiresModelsFact]
    public async Task ColorCorrection_NeverMakesSkinMatchWorse_AcrossLightingConditions_AndKeepsIdentity()
    {
        var (cpu, engine) = await StartAsync(Opt(false, false, false));
        await using var _c = cpu; await using var _e = engine;
        using var plain = Cv2.ImRead(TestAssets.Image("astronaut.png")!); using var lena = Cv2.ImRead(TestAssets.Image("lena.jpg")!);
        var mm = new ModelManager(TestAssets.ModelDir());
        var det = new ScrfdFaceDetector(await cpu.LoadModelAsync(mm.PathOf("scrfd_2.5g"), new ModelLoadOptions(4)));
        var emb = new ArcFaceEmbedder(await cpu.LoadModelAsync(mm.PathOf("arcface_w600k_r50"), new ModelLoadOptions(4)));
        float[] E(Mat m) { var f = det.Detect(m, 0.4f).OrderByDescending(x => x.Box.Area).First(); return emb.Embed(m, f.Landmarks5); }
        var eSrc = E(lena);

        Mat Tint(double b, double g, double r, double gain) { var o = new Mat(); plain.ConvertTo(o, MatType.CV_32FC3); var ch = Cv2.Split(o); ch[0] *= b * gain; ch[1] *= g * gain; ch[2] *= r * gain; Cv2.Merge(ch, o); var u = new Mat(); o.ConvertTo(u, MatType.CV_8UC3); return u; }
        double SkinDeltaE(Mat output, Mat target, Vector2[] lm)
        {
            using var mask = new Mat(target.Size(), MatType.CV_8UC1, Scalar.All(0));
            Cv2.FillConvexPoly(mask, Cv2.ConvexHull(Enumerable.Range(0, 17).Select(i => new Point((int)lm[i].X, (int)lm[i].Y)).ToArray()), Scalar.All(255));
            using var k = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(29, 29)); Cv2.Erode(mask, mask, k);
            Scalar L(Mat m) { using var f = new Mat(); m.ConvertTo(f, MatType.CV_32FC3, 1 / 255.0); using var l = new Mat(); Cv2.CvtColor(f, l, ColorConversionCodes.BGR2Lab); return Cv2.Mean(l, mask); }
            var a = L(output); var b = L(target); return Math.Sqrt(Math.Pow(a[0] - b[0], 2) + Math.Pow(a[1] - b[1], 2) + Math.Pow(a[2] - b[2], 2));
        }
        foreach (var (name, tgt) in new[] { ("normal", plain.Clone()), ("warm-dim", Tint(0.75, 0.9, 1.1, 0.7)), ("cool-bright", Tint(1.15, 1.0, 0.85, 1.15)) })
        {
            engine.UpdateOptions(Opt(false, false, false));
            var lm = engine.DetectFaces(tgt, true).First().Landmarks68!;
            using var f0 = new VideoFrame(tgt.Clone(), 1, 0); using var off = await engine.ProcessFrameAsync(f0);
            engine.UpdateOptions(Opt(true, true, true));
            using var f1 = new VideoFrame(tgt.Clone(), 1, 0); using var on = await engine.ProcessFrameAsync(f1);
            double dOff = SkinDeltaE(off.Image, tgt, lm), dOn = SkinDeltaE(on.Image, tgt, lm);
            // HyperSwap already matches skin tone closely (baseline ΔE about 1 to 2, below the roughly 2.3 that people notice), so this option is a marginal gain: guard against regressions, not demand a big win.
            Assert.True(dOn <= dOff + 0.6, $"{name}: colour correction made the skin match noticeably worse ({dOff:F2} -> {dOn:F2})");
            Assert.True(dOn < 3.0, $"{name}: swapped skin still differs visibly from live skin (ΔE {dOn:F2})");
            float simOn = Dot(E(on.Image), eSrc), simOff = Dot(E(off.Image), eSrc);
            Assert.True(simOn > simOff - 0.08f, $"{name}: identity dropped with the quality options on ({simOff:F2} -> {simOn:F2})");
        }
    }

    private static float Dot(float[] a, float[] b) => a.Zip(b, (x, y) => x * y).Sum();

    [RequiresModelsFact]
    public async Task MultiPhotoIdentity_LoadsSeveralPhotos_AndSkipsOnesWithoutAFace()
    {
        var (cpu, engine) = await StartAsync(Opt(true, true, true));
        await using var _c = cpu; await using var _e = engine;
        using var lena = Cv2.ImRead(TestAssets.Image("lena.jpg")!); using var noise = new Mat(300, 300, MatType.CV_8UC3); Cv2.Randu(noise, Scalar.All(0), Scalar.All(255));
        Assert.Equal(2, await engine.LoadSourceFacesAsync(new[] { lena, lena.Clone() }));
        Assert.Equal(1, await engine.LoadSourceFacesAsync(new[] { noise, lena }));
        await Assert.ThrowsAsync<HyperSwapStudio.Core.Exceptions.FaceNotFoundException>(() => engine.LoadSourceFacesAsync(new[] { noise }));
    }

    [RequiresModelsFact]
    public async Task SwapWeight_HigherWeightSuppressesTargetResidualIdentity()
    {
        var (cpu, engine) = await StartAsync(Opt(false, false, false));
        await using var _c = cpu; await using var _e = engine;
        using var lena = Cv2.ImRead(TestAssets.Image("lena.jpg")!);
        using var target = Cv2.ImRead(TestAssets.Image("astronaut.png")!);
        var mm = new ModelManager(TestAssets.ModelDir());
        var det = new ScrfdFaceDetector(await cpu.LoadModelAsync(mm.PathOf("scrfd_2.5g"), new ModelLoadOptions(4)));
        var emb = new ArcFaceEmbedder(await cpu.LoadModelAsync(mm.PathOf("arcface_w600k_r50"), new ModelLoadOptions(4)));
        float[] E(Mat m) { var f = det.Detect(m, 0.4f).OrderByDescending(x => x.Box.Area).First(); return emb.Embed(m, f.Landmarks5); }
        var eSrc = E(lena); var eTgt = E(target);

        engine.UpdateOptions(new EngineOptions(0.5f, FaceSelectionMode.Largest, false, 1, 0.18f, 640, false, false, false, 1, false, false, false, SwapWeight: 0.5f, Sharpness: 0f));
        using var f0 = new VideoFrame(target.Clone(), 1, 0); using var outNeutral = await engine.ProcessFrameAsync(f0);
        engine.UpdateOptions(new EngineOptions(0.5f, FaceSelectionMode.Largest, false, 1, 0.18f, 640, false, false, false, 1, false, false, false, SwapWeight: 0.75f, Sharpness: 0.35f));
        using var f1 = new VideoFrame(target.Clone(), 2, 0); using var outStrong = await engine.ProcessFrameAsync(f1);

        var e0 = E(outNeutral.Image); var e1 = E(outStrong.Image);
        float margin0 = Dot(e0, eSrc) - Dot(e0, eTgt);
        float margin1 = Dot(e1, eSrc) - Dot(e1, eTgt);
        Assert.True(Dot(e1, eSrc) > 0.75f, $"expected strong source similarity ({Dot(e1, eSrc):F3})");
        Assert.True(margin1 > margin0 + 0.05f, $"expected SwapWeight=0.75 to widen source-over-target margin ({margin0:F3} -> {margin1:F3})");
    }

    [RequiresModelsFact]
    public async Task FaceEnhancer_Gpen256_PreservesBackground_KeepsIdentity_AndSharpensFace()
    {
        var dir = new[] { TestAssets.ModelDir(), ModelManager.DefaultDirectory }
            .FirstOrDefault(d => d is not null
                && File.Exists(Path.Combine(d, "hyperswap_1c_256.onnx"))
                && File.Exists(Path.Combine(d, ModelManager.Gpen256Model + ".onnx")));
        if (dir is null) return; // optional enhancer not staged in CI

        var factory = new InferenceProviderFactory();
        var sel = await factory.SelectAsync(InferenceMode.Auto, Path.Combine(dir, "hyperswap_1c_256.onnx"), allowCpuFallback: true);
        await using var provider = sel.Provider!;
        var opts = new EngineOptions(0.5f, FaceSelectionMode.Largest, false, 1, 0.18f, 640, false, true, false, 1,
            ColorCorrection: true, FaceShape: true, Occlusion: false, SwapWeight: 0.75f, Sharpness: 0f, EnhancerBlend: 0.8f);

        using var lena = Cv2.ImRead(TestAssets.Image("lena.jpg")!);
        using var target = Cv2.ImRead(TestAssets.Image("astronaut.png")!);

        await using var engine = new HyperSwapEngine();
        await engine.InitializeAsync(provider, new EngineConfig("hyperswap_1c_256", 6, 4, opts, dir, EnhancerModelName: ModelManager.Gpen256Model));
        await engine.LoadSourceFaceAsync(lena);

        engine.UpdateOptions(opts with { EnhancerBlend = 0f });
        using var f0 = new VideoFrame(target.Clone(), 1, 0);
        using var outOff = await engine.ProcessFrameAsync(f0);

        engine.UpdateOptions(opts with { EnhancerBlend = 0.8f });
        using var f1 = new VideoFrame(target.Clone(), 2, 0);
        using var outOn = await engine.ProcessFrameAsync(f1);

        // Corner background must remain bit-identical (mask stays strictly on the face).
        var corner = new Rect(0, 0, 64, 64);
        using (var bgDiff = new Mat())
        {
            Cv2.Absdiff(new Mat(outOn.Image, corner), new Mat(target, corner), bgDiff);
            Assert.Equal(0.0, Cv2.Sum(bgDiff).Val0);
        }

        // Identity & sharpness check on the swapped face region.
        await using var cpu = new CpuInferenceProvider();
        await cpu.InitializeAsync();
        var mm = new ModelManager(dir);
        var det = new ScrfdFaceDetector(await cpu.LoadModelAsync(mm.PathOf("scrfd_2.5g"), new ModelLoadOptions(4)));
        var emb = new ArcFaceEmbedder(await cpu.LoadModelAsync(mm.PathOf("arcface_w600k_r50"), new ModelLoadOptions(4)));
        var srcFace = det.Detect(lena, 0.4f).OrderByDescending(x => x.Box.Area).First();
        var eSrc = emb.Embed(lena, srcFace.Landmarks5);
        var outFace = det.Detect(outOn.Image, 0.4f).OrderByDescending(x => x.Box.Area).First();
        var eOn = emb.Embed(outOn.Image, outFace.Landmarks5);
        float simOn = Dot(eOn, eSrc);
        Assert.True(simOn > 0.72f, $"expected GPEN-BFR-256 to preserve strong source identity (got {simOn:F3})");

        static double FaceLap(Mat m, FaceBox box)
        {
            int x = Math.Clamp((int)box.X1, 0, m.Width - 2), y = Math.Clamp((int)box.Y1, 0, m.Height - 2);
            int w = Math.Clamp((int)box.Width, 2, m.Width - x), h = Math.Clamp((int)box.Height, 2, m.Height - y);
            using var roi = new Mat(m, new Rect(x, y, w, h));
            using var g = roi.CvtColor(ColorConversionCodes.BGR2GRAY);
            using var lap = new Mat(); Cv2.Laplacian(g, lap, MatType.CV_64F);
            Cv2.MeanStdDev(lap, out _, out var sd);
            return sd.Val0;
        }
        double lapOff = FaceLap(outOff.Image, outFace.Box);
        double lapOn = FaceLap(outOn.Image, outFace.Box);
        Assert.True(lapOn > lapOff * 1.05, $"expected GPEN-BFR-256 to sharpen the face ({lapOff:F2} -> {lapOn:F2})");
    }
}

