using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using HyperSwapStudio.AI;
using HyperSwapStudio.AI.Faces;
using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

// Isolated Phase 2 validation harness: compares AlphaFace (exported ONNX) vs HyperSwap 1A/1B/1C
// on identical images, saves all 5 required diagnostic outputs, and measures CPU + DirectML latency.

string repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", ".."));
if (!Directory.Exists(Path.Combine(repoRoot, "research")))
    repoRoot = @"C:\My-Files\My_Apps\AISwapCore";

string alphaDir = Path.Combine(repoRoot, "research", "alphaface_models");
string hyperDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperSwapStudio", "Models");
string imgDir = Path.Combine(repoRoot, "research", "images");
string outDir = Path.Combine(repoRoot, "research", "alphaface_validation");
Directory.CreateDirectory(outDir);

string alphaOnnx = Path.Combine(alphaDir, "alphaface_256.onnx");
string empPath = Path.Combine(alphaDir, "emp.npy");

// FFHQ 512 template from FaceFusion face_helper.py (normalised 0..1)
Vector2[] FfhqTemplate =
{
    new(0.37691676f, 0.46864664f), new(0.62285697f, 0.46912813f), new(0.50123859f, 0.61331904f),
    new(0.39308822f, 0.72541100f), new(0.61150205f, 0.72490465f),
};

static float[] LoadNpyFloat32Matrix(string path)
{
    var bytes = File.ReadAllBytes(path);
    // NumPy .npy v1.0 header: magic(6) + version(2) + headerLen(uint16) + ascii header
    int headerLen = BitConverter.ToUInt16(bytes, 8);
    int dataOffset = 10 + headerLen;
    int count = (bytes.Length - dataOffset) / 4;
    var arr = new float[count];
    Buffer.BlockCopy(bytes, dataOffset, arr, 0, count * 4);
    return arr;
}

static float[] ApplyEmpAndNormalize(float[] emb512, float[] emp512x512)
{
    var outVec = new double[512];
    for (int i = 0; i < 512; i++)
    {
        double e = emb512[i];
        int row = i * 512;
        for (int j = 0; j < 512; j++) outVec[j] += e * emp512x512[row + j];
    }
    double norm = Math.Sqrt(outVec.Sum(v => v * v));
    return outVec.Select(v => (float)(v / Math.Max(norm, 1e-9))).ToArray();
}

static float Dot(float[] a, float[] b) => a.Zip(b, (x, y) => x * y).Sum();

static unsafe (Mat swappedFinal, Mat alignedCrop, Mat rawOut8, double inferMs) RunAlphaFace(
    IInferenceModel model, ScrfdFaceDetector det, float[] sourceEmpEmb, Mat targetBgr, Vector2[] template)
{
    const int size = 256;
    var face = det.Detect(targetBgr, 0.4f).OrderByDescending(f => f.Box.Area).First();
    var affine = FaceAligner.EstimateAffine(face.Landmarks5, template, size);
    var crop = FaceAligner.WarpCrop(targetBgr, affine, size);

    // AlphaFace expects RGB in [0.0, 1.0], NCHW
    var tTarget = TensorData.Create(1, 3, size, size);
    int plane = size * size;
    byte* p0 = (byte*)crop.Data.ToPointer(); long step = crop.Step();
    for (int y = 0; y < size; y++)
    {
        byte* row = p0 + y * step;
        for (int x = 0; x < size; x++)
        {
            int i = y * size + x; byte* p = row + x * 3;
            tTarget.Data[i] = p[2] / 255f;             // R
            tTarget.Data[plane + i] = p[1] / 255f;     // G
            tTarget.Data[2 * plane + i] = p[0] / 255f; // B
        }
    }
    var tSource = TensorData.Create(1, 512);
    Array.Copy(sourceEmpEmb, tSource.Data, 512);

    var sw = Stopwatch.StartNew();
    var outs = model.Run(new Dictionary<string, TensorData> { ["target"] = tTarget, ["source"] = tSource });
    double ms = sw.Elapsed.TotalMilliseconds;

    // AlphaFace outputs RGB in [0.0, 1.0], NCHW
    var o = outs[0].Data;
    using var out32 = new Mat(size, size, MatType.CV_32FC3);
    float* dst = (float*)out32.Data.ToPointer();
    for (int i = 0; i < plane; i++)
    {
        dst[i * 3 + 0] = Math.Clamp(o[2 * plane + i], 0f, 1f) * 255f; // B
        dst[i * 3 + 1] = Math.Clamp(o[plane + i], 0f, 1f) * 255f;     // G
        dst[i * 3 + 2] = Math.Clamp(o[i], 0f, 1f) * 255f;             // R
    }
    var rawOut8 = new Mat();
    out32.ConvertTo(rawOut8, MatType.CV_8UC3);

    var finalImg = targetBgr.Clone();
    using var mask = FaceBlender.CreateBoxMask(size, 0.18f);
    FaceBlender.PasteBack(finalImg, out32, mask, affine);
    return (finalImg, crop, rawOut8, ms);
}

var emp = LoadNpyFloat32Matrix(empPath);
Console.WriteLine($"Loaded emp.npy: {emp.Length} floats (512x512={emp.Length == 512 * 512})");

await using var cpu = new CpuInferenceProvider();
await cpu.InitializeAsync();
var mm = new ModelManager(hyperDir);
var det = new ScrfdFaceDetector(await cpu.LoadModelAsync(mm.PathOf("scrfd_2.5g"), new ModelLoadOptions(4)));
var emb = new ArcFaceEmbedder(await cpu.LoadModelAsync(mm.PathOf("arcface_w600k_r50"), new ModelLoadOptions(4)));
float[] Embed(Mat m) { var f = det.Detect(m, 0.4f).OrderByDescending(x => x.Box.Area).First(); return emb.Embed(m, f.Landmarks5); }

using var lena = Cv2.ImRead(Path.Combine(imgDir, "lena.jpg"));
using var astro = Cv2.ImRead(Path.Combine(imgDir, "astronaut.png"));
using var messi = Cv2.ImRead(Path.Combine(imgDir, "messi5.jpg"));

var eLena = Embed(lena);
var eLenaEmp = ApplyEmpAndNormalize(eLena, emp);
var eAstro = Embed(astro);
var eMessi = Embed(messi);

Console.WriteLine("\n=== Loading AlphaFace ONNX on CPU (6 P-core threads) ===");
var swLoad = Stopwatch.StartNew();
var alphaCpu = await cpu.LoadModelAsync(alphaOnnx, new ModelLoadOptions(6, true, CoreClass.Performance));
Console.WriteLine($"AlphaFace CPU load: {swLoad.Elapsed.TotalMilliseconds:F0} ms");

// Warmup + benchmark on CPU
var (afAstro128, aligned128, raw128, msCpu1) = RunAlphaFace(alphaCpu, det, eLenaEmp, astro, FaceAligner.Arcface128);
var (afAstroFfhq, alignedFfhq, rawFfhq, msCpu2) = RunAlphaFace(alphaCpu, det, eLenaEmp, astro, FfhqTemplate);
var (afMessi128, _, _, msCpu3) = RunAlphaFace(alphaCpu, det, eLenaEmp, messi, FaceAligner.Arcface128);
var (afMessiFfhq, _, _, msCpu4) = RunAlphaFace(alphaCpu, det, eLenaEmp, messi, FfhqTemplate);

Console.WriteLine($"AlphaFace CPU latency: {msCpu1:F0} ms, {msCpu2:F0} ms, {msCpu3:F0} ms, {msCpu4:F0} ms (avg {(msCpu1+msCpu2+msCpu3+msCpu4)/4:F0} ms => {4000/(msCpu1+msCpu2+msCpu3+msCpu4):F2} FPS)");

// Measure DirectML GPU latency if available
double dmlAvgMs = -1;
await using var dml = new DirectMlInferenceProvider();
var dmlInfo = await dml.InitializeAsync();
if (dmlInfo.IsAvailable)
{
    Console.WriteLine("\n=== Loading AlphaFace ONNX on DirectML GPU ===");
    var swDml = Stopwatch.StartNew();
    var alphaDml = await dml.LoadModelAsync(alphaOnnx, new ModelLoadOptions());
    Console.WriteLine($"AlphaFace DirectML load: {swDml.Elapsed.TotalMilliseconds:F0} ms");
    var (dmlWarm, cW, rW, wMs) = RunAlphaFace(alphaDml, det, eLenaEmp, astro, FaceAligner.Arcface128);
    dmlWarm.Dispose(); cW.Dispose(); rW.Dispose();
    var times = new List<double>();
    Mat? dmlSample = null;
    for (int i = 0; i < 5; i++)
    {
        var (res, c, r, t) = RunAlphaFace(alphaDml, det, eLenaEmp, astro, FaceAligner.Arcface128);
        times.Add(t);
        if (i == 0) dmlSample = res; else res.Dispose();
        c.Dispose(); r.Dispose();
    }
    dmlAvgMs = times.Average();
    using var dmlDiff = new Mat(); Cv2.Absdiff(afAstro128, dmlSample!, dmlDiff);
    Console.WriteLine($"AlphaFace DirectML latency: mean={dmlAvgMs:F1} ms (min={times.Min():F1} ms => {1000.0 / dmlAvgMs:F2} FPS) | CPU vs DML mean pixel diff={Cv2.Mean(dmlDiff).Val0:F3}");
    dmlSample!.Dispose();
}

// Save all 5 required diagnostic images (using better-scoring template between arcface_128 and ffhq_512)
float sim128 = Dot(Embed(afAstro128), eLena), simFfhq = Dot(Embed(afAstroFfhq), eLena);
bool useFfhq = simFfhq > sim128;
Cv2.ImWrite(Path.Combine(outDir, "01_source.png"), lena);
Cv2.ImWrite(Path.Combine(outDir, "02_target.png"), astro);
Cv2.ImWrite(Path.Combine(outDir, "03_aligned_target.png"), useFfhq ? alignedFfhq : aligned128);
Cv2.ImWrite(Path.Combine(outDir, "04_raw_alphaface_output.png"), useFfhq ? rawFfhq : raw128);
Cv2.ImWrite(Path.Combine(outDir, "05_final_swapped_output.png"), useFfhq ? afAstroFfhq : afAstro128);

Console.WriteLine("\n=== Identity Similarity Comparison (Lena -> Astronaut & Lena -> Messi) ===");
void Report(string name, Mat img, float[] eTgt, double ms)
{
    var eOut = Embed(img);
    float toSrc = Dot(eOut, eLena), toTgt = Dot(eOut, eTgt);
    Console.WriteLine($"{name,-26} | sim(src)={toSrc:F3} | sim(tgt)={toTgt:F3} | margin={toSrc - toTgt:+0.000;-0.000} | {ms,6:F0} ms");
}

Report("AlphaFace (arcface_128)", afAstro128, eAstro, msCpu1);
Report("AlphaFace (ffhq_512)", afAstroFfhq, eAstro, msCpu2);
Report("AlphaFace Messi (128)", afMessi128, eMessi, msCpu3);
Report("AlphaFace Messi (ffhq)", afMessiFfhq, eMessi, msCpu4);

// Compare against HyperSwap 1A, 1B, 1C on the exact same Astronaut image
var tiles = new List<Mat>();
Mat MakeTile(Mat full, string title, float simSrc, float simTgt)
{
    var crop = new Mat(full, new Rect(110, 10, 260, 260)).Clone();
    Cv2.PutText(crop, title, new Point(6, 20), HersheyFonts.HersheySimplex, 0.52, new Scalar(0, 255, 255), 1, LineTypes.AntiAlias);
    Cv2.PutText(crop, $"src:{simSrc:F3} tgt:{simTgt:F3}", new Point(6, 42), HersheyFonts.HersheySimplex, 0.48, new Scalar(0, 255, 0), 1, LineTypes.AntiAlias);
    return crop;
}

foreach (var ver in new[] { "hyperswap_1a_256", "hyperswap_1b_256", "hyperswap_1c_256" })
{
    await using var eng = new HyperSwapEngine();
    var opt = new EngineOptions(0.5f, FaceSelectionMode.Largest, false, 1, 0.18f, 640, false, false, false, 1, false, false, false, SwapWeight: 0.75f, Sharpness: 0.35f);
    await eng.InitializeAsync(cpu, new EngineConfig(ver, 6, 4, opt, hyperDir));
    await eng.LoadSourceFaceAsync(lena);
    var sw = Stopwatch.StartNew();
    using var f = new VideoFrame(astro.Clone(), 1, 0);
    using var r = await eng.ProcessFrameAsync(f);
    double hMs = sw.Elapsed.TotalMilliseconds;
    var eOut = Embed(r.Image);
    float toSrc = Dot(eOut, eLena), toTgt = Dot(eOut, eAstro);
    Console.WriteLine($"{ver,-26} | sim(src)={toSrc:F3} | sim(tgt)={toTgt:F3} | margin={toSrc - toTgt:+0.000;-0.000} | {hMs,6:F0} ms");
    tiles.Add(MakeTile(r.Image, ver.Replace("hyperswap_", "HS "), toSrc, toTgt));
}

tiles.Add(MakeTile(afAstro128, "AlphaFace (128)", sim128, Dot(Embed(afAstro128), eAstro)));
tiles.Add(MakeTile(afAstroFfhq, "AlphaFace (FFHQ)", simFfhq, Dot(Embed(afAstroFfhq), eAstro)));

using var montage = new Mat();
Cv2.HConcat(tiles, montage);
Cv2.ImWrite(Path.Combine(outDir, "comparison_montage.png"), montage);
Console.WriteLine($"\nSaved diagnostic outputs and comparison_montage.png to {outDir}");

foreach (var t in tiles) t.Dispose();
afAstro128.Dispose(); aligned128.Dispose(); raw128.Dispose();
afAstroFfhq.Dispose(); alignedFfhq.Dispose(); rawFfhq.Dispose();
afMessi128.Dispose(); afMessiFfhq.Dispose();
