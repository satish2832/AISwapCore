using System.IO.Hashing;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;

namespace HyperSwapStudio.AI.Models;

public sealed class ModelManager : IModelManager
{
    public const string DetectorModel = "scrfd_2.5g";
    public const string EmbeddingModel = "arcface_w600k_r50";
    /// <summary>Optional 68-point landmark model used for mouth/expression tracking. Without it the app still works but cannot follow speech between swaps.</summary>
    public const string LandmarkModel = "peppa_wutz";
    /// <summary>Optional occlusion segmenter (FaceFusion xseg_1): keeps hands, glasses and microphones in front of the face.</summary>
    public const string OccluderModel = "xseg_1";
    /// <summary>Optional 512px head/hair/neck semantic parser (FaceFusion bisenet_resnet_34): composites LivePortrait head+hair onto live video background.</summary>
    public const string FaceParserModel = "bisenet_resnet_34";
    /// <summary>Optional fast 512px head/hair/neck semantic parser (FaceFusion bisenet_resnet_18: ~7.7 ms on OpenVINO GPU).</summary>
    public const string FaceParserFastModel = "bisenet_resnet_18";
    /// <summary>Optional OpenVINO-compatible 5D-Tile variant of live_portrait_generator.onnx (bit-identical, 6x faster on Intel Arc GPU).</summary>
    public const string LivePortraitGeneratorOpenVino = "live_portrait_generator_ov";
    /// <summary>AlphaFace swap model identifier.</summary>
    public const string AlphaFaceModel = "alphaface_256";
    /// <summary>512x512 float32 projection matrix required alongside alphaface_256.onnx.</summary>
    public const string AlphaFaceEmpFile = "emp.npy";
    /// <summary>Optional fast 256px neural face enhancer (GPEN-BFR-256, recommended on Intel DirectML GPU).</summary>
    public const string Gpen256Model = "gpen_bfr_256";
    /// <summary>Optional 512px neural face enhancer (GFPGAN 1.4, best on NVIDIA RTX GPU).</summary>
    public const string Gfpgan14Model = "gfpgan_1.4";
    /// <summary>LivePortrait 512px full-head animation engine identifier (KwaiVGI/LivePortrait, MIT license).</summary>
    public const string LivePortraitModel = "live_portrait_512";
    public const string LivePortraitFeatureExtractor = "live_portrait_feature_extractor";
    public const string LivePortraitMotionExtractor = "live_portrait_motion_extractor";
    public const string LivePortraitStitcher = "live_portrait_stitcher";
    public const string LivePortraitGenerator = "live_portrait_generator";
    private const long MinPlausibleBytes = 1_000_000;
    private const long MinSmallModelBytes = 50_000;
    private const long MinEmpBytes = 512 * 512 * 4;

    public static bool IsAlphaFace(string? modelName) =>
        !string.IsNullOrWhiteSpace(modelName) && modelName.StartsWith("alphaface", StringComparison.OrdinalIgnoreCase);

    public static bool IsLivePortrait(string? modelName) =>
        !string.IsNullOrWhiteSpace(modelName) && modelName.StartsWith("live_portrait", StringComparison.OrdinalIgnoreCase);

    /// <summary>Returns the concrete ONNX path used to probe/validate an inference provider for the given model selection.</summary>
    public string PrimaryModelPath(string swapModelName) =>
        PathOf(IsLivePortrait(swapModelName) ? LivePortraitMotionExtractor : swapModelName);

    public string PathOfAsset(string fileName)
    {
        if (fileName.Any(c => c is '/' or '\\' || Path.GetInvalidFileNameChars().Contains(c)) || fileName.Contains(".."))
            throw new ArgumentException("Invalid asset name", nameof(fileName));
        return Path.Combine(ModelDirectory, fileName);
    }

    public ModelManager(string? configuredDirectory)
    {
        ModelDirectory = ResolveDirectory(configuredDirectory);
    }

    public string ModelDirectory { get; }

    public static string DefaultDirectory => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperSwapStudio", "Models");

    public static string ResolveDirectory(string? configured)
    {
        if (!string.IsNullOrWhiteSpace(configured)) return configured;
        var env = Environment.GetEnvironmentVariable("HYPERSWAP_MODEL_DIR");
        return string.IsNullOrWhiteSpace(env) ? DefaultDirectory : env;
    }

    public string PathOf(string modelName)
    {
        if (modelName.Any(c => c is '/' or '\\' || Path.GetInvalidFileNameChars().Contains(c)) || modelName.Contains(".."))
            throw new ArgumentException("Invalid model name", nameof(modelName));
        return Path.Combine(ModelDirectory, modelName + ".onnx");
    }

    public IReadOnlyList<ModelFileStatus> Validate(string swapModelName, bool verifyHashes)
    {
        if (IsLivePortrait(swapModelName))
        {
            return new List<ModelFileStatus>
            {
                Check(LivePortraitFeatureExtractor, verifyHashes),
                Check(LivePortraitMotionExtractor, verifyHashes),
                Check(LivePortraitStitcher, verifyHashes, MinSmallModelBytes),
                Check(LivePortraitGenerator, verifyHashes),
                Check(DetectorModel, verifyHashes),
            };
        }
        var list = new List<ModelFileStatus> { Check(swapModelName, verifyHashes), Check(DetectorModel, verifyHashes), Check(EmbeddingModel, verifyHashes) };
        if (IsAlphaFace(swapModelName)) list.Add(CheckRawFile(AlphaFaceEmpFile, MinEmpBytes, verifyHashes));
        return list;
    }

    private ModelFileStatus CheckRawFile(string fileName, long minBytes, bool verifyHash)
    {
        var path = PathOfAsset(fileName);
        if (!File.Exists(path)) return new ModelFileStatus(fileName, path, false, 0, false, "file not found");
        var size = new FileInfo(path).Length;
        if (size < minBytes) return new ModelFileStatus(fileName, path, true, size, false, $"file too small ({size} bytes)");
        if (!verifyHash) return new ModelFileStatus(fileName, path, true, size, false, null);
        var hashFile = Path.ChangeExtension(path, ".hash");
        if (!File.Exists(hashFile)) return new ModelFileStatus(fileName, path, true, size, false, "no .hash file to verify against");
        var expected = File.ReadAllText(hashFile).Trim().ToLowerInvariant();
        var actual = ComputeCrc32(path);
        return actual == expected
            ? new ModelFileStatus(fileName, path, true, size, true, null)
            : new ModelFileStatus(fileName, path, true, size, false, $"CRC32 mismatch (expected {expected}, got {actual})");
    }

    /// <summary>Status of an optional model (never required for startup).</summary>
    public ModelFileStatus OptionalStatus(string name, bool verifyHash = false) => Check(name, verifyHash);

    public void EnsureReady(string swapModelName)
    {
        var bad = Validate(swapModelName, verifyHashes: false).Where(s => s.Problem is not null).ToList();
        if (bad.Count == 0) return;
        var msg = string.Join("; ", bad.Select(b => $"{b.Name}: {b.Problem}"));
        throw new ModelMissingException($"Required model files are not ready in '{ModelDirectory}'. {msg}. See MODEL_SETUP.md.");
    }

    private ModelFileStatus Check(string name, bool verifyHash, long minBytes = MinPlausibleBytes)
    {
        var path = PathOf(name);
        if (!File.Exists(path)) return new ModelFileStatus(name, path, false, 0, false, "file not found");
        var size = new FileInfo(path).Length;
        if (size < minBytes) return new ModelFileStatus(name, path, true, size, false, $"file too small ({size} bytes), likely a failed download");
        if (!verifyHash) return new ModelFileStatus(name, path, true, size, false, null);

        var hashFile = Path.ChangeExtension(path, ".hash");
        if (!File.Exists(hashFile)) return new ModelFileStatus(name, path, true, size, false, "no .hash file to verify against");
        var expected = File.ReadAllText(hashFile).Trim().ToLowerInvariant();
        var actual = ComputeCrc32(path);
        return actual == expected
            ? new ModelFileStatus(name, path, true, size, true, null)
            : new ModelFileStatus(name, path, true, size, false, $"CRC32 mismatch (expected {expected}, got {actual}); re-download the file");
    }

    public static string ComputeCrc32(string path)
    {
        var crc = new Crc32();
        using var s = File.OpenRead(path);
        var buf = new byte[1 << 20];
        int n;
        while ((n = s.Read(buf, 0, buf.Length)) > 0) crc.Append(buf.AsSpan(0, n));
        return crc.GetCurrentHashAsUInt32().ToString("x8");
    }
}


