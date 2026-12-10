using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.Infrastructure.Storage;

/// <summary>Profiles live in FaceProfiles/&lt;Name&gt;/{source.jpg, metadata.json}. Everything stays on the local disk; embeddings are never persisted.</summary>
public sealed partial class FaceProfileStore : IFaceProfileStore
{
    public const long MaxFileBytes = 25L * 1024 * 1024;
    public const int MinSide = 128, MaxSide = 4096;
    private static readonly string[] AllowedExtensions = { ".jpg", ".jpeg", ".png", ".bmp", ".webp" };
    private static readonly HashSet<string> Reserved = new(StringComparer.OrdinalIgnoreCase)
    { "CON","PRN","AUX","NUL","COM1","COM2","COM3","COM4","COM5","COM6","COM7","COM8","COM9","LPT1","LPT2","LPT3","LPT4","LPT5","LPT6","LPT7","LPT8","LPT9" };

    public FaceProfileStore(string? root = null)
    {
        RootDirectory = root ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "HyperSwapStudio", "FaceProfiles");
    }

    public string RootDirectory { get; }

    [GeneratedRegex(@"^[\p{L}\p{N}][\p{L}\p{N} _\-\.]{0,62}[\p{L}\p{N}_\-]$|^[\p{L}\p{N}]$")]
    private static partial Regex NameRegex();

    public static string ValidateName(string? name)
    {
        var n = (name ?? "").Trim();
        if (!NameRegex().IsMatch(n)) throw new ProfileValidationException("Profile names may contain letters, digits, spaces, '-', '_' and '.', up to 64 characters, and must not start or end with a space or dot.");
        if (Reserved.Contains(n.Split('.')[0])) throw new ProfileValidationException($"'{n}' is a reserved Windows name.");
        return n;
    }

    private string DirOf(string name) => Path.Combine(RootDirectory, ValidateName(name));

    public IReadOnlyList<FaceProfile> List()
    {
        if (!Directory.Exists(RootDirectory)) return Array.Empty<FaceProfile>();
        var list = new List<FaceProfile>();
        foreach (var dir in Directory.EnumerateDirectories(RootDirectory))
        {
            var src = Path.Combine(dir, "source.jpg"); var meta = Path.Combine(dir, "metadata.json");
            if (!File.Exists(src)) continue;
            var created = Directory.GetCreationTimeUtc(dir);
            try { if (File.Exists(meta)) { using var d = JsonDocument.Parse(File.ReadAllText(meta)); if (d.RootElement.TryGetProperty("createdUtc", out var c) && c.TryGetDateTime(out var dt)) created = dt; } } catch (JsonException) { }
            list.Add(new FaceProfile(Path.GetFileName(dir), dir, src, created));
        }
        return list.OrderBy(p => p.Name, StringComparer.CurrentCultureIgnoreCase).ToList();
    }

    public async Task<FaceProfile> ImportAsync(string name, string imagePath, CancellationToken ct = default)
    {
        name = ValidateName(name);
        var dir = DirOf(name);
        if (Directory.Exists(dir)) throw new ProfileValidationException($"A profile named '{name}' already exists.");
        using var img = await ReadAndValidateImageAsync(imagePath, ct).ConfigureAwait(false);

        Directory.CreateDirectory(RootDirectory);
        var tmp = dir + ".tmp-" + Guid.NewGuid().ToString("N");
        Directory.CreateDirectory(tmp);
        try
        {
            var srcPath = Path.Combine(tmp, "source.jpg");
            // Re-encoding drops EXIF/GPS and any embedded payload from the original file.
            Cv2.ImWrite(srcPath, img, new ImageEncodingParam(ImwriteFlags.JpegQuality, 95));
            var sha = Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(srcPath, ct).ConfigureAwait(false)));
            var created = DateTime.UtcNow;
            var meta = new { name, createdUtc = created, width = img.Width, height = img.Height, sha256 = sha };
            await File.WriteAllTextAsync(Path.Combine(tmp, "metadata.json"), JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }), ct).ConfigureAwait(false);
            Directory.Move(tmp, dir);
            return new FaceProfile(name, dir, Path.Combine(dir, "source.jpg"), created);
        }
        catch { try { Directory.Delete(tmp, true); } catch { } throw; }
    }

    public static async Task<Mat> ReadAndValidateImageAsync(string imagePath, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(imagePath) || !File.Exists(imagePath)) throw new ProfileValidationException("The image file does not exist.");
        var ext = Path.GetExtension(imagePath).ToLowerInvariant();
        if (!AllowedExtensions.Contains(ext)) throw new ProfileValidationException($"Unsupported file type '{ext}'. Use JPG, PNG, BMP or WEBP.");
        var info = new FileInfo(imagePath);
        if (info.Length == 0 || info.Length > MaxFileBytes) throw new ProfileValidationException($"The image must be between 1 byte and {MaxFileBytes / 1024 / 1024} MB.");
        var bytes = await File.ReadAllBytesAsync(imagePath, ct).ConfigureAwait(false);
        Mat? img = null;
        try { img = Cv2.ImDecode(bytes, ImreadModes.Color); }
        catch (OpenCVException) { }
        if (img is null || img.Empty()) { img?.Dispose(); throw new ProfileValidationException("The file is not a readable image."); }
        if (Math.Min(img.Width, img.Height) < MinSide) { var w = img.Width; var h = img.Height; img.Dispose(); throw new ProfileValidationException($"The image is too small ({w}x{h}); the shorter side must be at least {MinSide}px."); }
        if (Math.Max(img.Width, img.Height) > MaxSide)
        {
            double s = (double)MaxSide / Math.Max(img.Width, img.Height);
            var resized = new Mat(); Cv2.Resize(img, resized, new Size((int)(img.Width * s), (int)(img.Height * s)), 0, 0, InterpolationFlags.Area);
            img.Dispose(); img = resized;
        }
        return img;
    }

    public FaceProfile Rename(string oldName, string newName)
    {
        var src = DirOf(oldName); newName = ValidateName(newName); var dst = DirOf(newName);
        if (!Directory.Exists(src)) throw new ProfileValidationException($"Profile '{oldName}' does not exist.");
        if (!string.Equals(oldName.Trim(), newName, StringComparison.OrdinalIgnoreCase) && Directory.Exists(dst)) throw new ProfileValidationException($"A profile named '{newName}' already exists.");
        if (string.Equals(oldName.Trim(), newName, StringComparison.Ordinal)) return List().First(p => p.Name == newName);
        if (string.Equals(oldName.Trim(), newName, StringComparison.OrdinalIgnoreCase)) { var t = src + ".rn"; Directory.Move(src, t); Directory.Move(t, dst); }
        else Directory.Move(src, dst);
        var metaPath = Path.Combine(dst, "metadata.json");
        try
        {
            if (File.Exists(metaPath))
            {
                var dict = JsonSerializer.Deserialize<Dictionary<string, JsonElement>>(File.ReadAllText(metaPath)) ?? new();
                var o = dict.ToDictionary(k => k.Key, k => (object)k.Value); o["name"] = newName;
                File.WriteAllText(metaPath, JsonSerializer.Serialize(o, new JsonSerializerOptions { WriteIndented = true }));
            }
        }
        catch (JsonException) { }
        return List().First(p => p.Name == newName);
    }

    public void Delete(string name)
    {
        var dir = DirOf(name);
        if (!Directory.Exists(dir)) return;
        // Overwrite the image before deleting to make casual recovery harder (best effort on SSDs).
        try { var f = Path.Combine(dir, "source.jpg"); if (File.Exists(f)) File.WriteAllBytes(f, new byte[new FileInfo(f).Length]); } catch { }
        Directory.Delete(dir, true);
    }

    public const int MaxPhotos = 8;

    private IEnumerable<string> PhotoPaths(string name)
    {
        var dir = DirOf(name);
        if (!Directory.Exists(dir)) yield break;
        var main = Path.Combine(dir, "source.jpg"); if (File.Exists(main)) yield return main;
        foreach (var p in Directory.EnumerateFiles(dir, "source_*.jpg").OrderBy(p => p, StringComparer.OrdinalIgnoreCase)) yield return p;
    }

    public int PhotoCount(string name) => PhotoPaths(name).Count();

    public IReadOnlyList<Mat> LoadImages(string name)
    {
        var list = new List<Mat>();
        try
        {
            foreach (var p in PhotoPaths(name)) { var m = Cv2.ImDecode(File.ReadAllBytes(p), ImreadModes.Color); if (m.Empty()) m.Dispose(); else list.Add(m); }
            if (list.Count == 0) throw new ProfileValidationException($"Profile '{name}' has no readable image.");
            return list;
        }
        catch { foreach (var m in list) m.Dispose(); throw; }
    }

    public async Task AddPhotoAsync(string name, string imagePath, CancellationToken ct = default)
    {
        var dir = DirOf(name);
        if (!Directory.Exists(dir)) throw new ProfileValidationException($"Profile '{name}' does not exist.");
        int count = PhotoCount(name);
        if (count >= MaxPhotos) throw new ProfileValidationException($"A profile can hold at most {MaxPhotos} photos.");
        using var img = await ReadAndValidateImageAsync(imagePath, ct).ConfigureAwait(false);
        int n = 2; string target; do { target = Path.Combine(dir, $"source_{n++}.jpg"); } while (File.Exists(target));
        Cv2.ImWrite(target, img, new ImageEncodingParam(ImwriteFlags.JpegQuality, 95)); // re-encoded: metadata stripped
    }

    public Mat LoadImage(string name)
    {
        var path = Path.Combine(DirOf(name), "source.jpg");
        if (!File.Exists(path)) throw new ProfileValidationException($"Profile '{name}' has no image.");
        var img = Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);
        if (img.Empty()) { img.Dispose(); throw new ProfileValidationException($"Profile '{name}' image is corrupt."); }
        return img;
    }
}

