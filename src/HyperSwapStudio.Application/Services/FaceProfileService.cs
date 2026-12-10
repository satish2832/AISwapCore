using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.Infrastructure.Storage;
using OpenCvSharp;

namespace HyperSwapStudio.Application.Services;

public sealed record ProfileImportResult(FaceProfile Profile, string? Warning);

/// <summary>Use case: validate an image (format, size, a real face), then save it as a profile.</summary>
public sealed class FaceProfileService
{
    private readonly IFaceProfileStore _store;
    private readonly IFaceImageValidator _validator;

    public FaceProfileService(IFaceProfileStore store, IFaceImageValidator validator) { _store = store; _validator = validator; }

    public IFaceProfileStore Store => _store;

    /// <summary>Loads and checks an image for preview without saving anything. Caller disposes both parts.</summary>
    public async Task<(Mat Image, FaceValidationResult Face)> PreviewAsync(string imagePath, CancellationToken ct = default)
    {
        var img = await FaceProfileStore.ReadAndValidateImageAsync(imagePath, ct).ConfigureAwait(false);
        try { return (img, await _validator.ValidateAsync(img, ct).ConfigureAwait(false)); }
        catch { img.Dispose(); throw; }
    }

    public async Task<ProfileImportResult> ImportAsync(string name, string imagePath, CancellationToken ct = default)
    {
        FaceProfileStore.ValidateName(name);
        var (img, face) = await PreviewAsync(imagePath, ct).ConfigureAwait(false);
        using (img) using (face)
        {
            if (face.FaceCount == 0) throw new ProfileValidationException("No face was detected in this image, so it cannot be used as a source face.");
            var profile = await _store.ImportAsync(name, imagePath, ct).ConfigureAwait(false);
            return new ProfileImportResult(profile, face.Warning);
        }
    }
}
