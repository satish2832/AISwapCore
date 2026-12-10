using System.Collections.ObjectModel;
using System.Windows.Media;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CommunityToolkit.Mvvm.Messaging;
using HyperSwapStudio.Application.Services;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.WPF.Services;
using Microsoft.Extensions.Logging;

namespace HyperSwapStudio.WPF.ViewModels;

public sealed partial class FaceProfilesViewModel : ViewModelBase
{
    private readonly FaceProfileService _service;
    private readonly ISettingsService _settings;
    private readonly StudioSession _session;
    private readonly IDialogService _dialogs;
    private readonly ILogger<FaceProfilesViewModel> _log;
    private string? _candidatePath;

    public override string Title => "Face Profiles";
    public ObservableCollection<FaceProfile> Profiles { get; } = new();

    [ObservableProperty] private FaceProfile? _selected;
    [ObservableProperty] private ImageSource? _selectedImage;
    [ObservableProperty] private ImageSource? _candidateImage;
    [ObservableProperty] private ImageSource? _alignedImage;
    [ObservableProperty] private string _newName = "";
    [ObservableProperty] private string _renameTo = "";
    [ObservableProperty] private string _validationText = "Choose an image to preview it. The face must be clearly visible and well lit.";
    [ObservableProperty] private string _validationState = "";
    [ObservableProperty, NotifyCanExecuteChangedFor(nameof(SaveCommand))] private bool _canSave;
    [ObservableProperty, NotifyCanExecuteChangedFor(nameof(SaveCommand), nameof(BrowseCommand))] private bool _isBusy;
    [ObservableProperty] private string? _activeName;
    [ObservableProperty] private string _photoInfo = "";

    public FaceProfilesViewModel(FaceProfileService service, ISettingsService settings, StudioSession session, IDialogService dialogs, ILogger<FaceProfilesViewModel> log)
    { _service = service; _settings = settings; _session = session; _dialogs = dialogs; _log = log; Reload(); }

    public override void OnNavigatedTo() => Reload();

    private void Reload()
    {
        var keep = Selected?.Name;
        Profiles.Clear(); foreach (var p in _service.Store.List()) Profiles.Add(p);
        Selected = Profiles.FirstOrDefault(p => p.Name == keep) ?? Profiles.FirstOrDefault();
        ActiveName = _settings.Current.ActiveProfile;
    }

    partial void OnSelectedChanged(FaceProfile? value)
    {
        SelectedImage = value is null ? null : ImageHelpers.LoadFile(value.SourceImagePath);
        RenameTo = value?.Name ?? "";
        PhotoInfo = value is null ? "" : $"{_service.Store.PhotoCount(value.Name)} of {HyperSwapStudio.Infrastructure.Storage.FaceProfileStore.MaxPhotos} photos. More sharp photos from different angles and lighting give a more faithful likeness.";
        AddPhotoCommand.NotifyCanExecuteChanged();
        SetActiveCommand.NotifyCanExecuteChanged(); RenameCommand.NotifyCanExecuteChanged(); DeleteCommand.NotifyCanExecuteChanged();
    }

    [RelayCommand(CanExecute = nameof(CanBrowse))]
    private async Task BrowseAsync()
    {
        var path = _dialogs.PickImage();
        if (path is null) return;
        IsBusy = true; CanSave = false; CandidateImage = null; AlignedImage = null;
        try
        {
            var (img, face) = await _service.PreviewAsync(path).ConfigureAwait(true);
            using (img) using (face)
            {
                CandidateImage = ImageHelpers.ToBitmap(img);
                AlignedImage = face.AlignedPreview is null ? null : ImageHelpers.ToBitmap(face.AlignedPreview);
                if (face.FaceCount == 0) { ValidationText = "✖ " + face.Warning; ValidationState = "bad"; }
                else
                {
                    _candidatePath = path;
                    ValidationText = $"✔ Face detected (confidence {face.Score:P0}). " + face.Warning;
                    ValidationState = face.Warning is null ? "good" : "warn";
                    if (string.IsNullOrWhiteSpace(NewName)) NewName = SafeName(System.IO.Path.GetFileNameWithoutExtension(path));
                    CanSave = true;
                }
            }
        }
        catch (ProfileValidationException ex) { ValidationText = "✖ " + ex.Message; ValidationState = "bad"; }
        catch (Exception ex) { _log.LogError(ex, "Preview failed"); ValidationText = "✖ " + ex.Message; ValidationState = "bad"; }
        finally { IsBusy = false; }
    }
    private bool CanBrowse() => !IsBusy;

    private static string SafeName(string s) { var t = new string(s.Where(c => char.IsLetterOrDigit(c) || c is ' ' or '-' or '_').ToArray()).Trim(); return t.Length == 0 ? "Profile" : t[..Math.Min(t.Length, 60)]; }

    [RelayCommand(CanExecute = nameof(CanSaveProfile))]
    private async Task SaveAsync()
    {
        if (_candidatePath is null) return;
        IsBusy = true;
        try
        {
            var r = await _service.ImportAsync(NewName, _candidatePath).ConfigureAwait(true);
            ValidationText = $"✔ Saved profile '{r.Profile.Name}'."; ValidationState = "good";
            CanSave = false; _candidatePath = null; NewName = ""; CandidateImage = null; AlignedImage = null;
            Reload(); Selected = Profiles.FirstOrDefault(p => p.Name == r.Profile.Name);
            WeakReferenceMessenger.Default.Send(new ProfilesChangedMessage());
        }
        catch (ProfileValidationException ex) { ValidationText = "✖ " + ex.Message; ValidationState = "bad"; }
        catch (Exception ex) { _log.LogError(ex, "Save failed"); ValidationText = "✖ " + ex.Message; ValidationState = "bad"; }
        finally { IsBusy = false; }
    }
    private bool CanSaveProfile() => CanSave && !IsBusy;

    [RelayCommand(CanExecute = nameof(HasSelection))]
    private async Task AddPhotoAsync()
    {
        if (Selected is null) return;
        var path = _dialogs.PickImage(); if (path is null) return;
        IsBusy = true;
        try
        {
            var (img, face) = await _service.PreviewAsync(path).ConfigureAwait(true);
            using (img) using (face)
            {
                if (face.FaceCount == 0) { _dialogs.Error("Add photo", "No face was detected in this photo, so it was not added."); return; }
                await _service.Store.AddPhotoAsync(Selected.Name, path).ConfigureAwait(true);
            }
            if (_settings.Current.ActiveProfile == Selected.Name) await _session.ReloadSourceAsync().ConfigureAwait(true);
            OnSelectedChanged(Selected);
            ValidationText = "✔ Photo added. The likeness is now averaged over all photos of this profile (they should all show the same person)."; ValidationState = "good";
        }
        catch (Exception ex) { _log.LogWarning(ex, "Add photo failed"); _dialogs.Error("Add photo", ex.Message); }
        finally { IsBusy = false; }
    }

    [RelayCommand(CanExecute = nameof(HasSelection))]
    private async Task SetActiveAsync()
    {
        if (Selected is null) return;
        try { await _session.ChangeProfileAsync(Selected.Name).ConfigureAwait(true); await _settings.SaveAsync().ConfigureAwait(true); ActiveName = Selected.Name; }
        catch (Exception ex) { _log.LogError(ex, "Changing profile failed"); _dialogs.Error("Could not use this profile", ex.Message); }
        WeakReferenceMessenger.Default.Send(new ProfilesChangedMessage());
    }

    [RelayCommand(CanExecute = nameof(HasSelection))]
    private void Rename()
    {
        if (Selected is null) return;
        try
        {
            var wasActive = _settings.Current.ActiveProfile == Selected.Name;
            var p = _service.Store.Rename(Selected.Name, RenameTo);
            if (wasActive) _settings.Update(s => s.ActiveProfile = p.Name);
            Reload(); Selected = Profiles.FirstOrDefault(x => x.Name == p.Name);
            WeakReferenceMessenger.Default.Send(new ProfilesChangedMessage());
        }
        catch (ProfileValidationException ex) { _dialogs.Error("Rename failed", ex.Message); }
    }

    [RelayCommand(CanExecute = nameof(HasSelection))]
    private void Delete()
    {
        if (Selected is null || !_dialogs.Confirm("Delete profile", $"Permanently delete '{Selected.Name}' and its image from this computer?")) return;
        try
        {
            var name = Selected.Name;
            SelectedImage = null; // release the file
            _service.Store.Delete(name);
            if (_settings.Current.ActiveProfile == name) _settings.Update(s => s.ActiveProfile = null);
            Reload();
            WeakReferenceMessenger.Default.Send(new ProfilesChangedMessage());
        }
        catch (Exception ex) { _log.LogError(ex, "Delete failed"); _dialogs.Error("Delete failed", ex.Message); }
    }

    private bool HasSelection() => Selected is not null;
}



