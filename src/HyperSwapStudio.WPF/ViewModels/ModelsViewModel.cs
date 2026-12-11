using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using HyperSwapStudio.AI.Models;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.WPF.Services;

namespace HyperSwapStudio.WPF.ViewModels;

public sealed record ModelRow(string Name, string Size, string Status, string State);
public sealed record ProviderRow(string Name, string Status, string Detail, string State);

public sealed partial class ModelsViewModel : ViewModelBase
{
    private readonly ISettingsService _settings;
    private readonly IInferenceProviderFactory _providers;
    private readonly IDialogService _dialogs;

    public override string Title => "AI Models";
    public ObservableCollection<ModelRow> Models { get; } = new();
    public ObservableCollection<ProviderRow> Providers { get; } = new();
    public IReadOnlyList<string> Versions { get; } = new[] { "hyperswap_1a_256", "hyperswap_1b_256", "hyperswap_1c_256", "alphaface_256", "live_portrait_512" };

    [ObservableProperty] private string _directory = "";
    [ObservableProperty] private string _version = "hyperswap_1a_256";
    [ObservableProperty] private string _note = "";
    [ObservableProperty] private bool _busy;

    partial void OnVersionChanged(string value) { if (!string.IsNullOrEmpty(Directory)) Validate(false); }

    public const string Instructions =
        "Models are not bundled (see MODEL_FEASIBILITY.md & Documentation/ALPHAFACE_FEASIBILITY.md for licensing). Put model files in the folder above:\n" +
        "• HyperSwap: hyperswap_1a/1b/1c_256.onnx + .hash (FaceFusion models-3.3.0), scrfd_2.5g.onnx, arcface_w600k_r50.onnx\n" +
        "• AlphaFace (optional, non-commercial research): alphaface_256.onnx (exported from alphaface_demo.pt) + emp.npy (see Documentation/ALPHAFACE_SETUP.md)\n" +
        "Then press 'Verify (CRC32)'.";

    public ModelsViewModel(ISettingsService settings, IInferenceProviderFactory providers, IDialogService dialogs)
    { _settings = settings; _providers = providers; _dialogs = dialogs; Load(); }

    public override void OnNavigatedTo() { Load(); _ = ProbeAsync(); }

    private void Load()
    {
        Directory = ModelManager.ResolveDirectory(_settings.Current.ModelDirectory);
        Version = _settings.Current.ModelVersion;
        Validate(false);
    }

    private void Validate(bool hashes)
    {
        Models.Clear();
        var mm = new ModelManager(Directory);
        foreach (var s in mm.Validate(Version, hashes))
            Models.Add(new ModelRow(s.Name, s.Exists ? $"{s.SizeBytes / 1048576.0:F1} MB" : "–",
                s.Problem ?? (s.HashVerified ? "OK – CRC32 verified" : "Present (not hash-verified)"), s.Problem is not null ? "bad" : s.HashVerified ? "good" : "warn"));
        var opt = mm.OptionalStatus(ModelManager.LandmarkModel);
        Models.Add(new ModelRow(opt.Name + " (optional)", opt.Exists ? $"{opt.SizeBytes / 1048576.0:F1} MB" : "–",
            opt.Problem is null ? "Present: enables mouth tracking / live mouth" : "Missing: live mouth and mouth metrics are disabled", opt.Problem is null ? "good" : "warn"));
        var occ = mm.OptionalStatus(ModelManager.OccluderModel);
        Models.Add(new ModelRow(occ.Name + " (optional)", occ.Exists ? $"{occ.SizeBytes / 1048576.0:F1} MB" : "–",
            occ.Problem is null ? "Present: keeps hands/glasses in front of the face" : "Missing: objects in front of the face get swapped over", occ.Problem is null ? "good" : "warn"));
        var gpen = mm.OptionalStatus(ModelManager.Gpen256Model);
        Models.Add(new ModelRow(gpen.Name + " (optional)", gpen.Exists ? $"{gpen.SizeBytes / 1048576.0:F1} MB" : "–",
            gpen.Problem is null ? "Present: fast 256px neural face enhancer (recommended on Intel GPU)" : "Missing: GPEN-BFR-256 face enhancer unavailable", gpen.Problem is null ? "good" : "warn"));
        var gfp = mm.OptionalStatus(ModelManager.Gfpgan14Model);
        Models.Add(new ModelRow(gfp.Name + " (optional)", gfp.Exists ? $"{gfp.SizeBytes / 1048576.0:F1} MB" : "–",
            gfp.Problem is null ? "Present: 512px Ultra HD face enhancer (best on NVIDIA RTX GPU)" : "Missing: GFPGAN 1.4 face enhancer unavailable", gfp.Problem is null ? "good" : "warn"));
        var parserFast = mm.OptionalStatus(ModelManager.FaceParserFastModel);
        Models.Add(new ModelRow(parserFast.Name + " (optional)", parserFast.Exists ? $"{parserFast.SizeBytes / 1048576.0:F1} MB" : "–",
            parserFast.Problem is null ? "Present: fast live-background head+hair parser (~8 ms on OpenVINO GPU)" : "Missing: falls back to bisenet_resnet_34", parserFast.Problem is null ? "good" : "warn"));
        var parser = mm.OptionalStatus(ModelManager.FaceParserModel);
        Models.Add(new ModelRow(parser.Name + " (optional)", parser.Exists ? $"{parser.SizeBytes / 1048576.0:F1} MB" : "–",
            parser.Problem is null ? "Present: keeps original live video background with LivePortrait head+hair" : "Missing: LivePortrait uses source portrait background", parser.Problem is null ? "good" : "warn"));
        Note = Version switch
        {
            "hyperswap_1a_256" => "HyperSwap 1A: balanced general checkpoint (~72 ms on DirectML GPU, ~750 ms on CPU).",
            "hyperswap_1b_256" => "HyperSwap 1B: stronger likeness and sharper facial detail.",
            "hyperswap_1c_256" => "HyperSwap 1C: highest HyperSwap source likeness transfer.",
            "alphaface_256" => "AlphaFace: pose-robust FFHQ model (requires alphaface_256.onnx + emp.npy; ~888 ms on DirectML GPU, ~6.1 s on CPU; best on NVIDIA RTX GPU).",
            "live_portrait_512" => "LivePortrait 512 (MIT): animates 100% of the source portrait (hair, skin color, head, ears, lip sync) onto your live background (~220 ms / 4.5 FPS on Intel OpenVINO GPU, ~1.2 s on DirectML, ~25-40 FPS on NVIDIA RTX GPU).",
            _ => ""
        };
    }

    [RelayCommand] private void Browse() { var f = _dialogs.PickFolder(Directory); if (f is not null) { Directory = f; Validate(false); } }

    [RelayCommand]
    private async Task VerifyAsync()
    {
        Busy = true;
        try { var dir = Directory; var ver = Version; var rows = await Task.Run(() => new ModelManager(dir).Validate(ver, true)).ConfigureAwait(true);
              Models.Clear();
              foreach (var s in rows) Models.Add(new ModelRow(s.Name, s.Exists ? $"{s.SizeBytes / 1048576.0:F1} MB" : "–", s.Problem ?? "OK – CRC32 verified", s.Problem is not null ? "bad" : "good")); }
        finally { Busy = false; }
    }

    [RelayCommand]
    private async Task SaveAsync()
    {
        _settings.Update(s => { s.ModelDirectory = Directory; s.ModelVersion = Version; });
        await _settings.SaveAsync().ConfigureAwait(true);
        Validate(false);
        Note = "Saved. Models reload the next time processing starts.";
    }

    [RelayCommand]
    public async Task ProbeAsync()
    {
        var infos = await _providers.ProbeAllAsync(null).ConfigureAwait(true);
        Providers.Clear();
        foreach (var i in infos) Providers.Add(new ProviderRow(i.DisplayName, i.IsAvailable ? "Available" : "Not available", i.IsAvailable ? i.Details : (i.Error ?? i.Details), i.IsAvailable ? "good" : "warn"));
    }

    public string InstructionsText => Instructions;
}

