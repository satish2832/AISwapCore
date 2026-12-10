using HyperSwapStudio.Core.Interfaces;

namespace HyperSwapStudio.Application.Services;

/// <summary>Use cases for the OBS page. The password is only ever held decrypted for the duration of a connect call.</summary>
public sealed class ObsControlService
{
    private readonly IObsClient _client;
    private readonly ISettingsService _settings;
    private readonly ISecretProtector _secrets;

    public ObsControlService(IObsClient client, ISettingsService settings, ISecretProtector secrets) { _client = client; _settings = settings; _secrets = secrets; }

    public IObsClient Client => _client;

    public void SavePassword(string? password)
        => _settings.Update(s => s.ObsPasswordProtected = string.IsNullOrEmpty(password) ? null : _secrets.Protect(password));

    public bool HasSavedPassword => !string.IsNullOrEmpty(_settings.Current.ObsPasswordProtected);

    public Task ConnectAsync(CancellationToken ct = default)
    {
        var s = _settings.Current;
        return _client.ConnectAsync(s.ObsHost, s.ObsPort, _secrets.Unprotect(s.ObsPasswordProtected), ct);
    }
}
