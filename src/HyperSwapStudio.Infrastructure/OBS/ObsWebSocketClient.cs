using System.Collections.Concurrent;
using System.Net.WebSockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Interfaces;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace HyperSwapStudio.Infrastructure.OBS;

/// <summary>Minimal obs-websocket v5 client (protocol: obswebsocket.json). Only the requests this app needs.</summary>
public sealed class ObsWebSocketClient : IObsClient
{
    private const int MaxMessageBytes = 4 * 1024 * 1024;
    private static readonly TimeSpan RequestTimeout = TimeSpan.FromSeconds(10);
    private readonly ILogger _log;
    private readonly ConcurrentDictionary<string, TaskCompletionSource<JsonNode>> _pending = new();
    private readonly SemaphoreSlim _sendGate = new(1, 1);
    private ClientWebSocket? _ws;
    private CancellationTokenSource? _cts;
    private Task? _receiver;
    private ObsConnectionState _state = ObsConnectionState.Disconnected;

    public ObsWebSocketClient(ILogger<ObsWebSocketClient>? logger = null) { _log = (ILogger?)logger ?? NullLogger.Instance; }

    public ObsConnectionState State => _state;
    public string? LastError { get; private set; }
    public event Action<ObsConnectionState>? StateChanged;

    private void SetState(ObsConnectionState s, string? error = null)
    {
        _state = s; LastError = error;
        try { StateChanged?.Invoke(s); } catch (Exception ex) { _log.LogError(ex, "StateChanged handler failed"); }
    }

    public async Task ConnectAsync(string host, int port, string? password, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(host) || host.Contains('/') || host.Contains(' ')) throw new ObsException("The OBS host must be a plain host name or IP address.");
        if (port is < 1 or > 65535) throw new ObsException("The OBS port must be between 1 and 65535.");
        await DisconnectAsync().ConfigureAwait(false);
        SetState(ObsConnectionState.Connecting);
        var ws = new ClientWebSocket();
        ws.Options.AddSubProtocol("obswebsocket.json");
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromSeconds(8));
        try
        {
            await ws.ConnectAsync(new Uri($"ws://{host}:{port}"), timeout.Token).ConfigureAwait(false);
            var hello = await ReceiveAsync(ws, timeout.Token).ConfigureAwait(false);
            if (hello?["op"]?.GetValue<int>() != 0) throw new ObsException("OBS did not send a Hello message; is this an obs-websocket v5 server?");
            var identify = new JsonObject { ["rpcVersion"] = 1 };
            var auth = hello["d"]?["authentication"];
            if (auth is not null)
            {
                if (string.IsNullOrEmpty(password)) throw new ObsException("OBS requires a password, but none is configured.");
                identify["authentication"] = ComputeAuth(password, auth["salt"]!.GetValue<string>(), auth["challenge"]!.GetValue<string>());
            }
            await SendAsync(ws, new JsonObject { ["op"] = 1, ["d"] = identify }, timeout.Token).ConfigureAwait(false);
            var identified = await ReceiveAsync(ws, timeout.Token).ConfigureAwait(false);
            if (identified?["op"]?.GetValue<int>() != 2) throw new ObsException("OBS rejected the connection.");
        }
        catch (Exception ex)
        {
            ws.Dispose();
            var msg = ex switch
            {
                ObsException o => o.Message,
                WebSocketException w when w.Message.Contains("4009") || w.WebSocketErrorCode == WebSocketError.ConnectionClosedPrematurely => "OBS refused the connection (wrong password?).",
                WebSocketException => $"Could not reach OBS at {host}:{port}. Is OBS running with the WebSocket server enabled?",
                OperationCanceledException when !ct.IsCancellationRequested => $"Timed out connecting to OBS at {host}:{port}.",
                _ => ex.Message
            };
            SetState(ObsConnectionState.Failed, msg);
            if (ex is OperationCanceledException && ct.IsCancellationRequested) throw;
            throw ex is ObsException ? ex : new ObsException(msg, ex);
        }

        _ws = ws; _cts = new CancellationTokenSource();
        _receiver = Task.Run(() => ReceiveLoop(ws, _cts.Token));
        SetState(ObsConnectionState.Connected);
        _log.LogInformation("Connected to OBS at {Host}:{Port}", host, port);
    }

    public static string ComputeAuth(string password, string salt, string challenge)
    {
        var secret = Convert.ToBase64String(SHA256.HashData(Encoding.UTF8.GetBytes(password + salt)));
        return Convert.ToBase64String(SHA256.HashData(Encoding.UTF8.GetBytes(secret + challenge)));
    }

    private async Task ReceiveLoop(ClientWebSocket ws, CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested && ws.State == WebSocketState.Open)
            {
                var msg = await ReceiveAsync(ws, ct).ConfigureAwait(false);
                if (msg is null) break;
                if (msg["op"]?.GetValue<int>() == 7 && msg["d"]?["requestId"]?.GetValue<string>() is { } id && _pending.TryRemove(id, out var tcs))
                    tcs.TrySetResult(msg["d"]!);
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception ex) { _log.LogWarning(ex, "OBS receive loop ended"); }
        finally
        {
            foreach (var kv in _pending) if (_pending.TryRemove(kv.Key, out var t)) t.TrySetException(new ObsException("Connection to OBS was lost."));
            if (!ct.IsCancellationRequested && _state == ObsConnectionState.Connected) SetState(ObsConnectionState.Failed, "Connection to OBS was lost.");
        }
    }

    private static async Task<JsonNode?> ReceiveAsync(ClientWebSocket ws, CancellationToken ct)
    {
        var buffer = new byte[16 * 1024];
        using var ms = new MemoryStream();
        WebSocketReceiveResult r;
        do
        {
            r = await ws.ReceiveAsync(buffer, ct).ConfigureAwait(false);
            if (r.MessageType == WebSocketMessageType.Close) return null;
            ms.Write(buffer, 0, r.Count);
            if (ms.Length > MaxMessageBytes) throw new ObsException("OBS sent an oversized message.");
        } while (!r.EndOfMessage);
        return JsonNode.Parse(ms.ToArray());
    }

    private async Task SendAsync(ClientWebSocket ws, JsonNode node, CancellationToken ct)
    {
        var bytes = Encoding.UTF8.GetBytes(node.ToJsonString());
        await _sendGate.WaitAsync(ct).ConfigureAwait(false);
        try { await ws.SendAsync(bytes, WebSocketMessageType.Text, true, ct).ConfigureAwait(false); }
        finally { _sendGate.Release(); }
    }

    private async Task<JsonNode?> RequestAsync(string type, JsonObject? data, CancellationToken ct)
    {
        var ws = _ws;
        if (ws is null || ws.State != WebSocketState.Open || _state != ObsConnectionState.Connected) throw new ObsException("Not connected to OBS.");
        var id = Guid.NewGuid().ToString("N");
        var tcs = new TaskCompletionSource<JsonNode>(TaskCreationOptions.RunContinuationsAsynchronously);
        _pending[id] = tcs;
        var d = new JsonObject { ["requestType"] = type, ["requestId"] = id };
        if (data is not null) d["requestData"] = data;
        try
        {
            await SendAsync(ws, new JsonObject { ["op"] = 6, ["d"] = d }, ct).ConfigureAwait(false);
            var response = await tcs.Task.WaitAsync(RequestTimeout, ct).ConfigureAwait(false);
            var status = response["requestStatus"];
            if (status?["result"]?.GetValue<bool>() != true)
                throw new ObsException($"OBS rejected '{type}': {status?["comment"]?.GetValue<string>() ?? "unknown error"} (code {status?["code"]})");
            return response["responseData"];
        }
        catch (TimeoutException) { throw new ObsException($"OBS did not answer '{type}' in time."); }
        finally { _pending.TryRemove(id, out _); }
    }

    public async Task<IReadOnlyList<string>> GetScenesAsync(CancellationToken ct = default)
    {
        var d = await RequestAsync("GetSceneList", null, ct).ConfigureAwait(false);
        return d?["scenes"]?.AsArray().Select(s => s?["sceneName"]?.GetValue<string>() ?? "").Where(n => n.Length > 0).Reverse().ToList() ?? new List<string>();
    }

    public async Task<string> GetCurrentSceneAsync(CancellationToken ct = default)
        => (await RequestAsync("GetCurrentProgramScene", null, ct).ConfigureAwait(false))?["currentProgramSceneName"]?.GetValue<string>() ?? "";

    public Task SetCurrentSceneAsync(string scene, CancellationToken ct = default)
        => string.IsNullOrWhiteSpace(scene) ? throw new ObsException("A scene name is required.") : RequestAsync("SetCurrentProgramScene", new JsonObject { ["sceneName"] = scene }, ct);

    public Task StartStreamingAsync(CancellationToken ct = default) => RequestAsync("StartStream", null, ct);
    public Task StopStreamingAsync(CancellationToken ct = default) => RequestAsync("StopStream", null, ct);

    public async Task<bool> GetStreamingActiveAsync(CancellationToken ct = default)
        => (await RequestAsync("GetStreamStatus", null, ct).ConfigureAwait(false))?["outputActive"]?.GetValue<bool>() ?? false;

    public async Task DisconnectAsync()
    {
        var ws = _ws; var cts = _cts; var rx = _receiver;
        _ws = null; _cts = null; _receiver = null;
        if (ws is null) { if (_state != ObsConnectionState.Disconnected) SetState(ObsConnectionState.Disconnected); return; }
        cts?.Cancel();
        try { if (ws.State == WebSocketState.Open) await ws.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "bye", new CancellationTokenSource(1500).Token).ConfigureAwait(false); } catch { }
        if (rx is not null) { try { await rx.WaitAsync(TimeSpan.FromSeconds(2)).ConfigureAwait(false); } catch { } }
        ws.Dispose(); cts?.Dispose();
        SetState(ObsConnectionState.Disconnected);
    }

    public async ValueTask DisposeAsync() => await DisconnectAsync().ConfigureAwait(false);
}
