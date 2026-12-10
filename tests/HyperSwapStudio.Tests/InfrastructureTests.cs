using System.Net;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json.Nodes;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Exceptions;
using HyperSwapStudio.Core.Models;
using HyperSwapStudio.Infrastructure.Camera;
using HyperSwapStudio.Infrastructure.Configuration;
using HyperSwapStudio.Infrastructure.Monitoring;
using HyperSwapStudio.Infrastructure.OBS;
using HyperSwapStudio.Infrastructure.Storage;
using OpenCvSharp;

namespace HyperSwapStudio.Tests;

public class SettingsTests
{
    [Fact]
    public async Task RoundTrip_PersistsEverythingIncludingEnums()
    {
        using var t = new TempDir();
        var path = Path.Combine(t.Path, "s.json");
        var a = new SettingsService(path);
        a.Update(s => { s.InferenceMode = InferenceMode.Cpu; s.Preset = PerformancePreset.LowLatency; s.CameraIndex = 2; s.ObsHost = "10.0.0.5"; s.ActiveProfile = "Alice"; s.InputWidth = 1280; });
        await a.SaveAsync();
        var b = new SettingsService(path); await b.LoadAsync();
        Assert.Equal(InferenceMode.Cpu, b.Current.InferenceMode);
        Assert.Equal(PerformancePreset.LowLatency, b.Current.Preset);
        Assert.Equal(2, b.Current.CameraIndex);
        Assert.Equal("10.0.0.5", b.Current.ObsHost);
        Assert.Equal("Alice", b.Current.ActiveProfile);
        Assert.Equal(1280, b.Current.InputWidth);
        Assert.Contains("\"Cpu\"", File.ReadAllText(path)); // readable enum names
    }

    [Fact]
    public async Task CorruptFile_RestoresDefaults_AndKeepsBackup()
    {
        using var t = new TempDir();
        var path = Path.Combine(t.Path, "s.json"); File.WriteAllText(path, "{ not json");
        var s = new SettingsService(path); await s.LoadAsync();
        Assert.Equal(new AppSettings().InputWidth, s.Current.InputWidth);
        Assert.True(File.Exists(path + ".corrupt"));
    }

    [Fact]
    public async Task OutOfRangeValues_AreClamped()
    {
        using var t = new TempDir();
        var path = Path.Combine(t.Path, "s.json");
        File.WriteAllText(path, "{\"InputWidth\": 99999, \"InputFps\": -5, \"ObsPort\": 0, \"DetectionConfidence\": 7}");
        var s = new SettingsService(path); await s.LoadAsync();
        Assert.Equal(3840, s.Current.InputWidth); Assert.Equal(1, s.Current.InputFps); Assert.Equal(4455, s.Current.ObsPort); Assert.Equal(0.99f, s.Current.DetectionConfidence);
    }

    [Fact]
    public void Update_RaisesChanged()
    {
        var s = new SettingsService(Path.Combine(Path.GetTempPath(), "x-" + Guid.NewGuid() + ".json"));
        AppSettings? seen = null; s.Changed += x => seen = x;
        s.Update(x => x.CameraIndex = 3);
        Assert.Equal(3, seen!.CameraIndex);
    }

    [Fact]
    public async Task ObsPassword_IsNeverWrittenInPlainText()
    {
        using var t = new TempDir();
        var path = Path.Combine(t.Path, "s.json");
        var prot = new DpapiSecretProtector();
        var svc = new SettingsService(path);
        svc.Update(s => s.ObsPasswordProtected = prot.Protect("Sup3r-Secret-pw"));
        await svc.SaveAsync();
        var text = File.ReadAllText(path);
        Assert.DoesNotContain("Sup3r-Secret-pw", text);
        var back = new SettingsService(path); await back.LoadAsync();
        Assert.Equal("Sup3r-Secret-pw", prot.Unprotect(back.Current.ObsPasswordProtected));
    }

    [Fact]
    public void Dpapi_GarbageOrEmpty_ReturnsNull()
    {
        var p = new DpapiSecretProtector();
        Assert.Null(p.Unprotect(null)); Assert.Null(p.Unprotect("")); Assert.Null(p.Unprotect("not-base64!!")); Assert.Null(p.Unprotect(Convert.ToBase64String(new byte[40])));
    }
}

public class FaceProfileStoreTests
{
    [Theory]
    [InlineData("")] [InlineData("  ")] [InlineData("..")] [InlineData("a/b")] [InlineData("a\\b")] [InlineData("CON")] [InlineData("nul.txt")] [InlineData("trailing.")] [InlineData("x:y")]
    public void BadNames_AreRejected(string name) => Assert.Throws<ProfileValidationException>(() => FaceProfileStore.ValidateName(name));

    [Fact] public void SurroundingWhitespace_IsTrimmed() => Assert.Equal("lead", FaceProfileStore.ValidateName("  lead "));

    [Theory]
    [InlineData("Alice")] [InlineData("Bob Smith")] [InlineData("a")] [InlineData("Zoë-2_x.v1")]
    public void GoodNames_AreAccepted(string name) => Assert.Equal(name, FaceProfileStore.ValidateName(name));

    [Fact]
    public async Task Import_Rename_List_Delete_Lifecycle()
    {
        using var t = new TempDir();
        var store = new FaceProfileStore(Path.Combine(t.Path, "profiles"));
        var img = Images.WriteSynthetic(t.Path, "face.png");
        var p = await store.ImportAsync("Alice", img);
        Assert.True(File.Exists(Path.Combine(p.Directory, "source.jpg")));
        Assert.True(File.Exists(Path.Combine(p.Directory, "metadata.json")));
        Assert.Single(store.List());

        await Assert.ThrowsAsync<ProfileValidationException>(() => store.ImportAsync("alice", img)); // duplicate (case-insensitive FS)
        var r = store.Rename("Alice", "Bob");
        Assert.Equal("Bob", r.Name);
        Assert.Contains("\"Bob\"", File.ReadAllText(Path.Combine(r.Directory, "metadata.json")));
        Assert.Equal("Bob", store.List().Single().Name);
        using (var loaded = store.LoadImage("Bob")) Assert.Equal(320, loaded.Width);

        store.Delete("Bob");
        Assert.Empty(store.List());
        store.Delete("Bob"); // idempotent
    }

    [Fact]
    public async Task Rename_OnlyCase_Works()
    {
        using var t = new TempDir();
        var store = new FaceProfileStore(Path.Combine(t.Path, "p"));
        await store.ImportAsync("alice", Images.WriteSynthetic(t.Path, "f.png"));
        Assert.Equal("Alice", store.Rename("alice", "Alice").Name);
    }

    [Fact]
    public async Task InvalidImages_AreRejectedWithClearMessages()
    {
        using var t = new TempDir();
        var store = new FaceProfileStore(Path.Combine(t.Path, "p"));
        var notImage = Path.Combine(t.Path, "x.png"); File.WriteAllText(notImage, "hello");
        var wrongExt = Path.Combine(t.Path, "x.exe"); File.WriteAllBytes(wrongExt, new byte[10]);
        var tiny = Images.WriteSynthetic(t.Path, "tiny.png", 64, 64);
        var empty = Path.Combine(t.Path, "e.jpg"); File.WriteAllBytes(empty, Array.Empty<byte>());
        Assert.Contains("not a readable image", (await Assert.ThrowsAsync<ProfileValidationException>(() => store.ImportAsync("A", notImage))).Message);
        Assert.Contains("Unsupported", (await Assert.ThrowsAsync<ProfileValidationException>(() => store.ImportAsync("A", wrongExt))).Message);
        Assert.Contains("too small", (await Assert.ThrowsAsync<ProfileValidationException>(() => store.ImportAsync("A", tiny))).Message);
        await Assert.ThrowsAsync<ProfileValidationException>(() => store.ImportAsync("A", empty));
        await Assert.ThrowsAsync<ProfileValidationException>(() => store.ImportAsync("A", Path.Combine(t.Path, "missing.png")));
        Assert.Empty(store.List()); // nothing half-written
        Assert.False(Directory.Exists(store.RootDirectory) && Directory.EnumerateFileSystemEntries(store.RootDirectory).Any());
    }
}

public class CameraServiceTests
{
    private static string MakeVideo(string dir, int frames = 30)
    {
        var path = Path.Combine(dir, "clip.avi");
        using var w = new VideoWriter(path, FourCC.MJPG, 30, new Size(320, 240));
        Assert.True(w.IsOpened());
        for (int i = 0; i < frames; i++) { using var m = new Mat(240, 320, MatType.CV_8UC3, new Scalar(i * 7 % 255, 50, 120)); w.Write(m); }
        return path;
    }

    [Fact]
    public async Task FileSource_Lifecycle_StreamsFrames_ThenStopsCleanly()
    {
        using var t = new TempDir();
        var video = MakeVideo(t.Path);
        await using var cam = new CameraService();
        var states = new List<CameraState>(); cam.StateChanged += (s, _) => { lock (states) states.Add(s); };
        int frames = 0; var firstSize = default(Size);
        cam.FrameCaptured += f => { if (Interlocked.Increment(ref frames) == 1) firstSize = f.Image.Size(); };

        await cam.StartAsync(new CameraSettings(0, 320, 240, 60, video));
        Assert.Equal(CameraState.Streaming, cam.State);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        while (frames < 10 && sw.Elapsed < TimeSpan.FromSeconds(5)) await Task.Delay(20);
        Assert.True(frames >= 10, $"only {frames} frames");
        Assert.Equal(320, firstSize.Width);
        Assert.True(cam.CaptureFps > 5);

        await cam.StopAsync();
        Assert.Equal(CameraState.Disconnected, cam.State);
        int after = frames; await Task.Delay(200);
        Assert.Equal(after, frames);                   // no frames after stop
        await cam.StopAsync();                          // idempotent
        Assert.Contains(CameraState.Connecting, states); Assert.Contains(CameraState.Streaming, states);
    }

    [Fact]
    public async Task OpenFailure_SetsFailedState_AndThrowsReadableError()
    {
        await using var cam = new CameraService();
        var ex = await Assert.ThrowsAsync<HyperSwapException>(() => cam.StartAsync(new CameraSettings(0, 320, 240, 30, Path.Combine(Path.GetTempPath(), "nope-" + Guid.NewGuid() + ".avi"))));
        Assert.Equal(CameraState.Failed, cam.State);
        Assert.Contains("could not be opened", ex.Message);
    }

    [Fact]
    public async Task HandlerException_DoesNotKillCapture_AndRestartWorks()
    {
        using var t = new TempDir();
        var video = MakeVideo(t.Path);
        await using var cam = new CameraService();
        int calls = 0;
        cam.FrameCaptured += _ => { Interlocked.Increment(ref calls); throw new InvalidOperationException("bad handler"); };
        await cam.StartAsync(new CameraSettings(0, 320, 240, 60, video));
        await Task.Delay(400);
        Assert.True(calls > 3);
        await cam.StartAsync(new CameraSettings(0, 320, 240, 60, video)); // restart without explicit stop
        Assert.Equal(CameraState.Streaming, cam.State);
    }

    [Fact]
    public async Task Dispose_WhileStreaming_ReleasesThread()
    {
        using var t = new TempDir();
        var cam = new CameraService();
        await cam.StartAsync(new CameraSettings(0, 320, 240, 60, MakeVideo(t.Path)));
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await cam.DisposeAsync();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(3));
        Assert.Equal(CameraState.Disconnected, cam.State);
    }
}

public class PerformanceMonitorTests
{
    [Fact]
    public void Percentiles_And_Counters()
    {
        using var m = new PerformanceMonitor();
        for (int i = 1; i <= 100; i++) m.RecordInference(i);
        m.RecordDropped(3); m.RecordDropped();
        m.SetModelInitMs(1234);
        var s = m.Snapshot();
        Assert.Equal(50.5, s.InferenceAvgMs, 1);
        Assert.InRange(s.InferenceP50Ms, 50, 52);
        Assert.InRange(s.InferenceP95Ms, 95, 97);
        Assert.Equal(4, s.DroppedFrames);
        Assert.Equal(1234, s.ModelInitMs);
        Assert.True(s.AppMemoryMb > 10);
        m.Reset(); Assert.Equal(0, m.Snapshot().DroppedFrames);
    }

    [Fact]
    public async Task Fps_IsMeasuredFromTimestamps()
    {
        using var m = new PerformanceMonitor();
        for (int i = 0; i < 20; i++) { m.RecordCapture(); await Task.Delay(20); }
        Assert.InRange(m.Snapshot().CaptureFps, 20, 60);
    }
}

public sealed class FakeObsServer : IAsyncDisposable
{
    private readonly HttpListener _l = new();
    private readonly CancellationTokenSource _cts = new();
    public int Port { get; }
    public string? Password { get; init; }
    public List<string> Requests { get; } = new();
    public bool Streaming { get; private set; }
    public string CurrentScene { get; private set; } = "Main";

    public FakeObsServer(string? password = null)
    {
        Password = password;
        using var tmp = new System.Net.Sockets.TcpListener(IPAddress.Loopback, 0); tmp.Start(); Port = ((IPEndPoint)tmp.LocalEndpoint).Port; tmp.Stop();
        _l.Prefixes.Add($"http://127.0.0.1:{Port}/"); _l.Start();
        _ = Task.Run(Accept);
    }

    private async Task Accept()
    {
        try { while (!_cts.IsCancellationRequested) { var ctx = await _l.GetContextAsync(); _ = Task.Run(() => Serve(ctx)); } } catch { }
    }

    private async Task Serve(HttpListenerContext ctx)
    {
        var wsCtx = await ctx.AcceptWebSocketAsync("obswebsocket.json");
        var ws = wsCtx.WebSocket;
        async Task Send(JsonNode n) => await ws.SendAsync(Encoding.UTF8.GetBytes(n.ToJsonString()), WebSocketMessageType.Text, true, _cts.Token);
        async Task<JsonNode?> Recv()
        {
            var buf = new byte[8192]; var r = await ws.ReceiveAsync(buf, _cts.Token);
            return r.MessageType == WebSocketMessageType.Close ? null : JsonNode.Parse(buf.AsMemory(0, r.Count).ToArray());
        }
        const string salt = "c2FsdA==", challenge = "Y2hhbGxlbmdl";
        var hello = new JsonObject { ["obsWebSocketVersion"] = "5.0.0", ["rpcVersion"] = 1 };
        if (Password is not null) hello["authentication"] = new JsonObject { ["challenge"] = challenge, ["salt"] = salt };
        await Send(new JsonObject { ["op"] = 0, ["d"] = hello });
        var ident = await Recv();
        if (Password is not null && ident?["d"]?["authentication"]?.GetValue<string>() != ObsWebSocketClient.ComputeAuth(Password, salt, challenge))
        { await ws.CloseAsync((WebSocketCloseStatus)4009, "Authentication failed.", _cts.Token); return; }
        await Send(new JsonObject { ["op"] = 2, ["d"] = new JsonObject { ["negotiatedRpcVersion"] = 1 } });
        while (ws.State == WebSocketState.Open)
        {
            var msg = await Recv(); if (msg is null) break;
            var d = msg["d"]!; var type = d["requestType"]!.GetValue<string>(); Requests.Add(type);
            var data = new JsonObject(); bool ok = true; string comment = "";
            switch (type)
            {
                case "GetSceneList": data["scenes"] = new JsonArray(new JsonObject { ["sceneName"] = "Game" }, new JsonObject { ["sceneName"] = "Main" }); break; // OBS lists bottom-to-top
                case "GetCurrentProgramScene": data["currentProgramSceneName"] = CurrentScene; break;
                case "SetCurrentProgramScene":
                    var sn = d["requestData"]?["sceneName"]?.GetValue<string>();
                    if (sn is "Main" or "Game") CurrentScene = sn; else { ok = false; comment = "No scene was found by that name."; } break;
                case "StartStream": Streaming = true; break;
                case "StopStream": Streaming = false; break;
                case "GetStreamStatus": data["outputActive"] = Streaming; break;
            }
            await Send(new JsonObject { ["op"] = 7, ["d"] = new JsonObject { ["requestType"] = type, ["requestId"] = d["requestId"]!.GetValue<string>(), ["requestStatus"] = new JsonObject { ["result"] = ok, ["code"] = ok ? 100 : 600, ["comment"] = comment }, ["responseData"] = data } });
        }
    }

    public async ValueTask DisposeAsync() { _cts.Cancel(); try { _l.Stop(); _l.Close(); } catch { } await Task.CompletedTask; }
}

public class ObsClientTests
{
    [Fact]
    public async Task Connect_Scenes_Switch_Stream_NoPassword()
    {
        await using var server = new FakeObsServer();
        await using var obs = new ObsWebSocketClient();
        await obs.ConnectAsync("127.0.0.1", server.Port, null);
        Assert.Equal(ObsConnectionState.Connected, obs.State);
        Assert.Equal(new[] { "Main", "Game" }, await obs.GetScenesAsync());
        Assert.Equal("Main", await obs.GetCurrentSceneAsync());
        await obs.SetCurrentSceneAsync("Game");
        Assert.Equal("Game", await obs.GetCurrentSceneAsync());
        Assert.False(await obs.GetStreamingActiveAsync());
        await obs.StartStreamingAsync(); Assert.True(await obs.GetStreamingActiveAsync());
        await obs.StopStreamingAsync(); Assert.False(await obs.GetStreamingActiveAsync());
        await obs.DisconnectAsync();
        Assert.Equal(ObsConnectionState.Disconnected, obs.State);
    }

    [Fact]
    public async Task Authentication_CorrectPassword_Works_WrongPassword_FailsClearly()
    {
        await using var server = new FakeObsServer("hunter2");
        await using var good = new ObsWebSocketClient();
        await good.ConnectAsync("127.0.0.1", server.Port, "hunter2");
        Assert.Equal(ObsConnectionState.Connected, good.State);

        await using var bad = new ObsWebSocketClient();
        await Assert.ThrowsAsync<ObsException>(() => bad.ConnectAsync("127.0.0.1", server.Port, "wrong"));
        Assert.Equal(ObsConnectionState.Failed, bad.State);
        Assert.False(string.IsNullOrEmpty(bad.LastError));

        await using var none = new ObsWebSocketClient();
        var ex = await Assert.ThrowsAsync<ObsException>(() => none.ConnectAsync("127.0.0.1", server.Port, null));
        Assert.Contains("password", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task ServerRejection_SurfacesObsComment()
    {
        await using var server = new FakeObsServer();
        await using var obs = new ObsWebSocketClient();
        await obs.ConnectAsync("127.0.0.1", server.Port, null);
        var ex = await Assert.ThrowsAsync<ObsException>(() => obs.SetCurrentSceneAsync("Nope"));
        Assert.Contains("No scene", ex.Message);
    }

    [Fact]
    public async Task Requests_WhenNotConnected_Throw_AndUnreachableHostFailsFast()
    {
        await using var obs = new ObsWebSocketClient();
        await Assert.ThrowsAsync<ObsException>(() => obs.GetScenesAsync());
        var sw = System.Diagnostics.Stopwatch.StartNew();
        await Assert.ThrowsAsync<ObsException>(() => obs.ConnectAsync("127.0.0.1", 1, null)); // nothing listens on port 1
        Assert.Equal(ObsConnectionState.Failed, obs.State);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(10));
    }

    [Theory] [InlineData("")] [InlineData("a b")] [InlineData("http://x/y")]
    public async Task BadHost_IsRejected(string host)
    {
        await using var obs = new ObsWebSocketClient();
        await Assert.ThrowsAsync<ObsException>(() => obs.ConnectAsync(host, 4455, null));
    }

    [Fact]
    public void AuthComputation_MatchesObsWebSocketSpecAlgorithm()
    {
        // base64(sha256(base64(sha256(password+salt)) + challenge)) — independently recomputed here
        var secret = Convert.ToBase64String(System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes("pw" + "salt")));
        var expected = Convert.ToBase64String(System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(secret + "chal")));
        Assert.Equal(expected, ObsWebSocketClient.ComputeAuth("pw", "salt", "chal"));
    }
}

