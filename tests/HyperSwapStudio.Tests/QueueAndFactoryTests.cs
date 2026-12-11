using HyperSwapStudio.AI.InferenceProviders;
using HyperSwapStudio.Application.Orchestration;
using HyperSwapStudio.Core.Enums;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.Tests;

public class FrameQueueTests
{
    private static VideoFrame NewFrame(long id) => new(new Mat(4, 4, MatType.CV_8UC3), id, 0);

    [Fact]
    public async Task LatestFrameWins_AndStaleFramesAreDisposedAndCounted()
    {
        using var q = new FrameQueue<VideoFrame>(1);
        var a = NewFrame(1); var b = NewFrame(2); var c = NewFrame(3);
        var aImg = a.Image;
        q.Offer(a); q.Offer(b); q.Offer(c);
        Assert.Equal(2, q.Dropped);
        Assert.True(aImg.IsDisposed);             // dropped frame was released
        var got = await q.TakeAsync(CancellationToken.None);
        Assert.Equal(3, got!.Id);
        got.Dispose();
    }

    [Fact]
    public async Task Capacity_IsRespected_DropOldestFirst()
    {
        using var q = new FrameQueue<VideoFrame>(2);
        for (int i = 1; i <= 5; i++) q.Offer(NewFrame(i));
        Assert.Equal(2, q.Count);
        Assert.Equal(4, (await q.TakeAsync(default))!.Id);
        Assert.Equal(5, (await q.TakeAsync(default))!.Id);
    }

    [Fact]
    public async Task Complete_ReturnsNullAfterDrain_AndOfferAfterCompleteDisposes()
    {
        using var q = new FrameQueue<VideoFrame>(1);
        q.Complete();
        var late = NewFrame(9); var img = late.Image;
        q.Offer(late);
        Assert.True(img.IsDisposed);
        Assert.Null(await q.TakeAsync(default));
    }

    [Fact]
    public async Task Take_IsCancellable()
    {
        using var q = new FrameQueue<VideoFrame>(1);
        using var cts = new CancellationTokenSource(50);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await q.TakeAsync(cts.Token));
    }

    [Fact]
    public void VideoFrame_IsRefCounted()
    {
        var f = NewFrame(1); var img = f.Image;
        f.Retain(); f.Dispose();
        Assert.False(img.IsDisposed);
        f.Dispose();
        Assert.True(img.IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => f.Retain());
    }
}

public class ProviderFactoryTests
{
    private static InferenceProviderFactory Make(bool cudaAvailable, bool cudaFailsValidation = false, FakeProvider? cpuOut = null, bool directMlAvailable = false, bool openVinoAvailable = false)
        => new(null, () => cpuOut ?? new FakeProvider(ProviderKind.Cpu, true), () => new FakeProvider(ProviderKind.Cuda, cudaAvailable, cudaFailsValidation), () => new FakeProvider(ProviderKind.DirectMl, directMlAvailable), () => new FakeProvider(ProviderKind.OpenVino, openVinoAvailable));

    [Fact]
    public async Task CpuMode_AlwaysCpu_EvenIfCudaWouldWork()
    {
        var sel = await Make(true).SelectAsync(InferenceMode.Cpu, "m.onnx", false);
        Assert.Equal(ProviderKind.Cpu, sel.Info.Kind);
        Assert.False(sel.FellBack);
    }

    [Fact]
    public async Task Auto_PrefersCuda_WhenItValidates()
    {
        var sel = await Make(true).SelectAsync(InferenceMode.Auto, "m.onnx", false);
        Assert.Equal(ProviderKind.Cuda, sel.Info.Kind);
    }

    [Fact]
    public async Task Auto_FallsBackToCpuSilently_WhenCudaMissing()
    {
        var sel = await Make(false).SelectAsync(InferenceMode.Auto, "m.onnx", false);
        Assert.Equal(ProviderKind.Cpu, sel.Info.Kind);
        Assert.NotNull(sel.Provider);
        Assert.False(sel.NeedsUserDecision);
    }

    [Fact]
    public async Task Auto_FallsBackToCpu_WhenCudaPresentButModelValidationFails()
    {
        var sel = await Make(true, cudaFailsValidation: true).SelectAsync(InferenceMode.Auto, "m.onnx", false);
        Assert.Equal(ProviderKind.Cpu, sel.Info.Kind);
    }

    [Fact]
    public async Task ExplicitGpu_Unavailable_AsksUser_InsteadOfSilentlyFallingBack()
    {
        var sel = await Make(false).SelectAsync(InferenceMode.NvidiaGpu, "m.onnx", allowCpuFallback: false);
        Assert.Null(sel.Provider);
        Assert.True(sel.NeedsUserDecision);
        Assert.Contains("unavailable", sel.Message!, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task ExplicitGpu_Unavailable_UsesCpu_WhenFallbackApproved()
    {
        var sel = await Make(false).SelectAsync(InferenceMode.NvidiaGpu, "m.onnx", allowCpuFallback: true);
        Assert.Equal(ProviderKind.Cpu, sel.Info.Kind);
        Assert.True(sel.FellBack);
    }

    [Fact]
    public async Task Auto_UsesDirectMl_WhenCudaMissingAndDirectMlValidates()
    {
        var sel = await Make(cudaAvailable: false, directMlAvailable: true).SelectAsync(InferenceMode.Auto, "m.onnx", false);
        Assert.Equal(ProviderKind.DirectMl, sel.Info.Kind);
    }

    [Fact]
    public async Task Auto_PrefersOpenVinoOverDirectMl_WhenCudaMissingAndOpenVinoValidates()
    {
        var sel = await Make(cudaAvailable: false, directMlAvailable: true, openVinoAvailable: true).SelectAsync(InferenceMode.Auto, "m.onnx", false);
        Assert.Equal(ProviderKind.OpenVino, sel.Info.Kind);
    }

    [Fact]
    public async Task ProbeAll_ReportsAllProviders_WithoutThrowing()
    {
        var infos = await Make(false).ProbeAllAsync(null);
        Assert.Equal(4, infos.Count);
        Assert.True(infos.Single(i => i.Kind == ProviderKind.Cpu).IsAvailable);
        Assert.False(infos.Single(i => i.Kind == ProviderKind.OpenVino).IsAvailable);
        Assert.False(infos.Single(i => i.Kind == ProviderKind.DirectMl).IsAvailable);
        Assert.False(infos.Single(i => i.Kind == ProviderKind.Cuda).IsAvailable);
    }
}
