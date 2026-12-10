using System.Threading.Channels;

namespace HyperSwapStudio.Application.Orchestration;

/// <summary>
/// Bounded queue with drop-oldest semantics ("latest frame wins"). Dropped items are disposed and counted,
/// so a slow consumer can never make latency grow without bound.
/// </summary>
public sealed class FrameQueue<T> : IDisposable where T : class, IDisposable
{
    private readonly Channel<T> _channel;
    private long _dropped;

    public FrameQueue(int capacity = 1)
    {
        if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(capacity));
        Capacity = capacity;
        _channel = Channel.CreateBounded<T>(new BoundedChannelOptions(capacity) { FullMode = BoundedChannelFullMode.DropOldest, SingleReader = true, SingleWriter = false },
            dropped => { dropped.Dispose(); Interlocked.Increment(ref _dropped); });
    }

    public int Capacity { get; }
    public long Dropped => Interlocked.Read(ref _dropped);
    public int Count => _channel.Reader.Count;

    /// <summary>Takes ownership of <paramref name="item"/>. Disposes it immediately if the queue is closed.</summary>
    public void Offer(T item) { if (!_channel.Writer.TryWrite(item)) item.Dispose(); }

    /// <summary>Waits for the newest item; returns null once the queue is completed and drained.</summary>
    public async ValueTask<T?> TakeAsync(CancellationToken ct)
    {
        try { return await _channel.Reader.ReadAsync(ct).ConfigureAwait(false); }
        catch (ChannelClosedException) { return null; }
    }

    public void Complete() => _channel.Writer.TryComplete();

    public void Dispose()
    {
        Complete();
        while (_channel.Reader.TryRead(out var item)) item.Dispose();
    }
}

