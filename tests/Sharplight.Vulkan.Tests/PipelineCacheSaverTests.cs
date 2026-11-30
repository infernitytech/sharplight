using System.Diagnostics;

namespace Sharplight.Vulkan.Tests;

/// <summary>When the driver pipeline cache is written to the artifact store (#552; no GPU needed).</summary>
public sealed class PipelineCacheSaverTests
{
    private static readonly TimeSpan s_never = TimeSpan.FromHours(1);

    /// <summary>A driver cache of which every pipeline is 10 bytes.</summary>
    private sealed class Cache
    {
        public int Bytes;
        public int Reads;
        public int Discards;
        public int Stored = -1;

        public PipelineCacheSaver Saver(TimeSpan minInterval, long maxBytes = 1000, long storedBytes = -1) => new(
            () => Volatile.Read(ref Bytes),
            () =>
            {
                Interlocked.Increment(ref Reads);
                return new byte[Volatile.Read(ref Bytes)];
            },
            data => Volatile.Write(ref Stored, data.Length),
            () => Interlocked.Increment(ref Discards),
            maxBytes,
            storedBytes,
            minInterval);

        public void Compile(PipelineCacheSaver saver, int bytes = 10)
        {
            Interlocked.Add(ref Bytes, bytes);
            saver.PipelineAdded();
            saver.Request();
        }

        public void WaitForStored(int bytes)
            => Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref Stored) == bytes, TimeSpan.FromSeconds(30)), $"stored {Stored}, expected {bytes}");
    }

    [Fact]
    public void TheFirstSaveIsImmediateAndLaterOnesWaitForTheIntervalOrDispose()
    {
        var cache = new Cache();
        using var saver = cache.Saver(s_never);
        cache.Compile(saver);
        cache.WaitForStored(10);
        for (int i = 0; i < 50; i++)
        {
            cache.Compile(saver);
        }

        Assert.Equal(1, Volatile.Read(ref cache.Reads));
        saver.Dispose();
        Assert.Equal(510, cache.Stored);
        Assert.Equal(2, cache.Reads);
        Assert.Equal(2, saver.Saves);
    }

    [Fact]
    public void PendingPipelinesAreSavedWithoutAnotherCompile()
    {
        var cache = new Cache();
        using var saver = cache.Saver(TimeSpan.FromMilliseconds(200));
        cache.Compile(saver);
        cache.WaitForStored(10);
        long start = Stopwatch.GetTimestamp();
        cache.Compile(saver);
        cache.WaitForStored(20);
        Assert.True(Stopwatch.GetElapsedTime(start) > TimeSpan.FromMilliseconds(50), "the second save did not wait for the interval");
    }

    [Fact]
    public void NothingIsReadWhenThereIsNothingNew()
    {
        var cache = new Cache { Bytes = 100 };
        // No pipeline at all.
        using (var idle = cache.Saver(s_never))
        {
            idle.Request();
        }

        // Pipelines that the stored blob holds already.
        using (var warm = cache.Saver(s_never, storedBytes: 100))
        {
            cache.Compile(warm, bytes: 0);
        }

        Assert.Equal(0, cache.Reads);
        Assert.Equal(-1, cache.Stored);
    }

    [Fact]
    public void PastTheCapTheStoredBlobIsRemovedOnceAndNothingIsReadAnyMore()
    {
        var cache = new Cache();
        using var saver = cache.Saver(TimeSpan.Zero, maxBytes: 15);
        cache.Compile(saver);
        cache.WaitForStored(10);
        cache.Compile(saver);
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref cache.Discards) == 1, TimeSpan.FromSeconds(30)));
        cache.Compile(saver);
        saver.Dispose();
        Assert.Equal(1, cache.Reads);
        Assert.Equal(1, cache.Discards);
    }
}
