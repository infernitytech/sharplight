using Sharplight.Models;
using Sharplight.Runtime.Experts;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>
/// The cache of routed experts left on disk (<see cref="ExpertStore"/>): an acquired expert's bytes are the stored ones, repeated experts
/// hit, the least used expert no pass holds is evicted (the least recently used among equals), held experts never are, prefetches count as hits, and the decision to
/// leave experts on disk follows the host budget and the cache asked for.
/// </summary>
public sealed unsafe class ExpertStoreTests
{
    private const int Experts = 200;
    private const int ExpertFloats = 3000;   // 12000 bytes: experts straddle page boundaries

    private static (FileWeights File, WeightInfo Gate, WeightInfo Down, float[] GateData, float[] DownData) Weights()
    {
        var file = new FileWeights();
        var gateData = Enumerable.Range(0, Experts * ExpertFloats).Select(i => (float)i).ToArray();
        var downData = Enumerable.Range(0, Experts * ExpertFloats).Select(i => -(float)i).ToArray();
        var gate = file.AddF32("blk.0.ffn_gate_exps.weight", gateData, Experts, 30, 100);
        var down = file.AddF32("blk.0.ffn_down_exps.weight", downData, Experts, 100, 30);
        return (file, gate, down, gateData, downData);
    }

    /// <summary>A store whose cache holds 64 slots of the test's experts (the smallest pool).</summary>
    private static ExpertStore Store() => new(cacheBytes: 1, ExpertReaders.CreateThreads(4));

    private static void AssertExpert(byte* pointer, float[] data, int expert)
        => Assert.True(new ReadOnlySpan<float>(pointer, ExpertFloats).SequenceEqual(data.AsSpan(expert * ExpertFloats, ExpertFloats)), $"expert {expert}");

    [Fact]
    public void EstimateDecode_ReadsTheUncachedShareOfASteps()
    {
        // DeepSeek-V3.1 Q4_K_M as in benchmarks section 85: 353 GiB of experts on disk, 11.9 GB per step, 4.4 GB/s probed, a 28 GiB cache.
        long experts = 353L << 30;
        var estimate = ExpertStore.EstimateDecode(11_900_000_000, experts, 28L << 30, 4.4e9);

        Assert.Equal(4.4e9 / 11.9e9, estimate.ColdTokensPerSecond, 6);
        Assert.Equal(28.0 / 353, estimate.CachedShare, 6);
        Assert.Equal(estimate.ColdTokensPerSecond / (1 - (28.0 / 353)), estimate.WarmTokensPerSecond, 6);
        Assert.True(double.IsPositiveInfinity(ExpertStore.EstimateDecode(100, 1000, 2000, 1e9).WarmTokensPerSecond));
        Assert.Throws<ArgumentOutOfRangeException>(() => ExpertStore.EstimateDecode(100, 1000, 0, 0));
    }

    [Fact]
    public void AcquiredExpertsHoldTheirStoredBytes_AndRepeatsHit()
    {
        var (file, gate, down, gateData, downData) = Weights();
        using var _ = file;
        using var store = Store();
        Assert.True(store.TryRegister(gate, "blk.0#experts", 2));
        Assert.True(store.TryRegister(down, "blk.0#experts", 2));
        var gateTensor = store.Find(gate)!;
        var downTensor = store.Find(down)!;
        var pointers = new nint[Experts];
        var pointers2 = new nint[Experts];
        int[] experts = [3, 17, 199, 0];
        fixed (nint* p = pointers)
        fixed (nint* q = pointers2)
        {
            store.Acquire(gateTensor, null, experts, (byte**)p, (byte**)q, prefetchLayer: true);
            foreach (int e in experts)
            {
                AssertExpert((byte*)pointers[e], gateData, e);
            }

            store.Release(gateTensor, null, experts);
            var first = store.Statistics;
            Assert.Equal(4, first.Misses);
            Assert.Equal(0, first.Hits);
            Assert.Equal(4, first.Prefetched);   // the layer's down projection, read ahead

            store.Acquire(downTensor, null, experts, (byte**)p, (byte**)q, prefetchLayer: false);
            foreach (int e in experts)
            {
                AssertExpert((byte*)pointers[e], downData, e);
            }

            store.Release(downTensor, null, experts);
            store.Acquire(gateTensor, null, [17, 5], (byte**)p, (byte**)q, prefetchLayer: false);
            AssertExpert((byte*)pointers[17], gateData, 17);
            AssertExpert((byte*)pointers[5], gateData, 5);
            store.Release(gateTensor, null, [17, 5]);
        }

        var stats = store.Statistics;
        Assert.Equal(5, stats.Misses);
        Assert.Equal(4, stats.ReadAhead);   // the down projection's experts, read while the gate's computed
        Assert.Equal(1, stats.Hits);
        Assert.True(stats.BytesRead >= 9 * ExpertFloats * sizeof(float));
    }

    [Fact]
    public void TheLeastRecentlyUsedExpertIsEvicted_HeldOnesAreNot()
    {
        var (file, gate, _, gateData, _) = Weights();
        using var __ = file;
        using var store = Store();
        store.TryRegister(gate, "blk.0#experts", 2);
        var tensor = store.Find(gate)!;
        var pointers = new nint[Experts];
        fixed (nint* p = pointers)
        {
            int slots = store.Statistics.CacheSlots;
            Assert.Equal(0, slots);   // laid out on first use
            int chunk = store.ChunkExperts(tensor);
            slots = store.Statistics.CacheSlots;
            Assert.Equal(64, slots);
            Assert.Equal(16, chunk);

            // Expert 0 stays held while every other slot cycles through other experts.
            store.Acquire(tensor, null, [0], (byte**)p, null, false);
            var held = pointers[0];
            for (int e = 1; e < Experts; e++)
            {
                store.Acquire(tensor, null, [e], (byte**)p, null, false);
                store.Release(tensor, null, [e]);
            }

            AssertExpert((byte*)held, gateData, 0);
            store.Release(tensor, null, [0]);
            store.ResetStatistics();

            // The most recent 63 experts are cached, the older ones were evicted.
            store.Acquire(tensor, null, [Experts - 1, Experts - 63], (byte**)p, null, false);
            store.Release(tensor, null, [Experts - 1, Experts - 63]);
            Assert.Equal(2, store.Statistics.Hits);
            store.Acquire(tensor, null, [1], (byte**)p, null, false);
            store.Release(tensor, null, [1]);
            Assert.Equal(1, store.Statistics.Misses);
            AssertExpert((byte*)pointers[1], gateData, 1);
        }
    }

    /// <summary>Experts used twice are protected: a pass over many new experts (a prefill) evicts the ones used once first.</summary>
    [Fact]
    public void ExpertsUsedTwiceSurviveAScanOfNewOnes()
    {
        var (file, gate, _, _, _) = Weights();
        using var __ = file;
        using var store = Store();
        store.TryRegister(gate, "blk.0#experts", 2);
        var tensor = store.Find(gate)!;
        var pointers = new nint[Experts];
        fixed (nint* p = pointers)
        {
            int[] favourites = [7, 8, 9, 10];
            for (int pass = 0; pass < 2; pass++)
            {
                store.Acquire(tensor, null, favourites, (byte**)p, null, false);
                store.Release(tensor, null, favourites);
            }

            for (int e = 20; e < Experts; e += 8)
            {
                var scan = Enumerable.Range(e, Math.Min(8, Experts - e)).ToArray();
                store.Acquire(tensor, null, scan, (byte**)p, null, false);
                store.Release(tensor, null, scan);
            }

            store.ResetStatistics();
            store.Acquire(tensor, null, favourites, (byte**)p, null, false);
            store.Release(tensor, null, favourites);
            Assert.Equal(4, store.Statistics.Hits);
        }
    }

    /// <summary>
    /// Frequency-aware eviction: with every slot holding an expert used at least twice (the segmented LRU would evict its least recently
    /// used, the most used expert here), the expert used least goes first, and a newcomer used once is the next to go.
    /// </summary>
    [Fact]
    public void TheMostUsedExpertOutlivesMoreRecentLessUsedOnes()
    {
        var (file, gate, _, gateData, _) = Weights();
        using var __ = file;
        using var store = Store();
        store.TryRegister(gate, "blk.0#experts", 2);
        var tensor = store.Find(gate)!;
        var pointers = new nint[Experts];
        fixed (nint* p = pointers)
        {
            store.ChunkExperts(tensor);
            Assert.Equal(64, store.Statistics.CacheSlots);
            void Use(int expert, int times)
            {
                UseExpert(store, tensor, pointers, expert, times);
            }

            for (int e = 110; e < Experts; e++)
            {
                Use(e, 1);   // flushes the load-time probe's experts out of the cache
            }

            Use(0, 10);
            for (int e = 1; e < 64; e++)
            {
                Use(e, 2);
            }

            Use(100, 1);   // evicts expert 1 (two uses, the oldest of those)
            Use(101, 1);   // evicts expert 100 (one use)
            store.ResetStatistics();
            Use(0, 1);
            Use(101, 1);
            Use(2, 1);
            Assert.Equal(3, store.Statistics.Hits);
            Use(1, 1);
            Use(100, 1);
            Assert.Equal(2, store.Statistics.Misses);
            AssertExpert((byte*)pointers[100], gateData, 100);
        }
    }

    /// <summary>
    /// A prefetch into a pool whose experts were all used twice: under the frequency policy each newcomer (used once) is the least frequent
    /// slot, so the slots the prefetch takes must not be evictable before their reads are submitted. Earlier, every newcomer after the first
    /// took the previous newcomer's slot, so several reads filled one slot and the experts read ahead were lost or held another's bytes.
    /// </summary>
    [Fact]
    public void APrefetchKeepsEveryExpertItReads_AlsoWhenNewcomersAreTheLeastFrequent()
    {
        var (file, gate, _, gateData, _) = Weights();
        using var __ = file;
        using var store = Store();
        store.TryRegister(gate, "blk.0#experts", 2);
        var tensor = store.Find(gate)!;
        var pointers = new nint[Experts];
        fixed (nint* p = pointers)
        {
            store.ChunkExperts(tensor);
            for (int e = 136; e < Experts; e++)
            {
                UseExpert(store, tensor, pointers, e, 1);   // flushes the load-time probe's experts out of the cache
            }

            for (int e = 0; e < 64; e++)
            {
                UseExpert(store, tensor, pointers, e, 2);
            }

            int[] ahead = Enumerable.Range(100, 16).ToArray();
            store.Prefetch(tensor, null, ahead);
            store.ResetStatistics();
            store.Acquire(tensor, null, ahead, (byte**)p, null, false);
            try
            {
                Assert.Equal(0, store.Statistics.Misses);
                Assert.Equal(ahead.Length, store.Statistics.ReadAhead);
                Assert.Equal(ahead.Length, ahead.Select(e => pointers[e]).Distinct().Count());
                foreach (int e in ahead)
                {
                    AssertExpert((byte*)pointers[e], gateData, e);
                }
            }
            finally
            {
                store.Release(tensor, null, ahead);
            }
        }
    }

    private static void UseExpert(ExpertStore store, DiskExpertTensor tensor, nint[] pointers, int expert, int times)
    {
        fixed (nint* p = pointers)
        {
            for (int i = 0; i < times; i++)
            {
                store.Acquire(tensor, null, [expert], (byte**)p, null, false);
                store.Release(tensor, null, [expert]);
            }
        }
    }

    [Fact]
    public void MoreExpertsThanFreeSlotsAtOnceFail_AndLeaveTheCacheUsable()
    {
        var (file, gate, _, gateData, _) = Weights();
        using var __ = file;
        using var store = Store();
        store.TryRegister(gate, "blk.0#experts", 2);
        var tensor = store.Find(gate)!;
        var pointers = new nint[Experts];
        fixed (nint* p = pointers)
        {
            var many = Enumerable.Range(0, 65).ToArray();
            nint table = (nint)p;
            Assert.Throws<InvalidOperationException>(() => store.Acquire(tensor, null, many, (byte**)table, null, false));
            var fits = Enumerable.Range(100, 64).ToArray();
            store.Acquire(tensor, null, fits, (byte**)p, null, false);
            foreach (int e in fits)
            {
                AssertExpert((byte*)pointers[e], gateData, e);
            }

            store.Release(tensor, null, fits);
        }
    }

    /// <summary>
    /// A device that copies from the slots locks every pool once, also when <see cref="ExpertStore.PinFor"/> lays a stale layout out, and the
    /// store releases each lock before it frees a pool it lays out again (weights registered after the first layout: a placement retried
    /// after an out-of-memory failure, another graph of the model). DeepSeek-V4-Flash on CUDA with experts on disk once locked the first
    /// pools twice and released them once when they were laid out again, so the freed pools stayed registered and the next pools at their
    /// addresses counted as locked with the freed pages: the GPU copied stale experts (wrong text) or failed the copy.
    /// </summary>
    [Fact]
    public void PoolsAreLockedOncePerDevice_AndReleasedBeforeTheyAreLaidOutAgain()
    {
        var (file, gate, down, _, downData) = Weights();
        using var __ = file;
        var locks = new Dictionary<(string Device, nint Arena), int>();
        Func<nint, long, bool> Pin(string device) => (arena, _) =>
        {
            locks[(device, arena)] = locks.GetValueOrDefault((device, arena)) + 1;
            return true;
        };
        Action<nint> Unpin(string device) => arena =>
        {
            Assert.True(locks.GetValueOrDefault((device, arena)) > 0, "a pool released that was not locked");
            locks[(device, arena)]--;
        };

        void AssertLockedOnce()
        {
            Assert.All(locks.Values, holds => Assert.InRange(holds, 0, 1));
            Assert.Equal(1, locks.Where(l => l.Key.Device == "gpu0").Sum(l => l.Value));
            Assert.Equal(1, locks.Where(l => l.Key.Device == "gpu1").Sum(l => l.Value));
        }

        using (var store = Store())
        {
            Assert.True(store.TryRegister(gate, "blk.0#experts", 2));
            store.PinFor("gpu0", Pin("gpu0"), Unpin("gpu0"));
            store.PinFor("gpu1", Pin("gpu1"), Unpin("gpu1"));
            store.PinFor("gpu0", Pin("gpu0"), Unpin("gpu0"));   // again: nothing changes
            // One pool (one slot size), locked once by each device.
            AssertLockedOnce();
            Assert.True(store.IsPinnedFor("gpu0", store.Find(gate)!));

            // A weight registered after the layout: the pools are laid out again at the next use (the old pool released before it is freed;
            // the new one may get its address).
            Assert.True(store.TryRegister(down, "blk.1#experts", 2));
            var tensor = store.Find(down)!;
            store.ChunkExperts(tensor);
            AssertLockedOnce();
            Assert.True(store.IsPinnedFor("gpu0", tensor) && store.IsPinnedFor("gpu1", tensor));

            var pointers = new nint[Experts];
            fixed (nint* p = pointers)
            {
                store.Acquire(tensor, null, [42], (byte**)p, null, false);
                AssertExpert((byte*)pointers[42], downData, 42);
                store.Release(tensor, null, [42]);
            }
        }

        // Disposing the store releases the rest.
        Assert.All(locks.Values, holds => Assert.Equal(0, holds));
    }

    [Theory]
    [InlineData(null, 30L << 30, 10L << 30, 64L << 30, false)]   // fits with the reserve
    [InlineData(null, 60L << 30, 10L << 30, 64L << 30, true)]    // does not fit: the cache takes what is left
    [InlineData(8L << 30, 30L << 30, 10L << 30, 64L << 30, true)] // a cache smaller than the experts
    [InlineData(40L << 30, 30L << 30, 10L << 30, 64L << 30, false)]
    public void TheExpertsGoToDiskWhenTheyDoNotFitTheHostOrTheCacheAskedFor(long? cache, long experts, long other, long host, bool disk)
    {
        using var store = new ExpertStore(cache, ExpertReaders.CreateThreads(1));
        Assert.Equal(disk, store.Decide(experts, other, host));
        Assert.Equal(disk, store.IsActive);
        if (disk)
        {
            Assert.Equal(cache ?? host - other - ExpertStore.HostReserve, store.CacheBytes);
        }
    }

    [Fact]
    public void AFirstChunkPredictionTakesOnlyTheRoomTheChunksLeave()
    {
        var (file, gate, down, gateData, _) = Weights();
        using var _ = file;
        var nextData = Enumerable.Range(0, Experts * ExpertFloats).Select(i => 0.5f * i).ToArray();
        var next = file.AddF32("blk.1.ffn_gate_exps.weight", nextData, Experts, 30, 100);
        using var store = Store();
        store.TryRegister(gate, "blk.0#experts", 2);
        store.TryRegister(down, "blk.0#experts", 2);
        store.TryRegister(next, "blk.1#experts", 2);
        var gate0 = store.Find(gate)!;
        var down0 = store.Find(down)!;
        var gate1 = store.Find(next)!;
        var pointers = new nint[Experts];
        int[] Range(int start, int count) => [.. Enumerable.Range(start, count)];
        fixed (nint* p = pointers)
        {
            // One pool of 64 slots, chunks of 16: the predicted pass reads at most its first 16 experts, and only into slots beyond 32 (a pair's
            // chunk, or a chunk and the next one read ahead).
            Assert.Equal(16, store.ChunkExperts(gate0));
            store.Predict([gate1], "blk.1#experts", Range(0, 24), [], readAhead: true, firstChunk: true);
            store.Acquire(gate0, null, Range(0, 24), (byte**)p, null, false);
            Assert.Equal(8, store.Statistics.PredictedReads);   // 40 takeable
            store.Prefetch(gate0, null, Range(24, 16));
            store.Release(gate0, null, Range(0, 24));

            // The next chunk holds fewer slots: the waiting prediction reads its other 8 (40 takeable again), and the chunk was read ahead whole.
            long readAhead = store.Statistics.ReadAhead;
            store.Acquire(gate0, null, Range(24, 16), (byte**)p, null, false);
            Assert.Equal(16, store.Statistics.ReadAhead - readAhead);
            Assert.Equal(16, store.Statistics.PredictedReads);
            store.Release(gate0, null, Range(24, 16));
            store.Acquire(down0, null, Range(0, 16), (byte**)p, null, false);
            store.Release(down0, null, Range(0, 16));
            Assert.Equal(16, store.Statistics.PredictedReads);
            long misses = store.Statistics.Misses;

            // The predicted layer arrives: the 16 predicted experts were read ahead, the rest it reads itself.
            store.Acquire(gate1, null, Range(0, 24), (byte**)p, null, false);
            foreach (int e in Range(0, 24))
            {
                AssertExpert((byte*)pointers[e], nextData, e);
            }

            store.Release(gate1, null, Range(0, 24));
            Assert.Equal(8, store.Statistics.Misses - misses);
            store.Acquire(gate0, null, [100], (byte**)p, null, false);
            AssertExpert((byte*)pointers[100], gateData, 100);
            store.Release(gate0, null, [100]);
        }

        var stats = store.Statistics;
        Assert.Equal(16, stats.PredictedReads);
        Assert.Equal(16, stats.PredictedUsed);
        Assert.Equal(1, stats.ChunkPredictions);
    }

    [Fact]
    public void AChunkedPassHoldsThePredictionBack_ThenReadsItAheadWhole_AndItsChunksKeepTheRestPredicted()
    {
        var (file, gate, _, gateData, _) = Weights();
        using var _ = file;
        var nextData = Enumerable.Range(0, Experts * ExpertFloats).Select(i => 0.5f * i).ToArray();
        var next = file.AddF32("blk.1.ffn_gate_exps.weight", nextData, Experts, 30, 100);
        using var store = Store();
        store.TryRegister(gate, "blk.0#experts", 2);
        store.TryRegister(next, "blk.1#experts", 2);
        var gate0 = store.Find(gate)!;
        var gate1 = store.Find(next)!;
        var pointers = new nint[Experts];
        int[] Range(int start, int count) => [.. Enumerable.Range(start, count)];
        fixed (nint* p = pointers)
        {
            // One pool of 64 slots, chunks of 16. The chunked pass of layer 0 does not submit layer 1's first-chunk prediction.
            Assert.Equal(16, store.ChunkExperts(gate0));
            store.Predict([gate1], "blk.1#experts", Range(0, 40), [], readAhead: true, firstChunk: true);
            store.Acquire(gate0, null, Range(0, 16), (byte**)p, null, false, chunked: true);
            Assert.Equal(0, store.Statistics.PredictedReads);
            store.Release(gate0, null, Range(0, 16));
            store.EndChunkedPass(gate0);

            // Once its reads are done, every predicted expert is read ahead (not only the first chunk), keeping a chunk of the pool takeable.
            // (The store's probe of the drive may have cached a few of them already.)
            store.ReadAheadPredictions();
            Assert.True(store.HoldsOrReads(gate1, Range(0, 40)));
            Assert.InRange(store.Statistics.PredictedReads, 32, 40);

            // Layer 1's first chunk: the other 24 predicted experts stay predicted, so reads that fill the takeable slots do not evict them.
            long misses = store.Statistics.Misses;
            store.Acquire(gate1, null, Range(0, 16), (byte**)p, null, false, chunked: true);
            store.Prefetch(gate0, null, Range(100, 40));
            store.Release(gate1, null, Range(0, 16));
            store.Acquire(gate1, null, Range(16, 24), (byte**)p, null, false, chunked: true);
            foreach (int e in Range(16, 24))
            {
                AssertExpert((byte*)pointers[e], nextData, e);
            }

            store.Release(gate1, null, Range(16, 24));
            store.EndChunkedPass(gate1);
            Assert.Equal(misses, store.Statistics.Misses);
            store.Acquire(gate0, null, [100], (byte**)p, null, false);
            AssertExpert((byte*)pointers[100], gateData, 100);
            store.Release(gate0, null, [100]);
        }

        Assert.True(store.Statistics.PredictedUsed >= store.Statistics.PredictedReads);   // every predicted read was used
    }
}
