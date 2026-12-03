using Sharplight.Runtime.Experts;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>
/// The decode tier in the streamed-weight memory of the layers with experts on disk (<see cref="DeviceExpertTier"/>): it holds the experts
/// decode selects most whose bytes in the memory overlap no expert taken before, copies only newly chosen ones, keeps what it holds against
/// slightly hotter newcomers, empties a memory a prompt pass overwrites, and the store's predictions skip the experts it holds.
/// </summary>
public sealed class DeviceExpertTierTests
{
    private const int Experts = 8;

    /// <summary>A fake file for <see cref="DiskExpertTensor"/>s that are never read.</summary>
    private sealed class NoFile : IExpertFile
    {
        public string Path => "none";
        public long Length => 1 << 20;
        public int Alignment => 1;
        public void Dispose()
        {
        }
    }

    private static DiskExpertTensor Tensor(string name) => new(name, name + "#experts", new NoFile(), 0, 64, Experts, 1);

    /// <summary>
    /// Two layers sharing one memory at 0x1000, with experts of 100 and 150 bytes (different quantizations): layer 1's expert e lies at
    /// [e * 150, (e + 1) * 150), so it overlaps layer 0's experts at e * 1.5.
    /// </summary>
    private static (DeviceExpertTier Tier, List<(int Layer, int[] Experts)> Fills, DiskExpertTensor[] Tensors) Tier(int buffer1 = 0)
    {
        var fills = new List<(int, int[])>();
        var tensors = new[] { Tensor("a"), Tensor("b") };
        var layers = new DeviceTierLayer?[]
        {
            null,
            new([(0x1000UL, 100L)], Experts, 0, 0, [tensors[0]], e => fills.Add((1, e))),
            new([(0x1000UL, 150L)], Experts, 0, buffer1, [tensors[1]], e => fills.Add((2, e))),
        };
        return (new DeviceExpertTier(layers), fills, tensors);
    }

    private static void Select(DeviceExpertTier tier, int segment, int expert, int times)
    {
        for (int i = 0; i < times; i++)
        {
            tier.Record(segment, [expert, -1]);
        }
    }

    private static int[] HeldExperts(DeviceExpertTier tier, int segment) => [.. Enumerable.Range(0, Experts).Where(e => tier.Held(segment)[e])];

    [Fact]
    public void ItHoldsTheHottestExpertsWhoseBytesDoNotOverlap()
    {
        var (tier, fills, tensors) = Tier();
        Assert.False(tier.Covers(0));
        Assert.True(tier.Covers(1));
        Select(tier, 1, 0, 10);  // [0, 100)
        Select(tier, 2, 0, 8);   // [0, 150): overlaps layer 1's expert 0
        Select(tier, 2, 2, 7);   // [300, 450)
        Select(tier, 1, 1, 5);   // [100, 200)
        Select(tier, 1, 3, 4);   // [300, 400): overlaps layer 2's expert 2

        Assert.Equal(3, tier.Refresh(_ => true));
        Assert.Equal([0, 1], HeldExperts(tier, 1));
        Assert.Equal([2], HeldExperts(tier, 2));
        Assert.Equal([(1, [0, 1]), (2, [2])], fills.Select(f => (f.Layer, f.Experts)));
        Assert.True(tensors[0].OnDevice[0] && tensors[0].OnDevice[1] && !tensors[0].OnDevice[3]);
        Assert.True(tensors[1].OnDevice[2] && !tensors[1].OnDevice[0]);
        Assert.Equal(3, tier.HeldCount);
    }

    [Fact]
    public void ItChoosesAgainEveryRefreshPasses_KeepingHeldExpertsAgainstSlightlyHotterNewcomers()
    {
        var (tier, fills, _) = Tier();
        Select(tier, 1, 0, 10);
        tier.Refresh(_ => true);
        fills.Clear();

        // Halved to 5, weighted 10 when choosing: a newcomer at 9 does not take its bytes, one at 12 does.
        Select(tier, 2, 0, 9);
        for (int i = 1; i < DeviceExpertTier.RefreshPasses; i++)
        {
            Assert.Equal(0, tier.Refresh(_ => true));
        }

        Assert.Equal(0, tier.Refresh(_ => true));
        Assert.Equal([0], HeldExperts(tier, 1));
        Assert.Empty(fills);

        // Now 2.5 (5 weighted) against 4.5 + 12.
        Select(tier, 2, 0, 12);
        for (int i = 1; i < DeviceExpertTier.RefreshPasses; i++)
        {
            tier.Refresh(_ => true);
        }

        Assert.Equal(1, tier.Refresh(_ => true));
        Assert.Empty(HeldExperts(tier, 1));
        Assert.Equal([0], HeldExperts(tier, 2));
        Assert.Equal([(2, [0])], fills.Select(f => (f.Layer, f.Experts)));
    }

    [Fact]
    public void AnOverwrittenMemoryHoldsNothing_AndTheNextDecodePassRefillsIt()
    {
        var (tier, fills, tensors) = Tier(buffer1: 1);
        Select(tier, 1, 0, 3);
        Select(tier, 2, 5, 3);
        tier.Refresh(_ => true);
        fills.Clear();

        // A prompt pass streams into memory 0: layer 1 holds nothing, layer 2 (memory 1) keeps its expert.
        tier.Invalidate(0);
        Assert.Empty(HeldExperts(tier, 1));
        Assert.False(tensors[0].OnDevice[0]);
        Assert.Equal([5], HeldExperts(tier, 2));

        // The next decode pass refills it at once, not after RefreshPasses; a memory a layer keeps resident is not used.
        Assert.Equal(0, tier.Refresh(buffer => buffer != 0));
        Assert.Empty(HeldExperts(tier, 1));
        Assert.Equal([5], HeldExperts(tier, 2));
        tier.Invalidate(0);
        Assert.Equal(1, tier.Refresh(_ => true));
        Assert.Equal([0], HeldExperts(tier, 1));
        Assert.Equal([(1, [0])], fills.Select(f => (f.Layer, f.Experts)));
    }

    [Fact]
    public void PredictionsDoNotReadExpertsADeviceHolds()
    {
        using var file = new FileWeights();
        var data = Enumerable.Range(0, 64 * 1000).Select(i => (float)i).ToArray();
        var gate = file.AddF32("blk.1.ffn_gate_exps.weight", data, 64, 10, 100);
        using var store = new ExpertStore(cacheBytes: 1, ExpertReaders.CreateThreads(2));
        store.TryRegister(gate, "blk.1#experts", 2);
        var tensor = store.Find(gate)!;
        tensor.OnDevice[1] = true;
        tensor.OnDevice[3] = true;
        store.Predict([tensor], "blk.1#experts", [0, 1, 2, 3], [], readAhead: true);
        store.ReadAheadPredictions();
        Assert.Equal(2, store.Statistics.PredictedReads);
    }
}
