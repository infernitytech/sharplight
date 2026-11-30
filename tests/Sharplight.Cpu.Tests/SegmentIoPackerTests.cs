using Sharplight.Runtime;

namespace Sharplight.Cpu.Tests;

/// <summary>The memory that the values crossing a graph's segments on one device share (<see cref="SegmentIoPacker"/>, docs/benchmarks.md section 233).</summary>
public sealed class SegmentIoPackerTests
{
    [Fact]
    public void ValuesAliveTogetherNeverOverlap()
    {
        var random = new Random(471);
        for (int round = 0; round < 50; round++)
        {
            var items = Enumerable.Range(0, 60).Select(_ =>
            {
                int first = random.Next(40);
                return ((long)random.Next(1, 5000), first, first + random.Next(4));
            }).ToList();
            var (offsets, bytes) = SegmentIoPacker.Pack(items);
            for (int i = 0; i < items.Count; i++)
            {
                Assert.Equal(0, offsets[i] % SegmentIoPacker.Alignment);
                Assert.True(offsets[i] + items[i].Item1 <= bytes);
                for (int j = 0; j < i; j++)
                {
                    bool together = items[i].Item2 <= items[j].Item3 && items[j].Item2 <= items[i].Item3;
                    bool overlap = offsets[i] < offsets[j] + items[j].Item1 && offsets[j] < offsets[i] + items[i].Item1;
                    Assert.False(together && overlap);
                }
            }
        }
    }

    /// <summary>A chain of layers whose residual spans two device segments: two residuals are alive at once, however many layers there are.</summary>
    [Fact]
    public void ResidualChainNeedsTwoValues()
    {
        var items = Enumerable.Range(0, 48).Select(k => (Bytes: 1L << 20, First: 2 * k, Last: 2 * k + 2)).ToList();
        Assert.Equal(2L << 20, SegmentIoPacker.Pack(items).Bytes);
    }

    [Fact]
    public void NothingNeedsNothing() => Assert.Equal(0, SegmentIoPacker.Pack([]).Bytes);
}
