namespace Sharplight.Cpu.Tests;

/// <summary>
/// #505: activation buffers of 16 MB and more go on the most recently released bytes of the arena when that layout is at most an
/// eighth larger than best fit (docs/benchmarks.md section 273).
/// </summary>
public class CpuArenaPackerTests
{
    private const long Mb = 1 << 20;

    private static Buf B(long bytes, int first, int last) => new() { Bytes = bytes, First = first, Last = last };

    [Fact]
    public void LargeBuffersTakeTheMostRecentlyReleasedBytes()
    {
        // Blocks of 20 MB (old) and 24 MB (recent), kept apart by a live buffer, with a write between their releases: best fit takes the old one.
        Buf old = B(20 * Mb, 0, 0), live = B(Mb, 0, 9), recent = B(24 * Mb, 0, 3), write = B(Mb / 2, 2, 2), next = B(20 * Mb, 4, 5);
        Buf[] bufs = [old, live, recent, write, next];
        long bestFit = CpuArenaPacker.Pack(bufs, 9, recentSpace: false);
        Assert.Equal(old.ArenaOffset, next.ArenaOffset);
        Assert.Equal(bestFit, CpuArenaPacker.Pack(bufs, 9, recentSpace: true));
        Assert.Equal(recent.ArenaOffset, next.ArenaOffset);
    }

    [Fact]
    public void SmallBuffersKeepBestFit()
    {
        Buf old = B(2 * Mb, 0, 0), live = B(Mb, 0, 9), recent = B(3 * Mb, 0, 3), next = B(2 * Mb, 4, 5);
        CpuArenaPacker.Pack([old, live, recent, next, B(32 * Mb, 8, 9)], 9, recentSpace: true);
        Assert.Equal(old.ArenaOffset, next.ArenaOffset);
    }

    [Fact]
    public void LayoutsMoreThanAnEighthLargerAreNotTaken()
    {
        // The recent block is the only one that the 40 MB buffer fits: taking it for 20 MB would grow the arena.
        Buf old = B(20 * Mb, 0, 0), live = B(Mb, 0, 9), recent = B(40 * Mb, 0, 3), next = B(20 * Mb, 4, 9), big = B(40 * Mb, 5, 9);
        Buf[] bufs = [old, live, recent, B(Mb / 2, 2, 2), next, big];
        long bestFit = CpuArenaPacker.Pack(bufs, 9, recentSpace: false);
        var offsets = bufs.Select(b => b.ArenaOffset).ToArray();
        Assert.Equal(bestFit, CpuArenaPacker.Pack(bufs, 9, recentSpace: true));
        Assert.Equal(offsets, bufs.Select(b => b.ArenaOffset));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BuffersAliveTogetherNeverOverlap(bool recentSpace)
    {
        var random = new Random(505);
        for (int round = 0; round < 50; round++)
        {
            var bufs = new List<Buf>();
            for (int i = 0; i < 80; i++)
            {
                int first = random.Next(60);
                bufs.Add(B(random.Next(4) == 0 ? random.Next(16, 40) * Mb : random.Next(1, 4096) * 64L, first, Math.Min(60, first + random.Next(6))));
            }

            long bestFit = CpuArenaPacker.Pack(bufs, 60, recentSpace: false);
            long bytes = CpuArenaPacker.Pack(bufs, 60, recentSpace);
            Assert.True(bytes <= bestFit + bestFit / CpuArenaPacker.MaxGrowthDivisor);
            foreach (var a in bufs)
            {
                Assert.True(a.ArenaOffset >= 0 && a.ArenaOffset + a.Bytes <= bytes);
                foreach (var b in bufs)
                {
                    Assert.True(a == b || a.Last < b.First || b.Last < a.First
                        || a.ArenaOffset + a.Bytes <= b.ArenaOffset || b.ArenaOffset + b.Bytes <= a.ArenaOffset);
                }
            }
        }
    }
}
