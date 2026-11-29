namespace Sharplight.Cpu.Tests;

/// <summary><see cref="CpuThreadJob"/>: every item runs exactly once, split per participant or per last-level cache (#318).</summary>
public class CpuThreadJobTests
{
    [Theory]
    [InlineData(1, 1), InlineData(7, 1), InlineData(1000, 1)]
    [InlineData(1, 2), InlineData(3, 2), InlineData(98, 2), InlineData(1000, 2)]
    [InlineData(5, 8), InlineData(32, 8), InlineData(1000, 8)]
    public void RunsEveryItemOnce(int count, int caches)
    {
        // A pool of its own: CpuParallel's may be busy with other tests' loops.
        var pool = new CpuThreadPool(5, 0);
        for (int round = 0; round < 20; round++)
        {
            var hits = new int[count];
            pool.Run(count, 5, i => Interlocked.Increment(ref hits[i]), null, caches);
            Assert.All(hits, h => Assert.Equal(1, h));
        }
    }

    [Theory]
    [InlineData(1), InlineData(2), InlineData(8)]
    public void OneParticipantStealsEveryRange(int caches)
    {
        // Workers that never show up: the caller alone must still run all items, whichever cache it starts in.
        var hits = new int[100];
        var job = new CpuThreadJob(i => hits[i]++, hits.Length, 3, null, caches);
        job.Work(0);
        Assert.True(job.IsComplete);
        Assert.All(hits, h => Assert.Equal(1, h));
    }

    [Fact]
    public void CurrentCacheIsInRange()
    {
        int caches = CpuTopology.LastLevelCaches;
        Assert.True(caches >= 1);
        int current = CpuTopology.CurrentLastLevelCache();
        Assert.InRange(current, 0, caches - 1);
    }
}
