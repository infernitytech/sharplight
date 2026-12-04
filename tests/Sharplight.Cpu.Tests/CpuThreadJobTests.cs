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
            pool.Run(count, 5, i => Interlocked.Increment(ref hits[i]), caches);
            Assert.All(hits, h => Assert.Equal(1, h));
        }
    }

    [Theory]
    [InlineData(1), InlineData(2), InlineData(8)]
    public void OneParticipantStealsEveryRange(int caches)
    {
        // Workers that never show up: the caller alone must still run all items, whichever cache it starts in.
        var hits = new int[100];
        var job = new CpuThreadJob(i => hits[i]++, hits.Length, 3, caches);
        job.Work(0);
        Assert.True(job.IsComplete);
        Assert.All(hits, h => Assert.Equal(1, h));
    }

    [Fact]
    public void ReusedJobsRunEveryItemOnce()
    {
        // The pool reuses its jobs (#1525): back-to-back loops of different sizes, helper counts and cache splits, with no spinning between
        // them so workers are often still leaving the previous job, must each run every item exactly once; an exception does not leak into
        // the next loop.
        var pool = new CpuThreadPool(7, 50);
        var rng = new Random(1525);
        for (int round = 0; round < 3000; round++)
        {
            int count = rng.Next(1, 200);
            var hits = new int[count];
            pool.Run(count, rng.Next(0, 8), i => Interlocked.Increment(ref hits[i]), rng.Next(1, 4));
            Assert.All(hits, h => Assert.Equal(1, h));
            if (round % 500 == 0)
            {
                Assert.Throws<InvalidOperationException>(() => pool.Run(count, 7, _ => throw new InvalidOperationException()));
            }
        }
    }

    [Fact]
    public void ResetJobStartsOver()
    {
        // A finished job given a new, larger loop resets its counters (and grows them) instead of keeping the old progress.
        var job = new CpuThreadJob(_ => { }, 10, 1);
        job.Work(0);
        Assert.True(job.IsComplete);
        var hits = new int[1000];
        job.Reset(i => hits[i]++, hits.Length, 6, 2);
        Assert.False(job.IsComplete);
        Assert.Null(job.Error);
        job.Work(0);
        Assert.True(job.IsComplete);
        Assert.All(hits, h => Assert.Equal(1, h));
    }

    [Fact]
    public void LateWorkersDoNotEnterAnUnpublishedJob()
    {
        CpuThreadJob? current = null;
        var job = new CpuThreadJob();
        Assert.False(job.TryEnter(ref current));
        Assert.Equal(0, job.Users);
        current = job;
        Assert.True(job.TryEnter(ref current));
        Assert.Equal(1, job.Users);
        job.Leave();
        Assert.Equal(0, job.Users);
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
