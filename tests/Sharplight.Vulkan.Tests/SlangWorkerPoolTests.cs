using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>Workers of <see cref="SlangWorkerPool"/> end when idle without losing jobs queued around their timeout (#640).</summary>
public sealed class SlangWorkerPoolTests
{
    [Fact]
    public void JobsQueuedWhileWorkersRetireAllRun()
    {
        var pool = new SlangWorkerPool(4, 0);
        const int Jobs = 20000;
        int done = 0;
        using var all = new CountdownEvent(Jobs);
        for (int i = 0; i < Jobs; i++)
        {
            pool.Enqueue(
                () =>
                {
                    Interlocked.Increment(ref done);
                    all.Signal();
                },
                _ => all.Signal());
            if (i % 7 == 0)
            {
                Thread.Yield();
            }
        }

        Assert.True(all.Wait(TimeSpan.FromSeconds(60)), $"{Jobs - all.CurrentCount} of {Jobs} jobs ran");
        Assert.Equal(Jobs, done);
        SpinWait.SpinUntil(() => pool.Workers == 0, TimeSpan.FromSeconds(10));
        Assert.Equal(0, pool.Workers);
    }

    [Fact]
    public void SessionsBelongToWorkers()
    {
        Assert.Throws<InvalidOperationException>(() => SlangWorkerPool.Session);
    }
}
