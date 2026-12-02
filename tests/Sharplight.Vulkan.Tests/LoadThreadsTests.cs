using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <see cref="LoadThreads"/> (#386): the work of a model load runs on threads of its own, never on the host's thread pool, propagates
/// the first failure and cannot deadlock on its bound when loops nest. Needs no GPU.
/// </summary>
public sealed class LoadThreadsTests
{
    [Fact]
    public async Task ForEach_runs_every_item_off_the_thread_pool()
    {
        var items = Enumerable.Range(0, 100).ToArray();
        int sum = 0;
        int onPool = 0;
        await LoadThreads.ForEachAsync(items, 8, i =>
        {
            Interlocked.Add(ref sum, i);
            if (Thread.CurrentThread.IsThreadPoolThread)
            {
                Interlocked.Increment(ref onPool);
            }
        }, TestContext.Current.CancellationToken);
        Assert.Equal(items.Sum(), sum);
        Assert.Equal(0, onPool);
    }

    [Fact]
    public async Task ForEach_blocking_bodies_do_not_grow_the_thread_pool()
    {
        int before = ThreadPool.ThreadCount;
        using var release = new ManualResetEventSlim();
        var run = LoadThreads.ForEachAsync(Enumerable.Range(0, 64).ToArray(), 32, _ => release.Wait(), CancellationToken.None);
        await Task.Delay(1500, TestContext.Current.CancellationToken);
        int during = ThreadPool.ThreadCount;
        release.Set();
        await run;
        // Other tests of the run use the pool too, so allow some growth; blocked Parallel.ForEach bodies grew it by one thread per body.
        Assert.True(during - before < 16, $"thread pool grew from {before} to {during} threads");
    }

    [Fact]
    public async Task ForEach_runs_in_parallel_when_the_scheduler_has_an_idle_thread()
    {
        // Leaves an idle thread on the scheduler: a burst of tasks queued behind it must still start threads of their own.
        await LoadThreads.ForEachAsync([0], 1, _ => { }, CancellationToken.None);
        await Task.Delay(100, TestContext.Current.CancellationToken);
        int concurrent = 0;
        int peak = 0;
        await LoadThreads.ForEachAsync(Enumerable.Range(0, 32).ToArray(), 8, _ =>
        {
            int now = Interlocked.Increment(ref concurrent);
            int seen;
            while ((seen = Volatile.Read(ref peak)) < now && Interlocked.CompareExchange(ref peak, now, seen) != seen)
            {
            }

            Thread.Sleep(50);
            Interlocked.Decrement(ref concurrent);
        }, CancellationToken.None);
        Assert.True(peak >= Math.Min(4, Environment.ProcessorCount), $"peak concurrency {peak} of 8");
    }

    [Fact]
    public async Task ForEach_faults_with_the_first_exception_and_stops_starting_items()
    {
        int started = 0;
        var run = LoadThreads.ForEachAsync(Enumerable.Range(0, 1000).ToArray(), 2, i =>
        {
            Interlocked.Increment(ref started);
            if (i == 3)
            {
                throw new InvalidOperationException("kernel 3");
            }

            Thread.Sleep(1);
        }, CancellationToken.None);
        var e = await Assert.ThrowsAsync<InvalidOperationException>(() => run);
        Assert.Equal("kernel 3", e.Message);
        Assert.True(Volatile.Read(ref started) < 1000);
    }

    [Fact]
    public async Task ForEach_is_cancelled_by_its_token()
    {
        // Items after 5 wait until the cancel happened: otherwise the other worker can drain the whole list while the one on item 5
        // is preempted before cancelling, and the loop rightly completes (every item ran) (#675). Items before 5 must not wait, or
        // both workers could block on items that come before the cancelling one.
        using var cts = new CancellationTokenSource();
        using var cancelled = new ManualResetEventSlim();
        var run = LoadThreads.ForEachAsync(Enumerable.Range(0, 1000).ToArray(), 2, i =>
        {
            if (i == 5)
            {
                cts.Cancel();
                cancelled.Set();
            }
            else if (i > 5)
            {
                Assert.True(cancelled.Wait(TimeSpan.FromSeconds(30)), "item 5 never cancelled");
            }
        }, cts.Token);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => run);
    }

    [Fact]
    public void Nested_loops_on_the_bounded_scheduler_complete_off_the_pool()
    {
        long sum = 0;
        int onPool = 0;
        var outer = new Thread(() =>
        {
            Parallel.For(0, 4 * Environment.ProcessorCount, LoadThreads.Options, i =>
            {
                Parallel.For(0, 64L, LoadThreads.Options, j =>
                {
                    Interlocked.Add(ref sum, j);
                    if (Thread.CurrentThread.IsThreadPoolThread)
                    {
                        Interlocked.Increment(ref onPool);
                    }
                });
            });
        });
        outer.Start();
        Assert.True(outer.Join(TimeSpan.FromSeconds(60)), "nested loops deadlocked");
        Assert.Equal(4L * Environment.ProcessorCount * (63 * 64 / 2), sum);
        Assert.Equal(0, onPool);
    }
}
