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

        Assert.True(all.Wait(TimeSpan.FromSeconds(60), cancellationToken: TestContext.Current.CancellationToken), $"{Jobs - all.CurrentCount} of {Jobs} jobs ran");
        Assert.Equal(Jobs, done);
        SpinWait.SpinUntil(() => pool.Workers == 0, TimeSpan.FromSeconds(10));
        Assert.Equal(0, pool.Workers);
    }

    [Fact]
    public void Trim_ReleasesIdleSessionsAtOnce()
    {
        // Workers that would keep their sessions for a minute: Trim ends them now (#663, prepare keeps no compiler memory).
        var pool = new SlangWorkerPool(2, 60_000);
        using var done = new CountdownEvent(2);
        for (int i = 0; i < 2; i++)
        {
            pool.Enqueue(
                () =>
                {
                    _ = SlangWorkerPool.Session;
                    done.Signal();
                },
                _ => done.Signal());
        }

        Assert.True(done.Wait(TimeSpan.FromSeconds(60), cancellationToken: TestContext.Current.CancellationToken));
        SpinWait.SpinUntil(() => pool.LiveSessions == 2, TimeSpan.FromSeconds(10));
        Assert.True(pool.LiveSessions > 0);
        pool.Trim();
        Assert.Equal(0, pool.LiveSessions);
        SpinWait.SpinUntil(() => pool.Workers == 0, TimeSpan.FromSeconds(10));
        Assert.Equal(0, pool.Workers);

        // The pool works on after a trim.
        using var again = new ManualResetEventSlim();
        pool.Enqueue(again.Set, _ => again.Set());
        Assert.True(again.Wait(TimeSpan.FromSeconds(60), cancellationToken: TestContext.Current.CancellationToken));
    }

    [Fact]
    public void Shutdown_WaitsForRunningJobsAndFailsTheRest()
    {
        // Process exit (#853): no Slang work may run after Shutdown returns, and no waiter may hang on a queued compile.
        var pool = new SlangWorkerPool(1, 60_000);
        using var started = new ManualResetEventSlim();
        int finished = 0;
        pool.Enqueue(
            () =>
            {
                started.Set();
                Thread.Sleep(300);
                Volatile.Write(ref finished, 1);
            },
            _ => { });
        Assert.True(started.Wait(TimeSpan.FromSeconds(60), cancellationToken: TestContext.Current.CancellationToken));
        Exception? queuedError = null;
        bool queuedRan = false;
        pool.Enqueue(() => queuedRan = true, e => queuedError = e);

        Assert.True(pool.Shutdown(TimeSpan.FromSeconds(30)));
        Assert.Equal(1, Volatile.Read(ref finished));
        Assert.True(pool.IsShutDown);
        Assert.IsType<OperationCanceledException>(queuedError);

        Exception? laterError = null;
        bool laterRan = false;
        pool.Enqueue(() => laterRan = true, e => laterError = e);
        Assert.IsType<OperationCanceledException>(laterError);
        SpinWait.SpinUntil(() => pool.Workers == 0, TimeSpan.FromSeconds(10));
        Assert.Equal(0, pool.Workers);
        Assert.False(queuedRan);
        Assert.False(laterRan);
    }

    [Fact]
    public void Shutdown_ReturnsFalseWhenAJobOutlastsTheWait()
    {
        var pool = new SlangWorkerPool(1, 60_000);
        using var started = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        pool.Enqueue(
            () =>
            {
                started.Set();
                release.Wait();
            },
            _ => { });
        Assert.True(started.Wait(TimeSpan.FromSeconds(60), cancellationToken: TestContext.Current.CancellationToken));
        Assert.False(pool.Shutdown(TimeSpan.FromMilliseconds(50)));
        release.Set();
        Assert.True(pool.Shutdown(TimeSpan.FromSeconds(30)));
    }

    [Fact]
    public void SessionsBelongToWorkers()
    {
        Assert.Throws<InvalidOperationException>(() => SlangWorkerPool.Session);
    }
}
