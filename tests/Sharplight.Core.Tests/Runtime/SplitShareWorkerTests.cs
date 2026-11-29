using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>
/// The thread that runs a split pass's GPU share while the CPU share runs (<see cref="SplitShareWorker"/>, docs/benchmarks.md section 203):
/// the share runs off the calling thread and overlaps it, its exception surfaces at <see cref="SplitShareWorker.Wait"/>, and the worker runs
/// one share after another.
/// </summary>
public sealed class SplitShareWorkerTests
{
    [Fact]
    public void AShareRunsOnItsOwnThreadWhileTheCallerWorks()
    {
        using var worker = new SplitShareWorker();
        int caller = Environment.CurrentManagedThreadId;
        using var callerWorking = new ManualResetEventSlim();
        int ran = -1;
        bool overlapped = false;
        worker.Start(() =>
        {
            ran = Environment.CurrentManagedThreadId;
            overlapped = callerWorking.Wait(TimeSpan.FromSeconds(10));
        });

        callerWorking.Set();
        worker.Wait();
        Assert.NotEqual(caller, ran);
        Assert.True(overlapped);
    }

    [Fact]
    public void TheSharesExceptionSurfacesAtWait_AndTheWorkerRunsTheNextShare()
    {
        using var worker = new SplitShareWorker();
        worker.Start(() => throw new IOException("read failed"));
        Assert.Throws<IOException>(worker.Wait);

        int runs = 0;
        for (int i = 0; i < 3; i++)
        {
            worker.Start(() => runs++);
            worker.Wait();
        }

        Assert.Equal(3, runs);
        worker.Wait();
    }

    [Fact]
    public void StartingTwiceWithoutWaitThrows()
    {
        using var worker = new SplitShareWorker();
        using var release = new ManualResetEventSlim();
        worker.Start(() => release.Wait());
        Assert.Throws<InvalidOperationException>(() => worker.Start(() => { }));
        release.Set();
        worker.Wait();
    }
}
