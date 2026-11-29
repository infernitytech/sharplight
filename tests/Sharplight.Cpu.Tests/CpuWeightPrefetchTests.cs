namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="CpuWeightPrefetch"/> (#306): the window over the weight-heavy steps' weights moves with the steps, stays within its
/// budget and is consumed by the claims of parallel loops.
/// </summary>
public unsafe class CpuWeightPrefetchTests
{
    private const long Mb = 1 << 20;

    [Fact]
    public void WindowFollowsTheSteps()
    {
        byte* mem = (byte*)Mem.Alloc(7 * Mb, true);
        try
        {
            // steps: 1 MB, small (ignored), none, 2 MB, 4 MB
            CpuOp[] ops =
            [
                new StreamedWeightsOp((nint)mem, Mb),
                new StreamedWeightsOp((nint)(mem + Mb), CpuWeightPrefetch.MinStepBytes - 64),
                new StreamedWeightsOp(0, 0),
                new StreamedWeightsOp((nint)(mem + Mb), 2 * Mb),
                new StreamedWeightsOp((nint)(mem + 3 * Mb), 4 * Mb),
            ];
            Assert.Null(CpuWeightPrefetch.Create(ops, 7 * Mb, 4096));
            var pf = CpuWeightPrefetch.Create(ops, 2 * Mb, 64 * 1024)!;
            Assert.Equal(7 * Mb, pf.Bytes);
            pf.Reset();
            pf.Enter(0);
            Assert.Equal(Mb, pf.Cursor);           // the step's own weights are skipped
            Assert.Equal(3 * Mb, pf.Limit);        // budget ahead of the next steps' weights
            for (int i = 0; i < 100; i++)
            {
                pf.Pump();
            }

            Assert.Equal(3 * Mb, pf.Cursor);       // stops at the window's end
            pf.Enter(1);
            pf.Enter(2);
            Assert.Equal(3 * Mb, pf.Limit);
            pf.Enter(3);
            Assert.Equal(5 * Mb, pf.Limit);
            Assert.Equal(3 * Mb, pf.Cursor);       // already ahead of step 3's successors
            pf.Enter(4);
            Assert.Equal(7 * Mb, pf.Limit);
            Assert.Equal(7 * Mb, pf.Cursor);       // nothing after the last step
            pf.Reset();
            Assert.Equal(0, pf.Cursor);
        }
        finally
        {
            Mem.Free(mem);
        }
    }

    [Fact]
    public void PoolJobsPumpThePrefetch()
    {
        byte* mem = (byte*)Mem.Alloc(8 * Mb, true);
        try
        {
            CpuOp[] ops = [new StreamedWeightsOp((nint)mem, Mb), new StreamedWeightsOp((nint)(mem + Mb), 7 * Mb)];
            const int slice = 16 * 1024;
            var pf = CpuWeightPrefetch.Create(ops, 4 * Mb, slice)!;
            pf.Reset();
            pf.Enter(0);
            // A pool of its own: CpuParallel's may be busy with other tests' loops (which then run on Parallel.For, unpumped).
            var pool = new CpuThreadPool(3, 0);
            long sum = 0;
            pool.Run(1024, 3, i => Interlocked.Add(ref sum, i), pf);
            Assert.Equal(1023L * 1024 / 2, sum);
            // 1024 items in batches of 1024 / (4 * 8) = 32: 32 claims of one slice each.
            Assert.Equal(Mb + 32 * slice, pf.Cursor);
        }
        finally
        {
            Mem.Free(mem);
        }
    }
}
