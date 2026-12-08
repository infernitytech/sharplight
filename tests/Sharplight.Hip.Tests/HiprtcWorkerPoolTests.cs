using System.Diagnostics;

namespace Sharplight.Hip.Tests;

/// <summary>
/// hiprtc in worker processes (#2399, <see cref="HiprtcWorkerPool"/>): the same code objects as in process, hiprtc's log for rejected
/// sources, compiles in parallel processes, a dead worker replaced. Skipped without hiprtc or without the worker program (built on Linux).
/// </summary>
public sealed class HiprtcWorkerPoolTests
{
    private const string Kernel = "extern \"C\" __global__ void k(float* y) { y[threadIdx.x] = y[threadIdx.x] * 2.0f + 1.0f; }\n";

    private static readonly string[] s_options = HiprtcTranslator.Options("gfx1100");

    private static void RequireWorker()
    {
        HipTestEnvironment.RequireHiprtc();
        Assert.SkipWhen(HiprtcWorkerPool.FindWorker() is null, $"no {HiprtcWorkerPool.WorkerFileName} next to the tests (built on Linux from native/sharplight_hiprtc).");
    }

    [Fact]
    public void AWorkerCompilesTheCodeObjectOfThisProcess()
    {
        RequireWorker();
        var pool = new HiprtcWorkerPool(-1, 1);
        try
        {
            Assert.True(pool.TryCompile(Kernel, "k.hip", s_options, [], out byte[] code, out string log, out int result), pool.Statistics.Disabled);

            Assert.Equal(0, result);
            Assert.Empty(log);
            HipTestEnvironment.AssertAmdGpuElf(code);
            Assert.True(HipTestEnvironment.SameMachineCode(HiprtcTranslator.CompileInProcess(Kernel, "k.hip", s_options), code));
            Assert.Equal((1, 1, (string?)null), pool.Statistics);
        }
        finally
        {
            pool.Trim();
        }
    }

    [Fact]
    public void ARejectedSourceReturnsHiprtcsLog()
    {
        RequireWorker();
        var pool = new HiprtcWorkerPool(-1, 1);
        try
        {
            Assert.True(pool.TryCompile("extern \"C\" __global__ void k(float* y) { y[0] = undeclared_name; }\n", "bad.hip", s_options, [], out _, out string log, out int result));

            Assert.NotEqual(0, result);
            Assert.Contains("undeclared_name", log, StringComparison.Ordinal);

            // The worker stays usable.
            Assert.True(pool.TryCompile(Kernel, "k.hip", s_options, [], out byte[] code, out _, out result));
            Assert.Equal(0, result);
            HipTestEnvironment.AssertAmdGpuElf(code);
            Assert.Equal(1, pool.Statistics.Started);
        }
        finally
        {
            pool.Trim();
        }
    }

    [Fact]
    public void ConcurrentCompilesRunInSeveralProcesses()
    {
        RequireWorker();
        var pool = new HiprtcWorkerPool(-1, 4);
        try
        {
            var codes = new byte[8][];
            Parallel.For(0, codes.Length, new ParallelOptions { MaxDegreeOfParallelism = 4, CancellationToken = TestContext.Current.CancellationToken }, i =>
            {
                Assert.True(pool.TryCompile(Kernel.Replace("1.0f", $"{i}.0f", StringComparison.Ordinal), $"k{i}.hip", s_options, [], out codes[i], out _, out int result));
                Assert.Equal(0, result);
            });

            Assert.All(codes, code => HipTestEnvironment.AssertAmdGpuElf(code));
            var (started, compiled, disabled) = pool.Statistics;
            Assert.Null(disabled);
            Assert.Equal(8, compiled);
            Assert.InRange(started, 2, 4);
        }
        finally
        {
            pool.Trim();
        }
    }

    [Fact]
    public void ADeadWorkerIsReplaced()
    {
        RequireWorker();
        var pool = new HiprtcWorkerPool(-1, 1);
        try
        {
            Assert.True(pool.TryCompile(Kernel, "k.hip", s_options, [], out _, out _, out _));
            using (var worker = Process.GetProcessById(Assert.Single(pool.IdleProcessIds())))
            {
                worker.Kill();
                worker.WaitForExit(TimeSpan.FromSeconds(10));
            }

            Assert.True(pool.TryCompile(Kernel, "k.hip", s_options, [], out byte[] code, out _, out int result));

            Assert.Equal(0, result);
            HipTestEnvironment.AssertAmdGpuElf(code);
            Assert.Equal(2, pool.Statistics.Started);
        }
        finally
        {
            pool.Trim();
        }
    }

    [Fact]
    public void NoProcessesCompilesInThisProcess()
    {
        var pool = new HiprtcWorkerPool(-1, 0);

        Assert.False(pool.TryCompile(Kernel, "k.hip", s_options, [], out _, out _, out _));
        Assert.Equal((0, 0, (string?)null), pool.Statistics);
    }

    [Fact]
    public void ANegativeProcessCountIsRejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new HipProvider(new HipProviderOptions { CompileProcesses = -1 }));
    }
}
