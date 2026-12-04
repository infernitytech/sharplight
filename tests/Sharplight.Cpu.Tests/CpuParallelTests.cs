using System.Diagnostics;

namespace Sharplight.Cpu.Tests;

/// <summary>The spinning worker pool behind <see cref="CpuParallel.For(int, Action{int})"/>: coverage, exceptions, nesting and concurrent callers.</summary>
[Collection(CpuThreadsCollection.Name)]
public class CpuParallelTests
{
    [Theory]
    [InlineData(1), InlineData(2), InlineData(7), InlineData(64), InlineData(1000)]
    public void EveryIndexRunsOnce(int n)
    {
        for (int repeat = 0; repeat < 50; repeat++)
        {
            var hits = new int[n];
            CpuParallel.For(n, i => Interlocked.Increment(ref hits[i]));
            Assert.All(hits, h => Assert.Equal(1, h));
        }
    }

    [Fact]
    public void ExceptionPropagatesAndPoolRecovers()
    {
        var ex = Assert.ThrowsAny<Exception>(() => CpuParallel.For(100, i =>
        {
            if (i == 37)
            {
                throw new InvalidOperationException("boom");
            }
        }));
        Assert.Contains("boom", ex is AggregateException a ? a.InnerExceptions[0].Message : ex.Message);
        var hits = new int[100];
        CpuParallel.For(100, i => Interlocked.Increment(ref hits[i]));
        Assert.All(hits, h => Assert.Equal(1, h));
    }

    [Fact]
    public void NestedCallsComplete()
    {
        var hits = new int[16 * 16];
        CpuParallel.For(16, i => CpuParallel.For(16, j => Interlocked.Increment(ref hits[i * 16 + j])));
        Assert.All(hits, h => Assert.Equal(1, h));
    }

    [Fact]
    public void ConcurrentCallersComplete()
    {
        var hits = new int[8, 200];
        Parallel.For(0, 8, c =>
        {
            for (int repeat = 0; repeat < 20; repeat++)
            {
                CpuParallel.For(10, i => Interlocked.Increment(ref hits[c, repeat * 10 + i]));
            }
        });
        foreach (int h in hits)
        {
            Assert.Equal(1, h);
        }
    }

    /// <summary>
    /// Bench (#615): overhead of one parallel loop of trivial items at several thread counts (best and median of many
    /// loops), with SHARPLIGHT_BENCH=1. On a many-CCD part this is the floor of every short parallel op of a CPU decode.
    /// </summary>
    [Fact]
    public void LoopOverheadTime()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        int saved = CpuParallel.Threads;
        try
        {
            var sink = new long[4096 * 16];
            foreach (int threads in new[] { 2, 7, 14, 28, 56, 112 })
            {
                if (threads > Math.Max(Environment.ProcessorCount, saved))
                {
                    continue;
                }

                CpuParallel.Threads = threads;
                foreach (int n in new[] { threads, threads * 4, 1024 })
                {
                    foreach (int spinNs in new[] { 0, 2000 })
                    {
                        var times = new double[2000];
                        for (int r = 0; r < times.Length; r++)
                        {
                            long t0 = Stopwatch.GetTimestamp();
                            CpuParallel.For(n, i =>
                            {
                                if (spinNs > 0)
                                {
                                    long s = Stopwatch.GetTimestamp(), until = s + Stopwatch.Frequency * spinNs * threads / n / 1_000_000_000;
                                    while (Stopwatch.GetTimestamp() < until)
                                    {
                                    }
                                }

                                sink[(i & 4095) * 16]++;
                            });
                            times[r] = Stopwatch.GetElapsedTime(t0).TotalMicroseconds;
                        }

                        Array.Sort(times);
                        Console.Error.WriteLine($"{threads,4} threads, {n,5} items, {spinNs / 1000.0,4:F1} us work/thread: best {times[0],7:F1} us, median {times[times.Length / 2],7:F1} us, p90 {times[times.Length * 9 / 10],7:F1} us");
                    }
                }
            }
        }
        finally
        {
            CpuParallel.Threads = saved;
        }
    }

    /// <summary>
    /// Bench (#615): one item per thread that reads a shared buffer of <c>kb</c> KiB, which the caller rewrites before every
    /// loop (or not). Shows what broadcasting freshly written activations costs across L3s.
    /// </summary>
    [Fact]
    public unsafe void BroadcastReadTime()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        int threads = CpuParallel.Threads;
        var sinks = new long[threads * 16];
        foreach (int kb in new[] { 0, 2, 8, 32 })
        {
            var buffer = GC.AllocateArray<long>(Math.Max(1, kb * 128), pinned: true);
            foreach (bool write in new[] { false, true })
            {
                var times = new double[1000];
                for (int r = 0; r < times.Length; r++)
                {
                    long t0 = Stopwatch.GetTimestamp();
                    if (write)
                    {
                        for (int j = 0; j < kb * 128; j += 8)
                        {
                            buffer[j] = r;
                        }
                    }

                    CpuParallel.For(threads, i =>
                    {
                        long sum = 0;
                        for (int j = 0; j < kb * 128; j += 8)
                        {
                            sum += buffer[j];
                        }

                        sinks[i * 16] += sum;
                    });
                    times[r] = Stopwatch.GetElapsedTime(t0).TotalMicroseconds;
                }

                Array.Sort(times);
                Console.Error.WriteLine($"{threads,4} threads, {kb,3} KiB shared, caller writes {write,5}: best {times[0],7:F1} us, median {times[times.Length / 2],7:F1} us");
            }
        }
    }

    /// <summary>#622: the pinning order lists every allowed CPU once, one thread per core before SMT siblings, and pinning a thread holds.</summary>
    [Fact]
    public void PinOrderCoversAllowedCpusAndPins()
    {
        Assert.SkipUnless(OperatingSystem.IsLinux(), "Linux only");
        var order = CpuTopology.PinOrder();
        Assert.SkipWhen(order is null, "no sysfs topology");
        string allowed = File.ReadLines("/proc/self/status").First(l => l.StartsWith("Cpus_allowed_list:", StringComparison.Ordinal))["Cpus_allowed_list:".Length..].Trim();
        Assert.Equal(CpuTopology.ParseList(allowed).Order(), order!.Select(o => o.Cpu).Order());
        Assert.Equal(CpuTopology.LastLevelCaches, order.Select(o => o.Cache).Distinct().Count());

        int target = order[^1].Cpu;
        int seen = -1;
        bool pinned = false;
        var thread = new Thread(() =>
        {
            pinned = CpuAffinity.SetCurrentThread([target]);
            Thread.Sleep(1);
            seen = Thread.GetCurrentProcessorId();
        });
        thread.Start();
        thread.Join();
        Assert.True(pinned);
        Assert.Equal(target, seen);
    }
}
