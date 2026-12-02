namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="CpuTopology"/>: Linux CPU lists, the last-level cache count, big.LITTLE performance cores (#32), and the Winograd batch rule (#289; since #318 it no
/// longer depends on whether the process's CPUs share one last-level cache).
/// </summary>
public class CpuTopologyTests
{
    [Theory]
    [InlineData("0", new[] { 0 })]
    [InlineData("0-3", new[] { 0, 1, 2, 3 })]
    [InlineData("0-1,16-17", new[] { 0, 1, 16, 17 })]
    [InlineData(" 5,7-8 ", new[] { 5, 7, 8 })]
    public void ParsesCpuLists(string list, int[] expected)
    {
        Assert.Equal(expected, CpuTopology.ParseList(list).ToArray());
    }

    [Fact]
    public void AutoWinogradBatchFollowsTheTier()
    {
        var prev = WinogradConvOp.Policy;
        WinogradConvOp.Policy = "auto";
        try
        {
            Assert.Equal(CpuIsa.Use512 ? WinogradConvOp.AutoMinBatch512 : WinogradConvOp.AutoMinBatch, WinogradConvOp.MinBatch);
        }
        finally
        {
            WinogradConvOp.Policy = prev;
        }
    }

    [Fact]
    public void OneCpuSharesItsOwnCache()
    {
        Assert.SkipUnless(OperatingSystem.IsLinux() && File.Exists("/sys/devices/system/cpu/cpu0/cache/index0/level"), "needs Linux sysfs cache info");
        string status = File.ReadAllText("/proc/self/status");
        bool pinnedToOne = status.Split('\n').Any(l => l.StartsWith("Cpus_allowed_list:", StringComparison.Ordinal) && !l.Contains(',') && !l.Contains('-'));
        Assert.SkipUnless(pinnedToOne, "run pinned to one CPU (taskset -c N) to check this");
        Assert.Equal(1, CpuTopology.LastLevelCaches);
        Assert.Equal(0, CpuTopology.CurrentLastLevelCache());
    }

    [Theory]
    [InlineData("32768K\n", 32L << 20)]
    [InlineData("1M", 1L << 20)]
    [InlineData("512", 512L)]
    [InlineData("x", 0L)]
    public void ParsesSysfsCacheSizes(string text, long expected)
    {
        Assert.Equal(expected, CpuTopology.ParseSize(text));
    }

    [Fact]
    public void LastLevelCacheSizeIsPositive()
    {
        Assert.True(CpuTopology.LastLevelCacheBytes > 0);
    }

    [Fact]
    public void PhoneBigCoresArePerformanceCores()
    {
        // Snapdragon 8 Gen 3 style: 2 little (A520), 5 big (A720 / A720 at a lower clock), 1 prime (X4).
        var capacities = new (int, long)[] { (0, 325), (1, 325), (2, 870), (3, 870), (4, 870), (5, 798), (6, 798), (7, 1024) };
        Assert.Equal(new[] { 2, 3, 4, 5, 6, 7 }, CpuTopology.SelectPerformanceCpus(capacities, CpuTopology.PerformanceCapacityShare));
    }

    [Fact]
    public void FrequenciesAlsoSeparateLittleCores()
    {
        // cpuinfo_max_freq in kHz when the kernel has no cpu_capacity (older Android kernels).
        // Snapdragon 865: 4x A55 at 1.8 GHz, 3x A77 at 2.42, 1x A77 at 2.84.
        var capacities = new (int, long)[] { (0, 1_804_800), (1, 1_804_800), (2, 1_804_800), (3, 1_804_800), (4, 2_419_200), (5, 2_419_200), (6, 2_419_200), (7, 2_841_600) };
        Assert.Equal(new[] { 4, 5, 6, 7 }, CpuTopology.SelectPerformanceCpus(capacities, CpuTopology.PerformanceFrequencyShare));
    }

    [Fact]
    public void EqualOrUnknownCapacitiesPreferNothing()
    {
        Assert.Null(CpuTopology.SelectPerformanceCpus(new (int, long)[] { (0, 1024), (1, 1024), (2, 1024) }, 0.5));
        Assert.Null(CpuTopology.SelectPerformanceCpus(new (int, long)[] { (0, 1024), (1, 0), (2, 400) }, 0.5));
        Assert.Null(CpuTopology.SelectPerformanceCpus(new (int, long)[] { (0, 1024) }, 0.5));
    }

    [Fact]
    public void PerformanceCpusAreAllowedCpus()
    {
        Assert.SkipUnless(CpuTopology.PerformanceCpus is not null, "needs a big.LITTLE processor with Linux / Android sysfs");
        Assert.InRange(CpuTopology.PerformanceCpus!.Length, 1, Environment.ProcessorCount - 1);
    }

    [Fact]
    public void DefaultThreadsAreThePerformanceCoresOnArm64Only()
    {
        int[] big = [2, 3, 4, 5, 6, 7];
        Assert.Equal(6, CpuParallel.DefaultThreads(System.Runtime.InteropServices.Architecture.Arm64, 8, big));
        Assert.Equal(8, CpuParallel.DefaultThreads(System.Runtime.InteropServices.Architecture.X64, 8, big));
        Assert.Equal(8, CpuParallel.DefaultThreads(System.Runtime.InteropServices.Architecture.Arm64, 8, null));
        // A process restricted to its big cores already: every allowed CPU is a performance core.
        Assert.Equal(4, CpuParallel.DefaultThreads(System.Runtime.InteropServices.Architecture.Arm64, 4, [0, 1, 2, 3]));
    }
}
