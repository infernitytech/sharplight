namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="CpuTopology"/>: Linux CPU lists, and the Winograd batch rule that depends on whether the process's CPUs share one
/// last-level cache (#289).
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
    public void AutoWinogradBatchFollowsTierAndTopology()
    {
        var prev = WinogradConvOp.Policy;
        WinogradConvOp.Policy = "auto";
        try
        {
            int expected = !CpuIsa.Use512 ? WinogradConvOp.AutoMinBatch
                : CpuTopology.SingleLastLevelCache ? WinogradConvOp.AutoMinBatch512 : int.MaxValue;
            Assert.Equal(expected, WinogradConvOp.MinBatch);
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
        Assert.True(CpuTopology.SingleLastLevelCache);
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
}
