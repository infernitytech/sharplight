namespace Sharplight.Cpu.Tests;

/// <summary>
/// The CPU device's memory figures respect the container's memory limit (cgroup), which /proc/meminfo does not show: placement must
/// not offload more to host memory than the OOM killer allows.
/// </summary>
public class HostMemoryTests
{
    [Fact]
    public void MemoryFiguresStayWithinTheProcessLimit()
    {
        var provider = new CpuProvider();
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        // The process's cgroup v2 limit (containers), when there is one at the root of its hierarchy.
        const string limitFile = "/sys/fs/cgroup/memory.max";
        if (File.Exists(limitFile) && long.TryParse(File.ReadAllText(limitFile).Trim(), out long limit))
        {
            Assert.True(device.Info.TotalMemory <= limit, $"total {device.Info.TotalMemory} exceeds the cgroup limit {limit}");
            Assert.True(device.AvailableMemory <= limit, $"available {device.AvailableMemory} exceeds the cgroup limit {limit}");
        }

        Assert.InRange(device.AvailableMemory, 0, device.Info.TotalMemory);
    }

    [Fact]
    public void ActiveAndInactiveFileCacheBothCountAsReclaimable()
    {
        // A pod whose usage is mostly the cache of model files just read: 44 GB on the active list, 9 GB inactive, 1 GB dirty.
        var v2 = new Dictionary<string, long> { ["active_file"] = 44L << 30, ["inactive_file"] = 9L << 30, ["file_dirty"] = 1L << 30, ["file_writeback"] = 0 };
        Assert.Equal(52L << 30, Sharplight.Runtime.HostMemory.ReclaimableFileCache(key => v2.TryGetValue(key, out long value) ? value : null, cgroupV1: false));

        var v1 = new Dictionary<string, long> { ["total_active_file"] = 3L << 30, ["total_inactive_file"] = 2L << 30, ["total_writeback"] = 1L << 30 };
        Assert.Equal(4L << 30, Sharplight.Runtime.HostMemory.ReclaimableFileCache(key => v1.TryGetValue(key, out long value) ? value : null, cgroupV1: true));

        // Never negative, and nothing when the counters are missing.
        Assert.Equal(0, Sharplight.Runtime.HostMemory.ReclaimableFileCache(key => key == "file_dirty" ? 5 : null, cgroupV1: false));
    }

    [Fact]
    public void QueryMemoryIsKnownOnTheSupportedSystems()
    {
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS() && !OperatingSystem.IsWindows())
        {
            return;
        }

        var provider = new CpuProvider();
        var host = provider.GetDevices()[0];
        var memory = Assert.NotNull(provider.QueryMemory(host));
        Assert.True(memory.IsExact);
        Assert.Equal(host.TotalMemory, memory.Total);

        // Something runs on the machine (at least this process), so the free memory is never the installed memory.
        Assert.InRange(memory.Available, 1, memory.Total - 1);
    }

    [Fact]
    public void MacAvailableMemoryIsTheFreeInactiveAndPurgeablePages()
    {
        // vm_statistics64: free 0, active 1, inactive 2, wired 3, nine 64-bit counters, purgeable 22, speculative 23 (part of free).
        var statistics = new uint[MacMemory.StatisticsWords];
        (statistics[0], statistics[1], statistics[2], statistics[3], statistics[22], statistics[23]) = (100, 5000, 2000, 3000, 30, 7);
        Assert.Equal(2130 * 16384L, MacMemory.AvailableBytes(statistics, 16384));

        // More than 32 bits of bytes and of pages.
        (statistics[0], statistics[2]) = (uint.MaxValue, uint.MaxValue);
        Assert.Equal(((2L * uint.MaxValue) + 30) * 16384, MacMemory.AvailableBytes(statistics, 16384));
        Assert.Null(MacMemory.AvailableBytes(new uint[22], 16384));
    }

    [Fact]
    public void WindowsFiguresStayWithinTheJobLimitsThatAreSet()
    {
        const long GiB = 1L << 30;
        var set = (Limit: 6 * GiB, Usage: 1 * GiB);
        var process = (Limit: 4 * GiB, Usage: 1 * GiB);
        var job = (Limit: 5 * GiB, Usage: 4 * GiB);

        // No flag: the limits are not set, whatever the fields hold.
        Assert.Equal((16 * GiB, 8 * GiB), WindowsMemory.Bound(16 * GiB, 8 * GiB, 0, set, process, job));
        Assert.Equal((6 * GiB, 5 * GiB), WindowsMemory.Bound(16 * GiB, 8 * GiB, WindowsMemory.LimitWorkingSet, set, process, job));
        Assert.Equal((4 * GiB, 3 * GiB), WindowsMemory.Bound(16 * GiB, 8 * GiB, WindowsMemory.LimitProcessMemory, set, process, job));
        Assert.Equal((4 * GiB, 1 * GiB), WindowsMemory.Bound(16 * GiB, 8 * GiB, WindowsMemory.LimitProcessMemory | WindowsMemory.LimitJobMemory, set, process, job));

        // The machine is fuller than the limit, and a job beyond its limit has nothing left.
        Assert.Equal((4 * GiB, 2 * GiB), WindowsMemory.Bound(16 * GiB, 2 * GiB, WindowsMemory.LimitProcessMemory, set, process, job));
        Assert.Equal((5 * GiB, 0L), WindowsMemory.Bound(16 * GiB, 8 * GiB, WindowsMemory.LimitJobMemory, set, process, (5 * GiB, 6 * GiB)));
    }

    [Fact]
    public unsafe void WindowsStructuresHaveTheirNativeSize()
    {
        Assert.Equal(64, sizeof(WindowsMemory.MemoryStatusEx));
        if (sizeof(nint) == 8)
        {
            Assert.Equal(144, sizeof(WindowsMemory.JobExtendedLimits));
        }
    }
}
