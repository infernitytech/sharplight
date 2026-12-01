using System.Runtime.InteropServices;

namespace Sharplight.Cpu;

/// <summary>The host's memory on macOS: the Mach virtual memory statistics and the <c>hw.memsize</c> sysctl. Null on other systems.</summary>
internal static unsafe partial class MacMemory
{
    /// <summary>Words of <c>vm_statistics64</c> (<c>HOST_VM_INFO64_COUNT</c>, revision 1, which every 64-bit macOS fills).</summary>
    internal const int StatisticsWords = 38;

    private const string Library = "/usr/lib/libSystem.B.dylib";
    private const int HostVmInfo64 = 4;

    // Word offsets in vm_statistics64: four page counts, nine 64-bit event counters, then purgeable_count.
    private const int FreeCount = 0;
    private const int InactiveCount = 2;
    private const int PurgeableCount = 22;

    // Every mach_host_self() call adds a reference to the port; one is kept for the process.
    private static uint s_host;

    /// <summary>The installed memory in bytes; null when unknown.</summary>
    public static long? Total()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return null;
        }

        try
        {
            long value = 0;
            nuint size = sizeof(long);
            return SysctlByName("hw.memsize", &value, &size, null, 0) == 0 && size == sizeof(long) && value > 0 ? value : null;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>The memory that can be allocated without swapping or compressing other applications' memory, in bytes; null when unknown.</summary>
    public static long? Available()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return null;
        }

        try
        {
            if (s_host == 0)
            {
                s_host = MachHostSelf();
            }

            nuint pageSize = 0;
            uint* statistics = stackalloc uint[StatisticsWords];
            uint count = StatisticsWords;
            if (HostPageSize(s_host, &pageSize) != 0 || pageSize == 0 || HostStatistics64(s_host, HostVmInfo64, statistics, &count) != 0)
            {
                return null;
            }

            return AvailableBytes(new ReadOnlySpan<uint>(statistics, (int)Math.Min(count, StatisticsWords)), (long)pageSize);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>
    /// Free, inactive and purgeable pages of a <c>vm_statistics64</c>, in bytes. The speculative pages (read ahead, not used yet) are part
    /// of <c>free_count</c>, so they are not added again. Null when the statistics are too short.
    /// </summary>
    /// <param name="statistics">The words of the structure.</param>
    /// <param name="pageSize">The kernel's page size in bytes.</param>
    internal static long? AvailableBytes(ReadOnlySpan<uint> statistics, long pageSize) => statistics.Length <= PurgeableCount
        ? null
        : ((long)statistics[FreeCount] + statistics[InactiveCount] + statistics[PurgeableCount]) * pageSize;

    [LibraryImport(Library, EntryPoint = "sysctlbyname", StringMarshalling = StringMarshalling.Utf8)]
    private static partial int SysctlByName(string name, void* value, nuint* size, void* newValue, nuint newSize);

    [LibraryImport(Library, EntryPoint = "mach_host_self")]
    private static partial uint MachHostSelf();

    [LibraryImport(Library, EntryPoint = "host_page_size")]
    private static partial int HostPageSize(uint host, nuint* pageSize);

    [LibraryImport(Library, EntryPoint = "host_statistics64")]
    private static partial int HostStatistics64(uint host, int flavor, uint* statistics, uint* count);
}
