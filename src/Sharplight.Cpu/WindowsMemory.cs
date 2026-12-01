using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Sharplight.Cpu;

/// <summary>The host's memory on Windows: <c>GlobalMemoryStatusEx</c> within the limits of the process's job object. Null on other systems.</summary>
internal static unsafe partial class WindowsMemory
{
    // JOBOBJECT_BASIC_LIMIT_INFORMATION.LimitFlags.
    internal const uint LimitWorkingSet = 0x1;
    internal const uint LimitProcessMemory = 0x100;
    internal const uint LimitJobMemory = 0x200;

    private const int JobObjectExtendedLimitInformation = 9;
    private const int JobObjectMemoryUsageInformation = 28;

    /// <summary>The memory this process may use in bytes (installed memory, or the job's limit when smaller); null when unknown.</summary>
    public static long? Total() => Read()?.Total;

    /// <summary>The memory this process can still allocate in bytes (free physical memory, or what the job's limit leaves); null when unknown.</summary>
    public static long? Available() => Read()?.Available;

    /// <summary>Bounds the machine's figures by the job limits that <paramref name="flags"/> says are set, each less what counts against it.</summary>
    /// <param name="total">Installed memory.</param>
    /// <param name="available">Free physical memory.</param>
    /// <param name="flags">The job's LimitFlags; 0 without a job.</param>
    /// <param name="workingSet">The working set limit and the process's working set.</param>
    /// <param name="process">The process's commit limit and its committed bytes.</param>
    /// <param name="job">The job's commit limit and the committed bytes of all its processes.</param>
    internal static (long Total, long Available) Bound(long total, long available, uint flags, (long Limit, long Usage) workingSet,
        (long Limit, long Usage) process, (long Limit, long Usage) job)
    {
        foreach (var (flag, bound) in new[] { (LimitWorkingSet, workingSet), (LimitProcessMemory, process), (LimitJobMemory, job) })
        {
            if ((flags & flag) != 0 && bound.Limit > 0)
            {
                total = Math.Min(total, bound.Limit);
                available = Math.Min(available, Math.Max(0, bound.Limit - bound.Usage));
            }
        }

        return (total, Math.Min(total, available));
    }

    private static (long Total, long Available)? Read()
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }

        try
        {
            var status = new MemoryStatusEx { Length = (uint)sizeof(MemoryStatusEx) };
            if (GlobalMemoryStatusEx(&status) == 0 || status.TotalPhysical == 0)
            {
                return null;
            }

            // The null handle is the job of the calling process (the query fails without one).
            JobExtendedLimits limits = default;
            uint flags = QueryInformationJobObject(0, JobObjectExtendedLimitInformation, &limits, (uint)sizeof(JobExtendedLimits), null) != 0
                ? limits.LimitFlags
                : 0;
            if ((flags & (LimitWorkingSet | LimitProcessMemory | LimitJobMemory)) == 0)
            {
                return Bound((long)status.TotalPhysical, (long)status.AvailablePhysical, 0, default, default, default);
            }

            using var self = Process.GetCurrentProcess();
            // What the whole job has committed (JOBOBJECT_MEMORY_USAGE_INFORMATION: JobMemory, PeakJobMemoryUsed); before Windows 10 only
            // this process's share is known.
            ulong* usage = stackalloc ulong[2];
            long committed = self.PrivateMemorySize64;
            long jobCommitted = QueryInformationJobObject(0, JobObjectMemoryUsageInformation, usage, 2 * sizeof(ulong), null) != 0
                ? Clamp(usage[0])
                : committed;
            return Bound((long)status.TotalPhysical, (long)status.AvailablePhysical, flags,
                (Clamp(limits.MaximumWorkingSetSize), self.WorkingSet64), (Clamp(limits.ProcessMemoryLimit), committed),
                (Clamp(limits.JobMemoryLimit), jobCommitted));
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or InvalidOperationException
            or System.ComponentModel.Win32Exception)
        {
            return null;
        }
    }

    private static long Clamp(ulong bytes) => (long)Math.Min(bytes, long.MaxValue);

    [LibraryImport("kernel32", EntryPoint = "GlobalMemoryStatusEx")]
    private static partial int GlobalMemoryStatusEx(MemoryStatusEx* status);

    [LibraryImport("kernel32", EntryPoint = "QueryInformationJobObject")]
    private static partial int QueryInformationJobObject(nint job, int informationClass, void* information, uint length, uint* returned);

    /// <summary><c>MEMORYSTATUSEX</c>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct MemoryStatusEx
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhysical;
        public ulong AvailablePhysical;
        public ulong TotalPageFile;
        public ulong AvailablePageFile;
        public ulong TotalVirtual;
        public ulong AvailableVirtual;
        public ulong AvailableExtendedVirtual;
    }

    /// <summary><c>JOBOBJECT_EXTENDED_LIMIT_INFORMATION</c>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct JobExtendedLimits
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public nuint MinimumWorkingSetSize;
        public nuint MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public nuint Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
        public IoCounters Io;
        public nuint ProcessMemoryLimit;
        public nuint JobMemoryLimit;
        public nuint PeakProcessMemoryUsed;
        public nuint PeakJobMemoryUsed;
    }

    /// <summary><c>IO_COUNTERS</c> (six 64-bit counters).</summary>
    [InlineArray(6)]
    internal struct IoCounters
    {
        private ulong _first;
    }
}
