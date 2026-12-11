using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Best-effort host description read from <c>/proc</c> (Linux), <c>sysctl</c> and the Mach statistics (macOS, <see cref="MacMemory"/>) or
/// the Win32 memory status (Windows, <see cref="WindowsMemory"/>); every query degrades to a neutral value elsewhere.
/// </summary>
internal static unsafe partial class HostCpuInfo
{
    /// <summary>The processor model name, or "{architecture} CPU" when unknown.</summary>
    public static string ModelName()
    {
        string? name = OperatingSystem.IsMacOS() ? SysctlString("machdep.cpu.brand_string") : ReadCpuInfoField("model name");
        return name ?? $"{RuntimeInformation.ProcessArchitecture} CPU";
    }

    /// <summary>The processor vendor id, or an empty string when unknown.</summary>
    public static string Vendor() => ReadCpuInfoField("vendor_id") ?? "";

    /// <summary>
    /// Host memory this process may use, in bytes: the smaller of the machine's memory and the memory limit of its control group
    /// (containers: <c>free</c> and /proc/meminfo show the whole machine, the OOM killer enforces the cgroup limit; Windows: of its job object). Null when unknown.
    /// </summary>
    public static long? TotalMemory()
    {
        if (OperatingSystem.IsMacOS())
        {
            return MacMemory.Total();
        }

        if (OperatingSystem.IsWindows())
        {
            return WindowsMemory.Total();
        }

        return HostMemory.Total();
    }

    /// <summary>
    /// Host memory this process can still allocate, in bytes: /proc/meminfo's MemAvailable, bounded by what the control group's limit
    /// leaves (<see cref="HostMemory.Available"/>, shared with GPUs on unified memory);
    /// macOS: the free, inactive and purgeable pages; Windows: the free physical memory within the job object's limit. Null when unknown.
    /// </summary>
    public static long? AvailableMemory()
    {
        if (OperatingSystem.IsMacOS())
        {
            return MacMemory.Available();
        }

        if (OperatingSystem.IsWindows())
        {
            return WindowsMemory.Available();
        }

        return HostMemory.Available();
    }

    /// <summary>A string value of <c>sysctlbyname</c> (macOS), or null when it cannot be read.</summary>
    private static string? SysctlString(string name)
    {
        try
        {
            nuint size = 0;
            if (SysctlByName(name, null, &size, null, 0) != 0 || size == 0 || size > 4096)
            {
                return null;
            }

            byte* buffer = stackalloc byte[(int)size];
            if (SysctlByName(name, buffer, &size, null, 0) != 0)
            {
                return null;
            }

            string value = Encoding.UTF8.GetString(buffer, (int)size).TrimEnd('\0').Trim();
            return value.Length > 0 ? value : null;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>A 32-bit integer value of <c>sysctlbyname</c> (macOS, e.g. <c>hw.optional.arm.FEAT_SME</c>), or null when it cannot be read.</summary>
    internal static int? SysctlInt(string name)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return null;
        }

        try
        {
            int value = 0;
            nuint size = sizeof(int);
            return SysctlByName(name, &value, &size, null, 0) == 0 && size == sizeof(int) ? value : null;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    [LibraryImport("libc", EntryPoint = "sysctlbyname", StringMarshalling = StringMarshalling.Utf8)]
    private static partial int SysctlByName(string name, void* value, nuint* size, void* newValue, nuint newSize);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static string? ReadCpuInfoField(string field)
    {
        try
        {
            if (!File.Exists("/proc/cpuinfo"))
            {
                return null;
            }

            foreach (var line in File.ReadLines("/proc/cpuinfo"))
            {
                if (!line.StartsWith(field, StringComparison.Ordinal))
                {
                    continue;
                }

                int colon = line.IndexOf(':');
                if (colon >= 0)
                {
                    return line[(colon + 1)..].Trim();
                }
            }
        }
        catch
        {
            // Informational only: an unreadable /proc must not prevent the provider from working.
        }

        return null;
    }
}
