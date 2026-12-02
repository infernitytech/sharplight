using System.Runtime.InteropServices;

namespace Sharplight.Shaders;

/// <summary>
/// Returns freed native heap memory to the operating system. The C allocators keep what was freed (a Slang global session frees
/// ~190 MB in many small blocks: glibc in the thread's malloc arena, macOS in its "Malloc Small" regions) unless asked (#640).
/// </summary>
internal static partial class NativeHeap
{
    private static bool s_unavailable;

    /// <summary>
    /// Linux: glibc's <c>malloc_trim(0)</c>; macOS: <c>malloc_zone_pressure_relief(NULL, 0)</c> (every zone); Windows: the CRT's
    /// <c>_heapmin()</c>. A no-op where the call does not exist (musl, other systems). macOS's xzone malloc (the default of current
    /// releases) returns nothing to it: freed spans wait in the kernel's deferred-reclaim ring until memory runs short, unless the
    /// process started with <c>MallocSpaceEfficient=1</c> (#809).
    /// </summary>
    public static void Trim()
    {
        if (Volatile.Read(ref s_unavailable))
        {
            return;
        }

        try
        {
            if (OperatingSystem.IsLinux())
            {
                MallocTrim(0);
            }
            else if (OperatingSystem.IsMacOS() || OperatingSystem.IsMacCatalyst())
            {
                MallocZonePressureRelief(0, 0);
            }
            else if (OperatingSystem.IsWindows())
            {
                HeapMin();
            }
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            Volatile.Write(ref s_unavailable, true);
        }
    }

    [LibraryImport("libc", EntryPoint = "malloc_trim")]
    private static partial int MallocTrim(nuint pad);

    [LibraryImport("/usr/lib/libSystem.dylib", EntryPoint = "malloc_zone_pressure_relief")]
    private static partial nuint MallocZonePressureRelief(nint zone, nuint goal);

    [LibraryImport("ucrtbase", EntryPoint = "_heapmin")]
    private static partial int HeapMin();
}
