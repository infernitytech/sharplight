using System.Runtime.InteropServices;

namespace Sharplight.Shaders;

/// <summary>
/// Returns freed native heap memory to the operating system. glibc keeps what a thread's malloc arena freed (a Slang global session
/// frees ~190 MB in many small blocks) unless asked; elsewhere this does nothing.
/// </summary>
internal static partial class NativeHeap
{
    private static bool s_unavailable;

    /// <summary>Calls glibc's <c>malloc_trim(0)</c> on Linux; a no-op elsewhere or without glibc (musl).</summary>
    public static void Trim()
    {
        if (!OperatingSystem.IsLinux() || Volatile.Read(ref s_unavailable))
        {
            return;
        }

        try
        {
            MallocTrim(0);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            Volatile.Write(ref s_unavailable, true);
        }
    }

    [LibraryImport("libc", EntryPoint = "malloc_trim")]
    private static partial int MallocTrim(nuint pad);
}
