using System.Runtime.InteropServices;

namespace Sharplight.Runtime;

/// <summary>
/// Paging hints for memory-mapped weight files (Linux and Android <c>madvise</c>; nothing elsewhere). Only hints: an address range the kernel refuses is
/// left to ordinary page faults.
/// </summary>
internal static unsafe partial class MappedMemory
{
    private const int WillNeedAdvice = 3;
    /// <summary><c>MADV_POPULATE_READ</c> (Linux 5.14): reads the range in and maps its pages, reporting I/O errors instead of raising SIGBUS.</summary>
    private const int PopulateReadAdvice = 22;

    [LibraryImport("libc", EntryPoint = "madvise")]
    private static partial int Advise(nint address, nuint length, int advice);

    /// <summary>Whether the hints do anything on this platform.</summary>
    public static bool IsSupported { get; } = OperatingSystem.IsLinux() || OperatingSystem.IsAndroid();

    /// <summary>
    /// Starts reading exactly the pages of the range that are not in the page cache, without waiting. Unlike a page fault it reads nothing
    /// around them: a fault reads up to the file system's whole read-ahead window (4 MiB on btrfs) for one row of a table.
    /// </summary>
    public static void WillNeed(void* start, long bytes) => AdviseRange(start, bytes, WillNeedAdvice);

    /// <summary>Reads the range into the page cache and maps it, waiting for the reads. False when the kernel refuses (older than 5.14, or an I/O error).</summary>
    public static bool Populate(void* start, long bytes) => AdviseRange(start, bytes, PopulateReadAdvice);

    private static bool AdviseRange(void* start, long bytes, int advice)
    {
        if (!IsSupported || bytes <= 0)
        {
            return false;
        }

        nint page = Environment.SystemPageSize;
        nint first = (nint)start & ~(page - 1);
        nint end = ((nint)start + (nint)bytes + page - 1) & ~(page - 1);
        return Advise(first, (nuint)(end - first), advice) == 0;
    }
}
