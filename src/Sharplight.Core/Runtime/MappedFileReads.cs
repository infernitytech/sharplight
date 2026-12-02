using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Sharplight.Runtime;

/// <summary>
/// Bringing pieces of a memory-mapped file into memory at the disk's sequential speed on macOS (#932, #937): a plain file read of the piece
/// into a scratch buffer fills the page cache with large reads, then one byte per page is touched (soft faults that only map the cached
/// pages). Faulting a mapping alone reads one small read-ahead cluster at a time: 0.8-1.6 GB/s on the Mac mini's 3.3 GB/s disk.
/// </summary>
/// <remarks>
/// Used by <see cref="MappedWeightWarmup"/> (CPU segments) and, as linked source, by the Metal provider's <c>MappedFilePrefault</c>.
/// </remarks>
internal static unsafe partial class MappedFileReads
{
    /// <summary>The piece size both use: reads of 8 MiB reach the Mac mini's disk speed.</summary>
    public const long PieceBytes = 8L << 20;

    /// <summary>File reads in flight: 2-6 measured alike on the Mac mini's SSD, 12 lost 10 %.</summary>
    public const int Readers = 4;

    [LibraryImport("libc", EntryPoint = "mincore", SetLastError = false)]
    private static partial int MinCore(nint address, nuint length, byte* vector);

    /// <summary>Opens <paramref name="path"/> for reading, or returns null when it cannot be opened.</summary>
    public static SafeFileHandle? TryOpen(string? path)
    {
        if (string.IsNullOrEmpty(path))
        {
            return null;
        }

        try
        {
            return File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>
    /// Whether every page of the range is in memory (<c>mincore</c>; false when it fails or the range spans more than 2048 pages, so the
    /// range is read). <paramref name="data"/> need not be page-aligned.
    /// </summary>
    public static bool IsCached(byte* data, long length, long page)
    {
        const int MaxPages = 2048;
        if (length <= 0)
        {
            return true;
        }

        nint first = (nint)data & ~(nint)(page - 1);
        long span = (nint)data + length - first;
        long pages = (span + page - 1) / page;
        if (pages > MaxPages)
        {
            return false;
        }

        byte* vector = stackalloc byte[MaxPages];
        if (MinCore(first, (nuint)span, vector) != 0)
        {
            return false;
        }

        for (long p = 0; p < pages; p++)
        {
            if ((vector[p] & 1) == 0)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>The bytes of [<paramref name="data"/>, + <paramref name="length"/>) whose pages are in memory (<c>mincore</c>; 0 where it fails).</summary>
    public static long ResidentBytes(byte* data, long length, long page)
    {
        const int MaxPages = 4096;
        if (length <= 0)
        {
            return 0;
        }

        nint first = (nint)data & ~(nint)(page - 1);
        long end = (nint)data + length;
        byte* vector = stackalloc byte[MaxPages];
        long resident = 0;
        for (nint at = first; at < end; at += (nint)(MaxPages * page))
        {
            long span = Math.Min(MaxPages * page, end - at);
            if (MinCore(at, (nuint)span, vector) != 0)
            {
                continue;
            }

            long pages = (span + page - 1) / page;
            for (long p = 0; p < pages; p++)
            {
                if ((vector[p] & 1) != 0)
                {
                    long from = Math.Max(at + p * page, (nint)data), to = Math.Min(at + (p + 1) * page, end);
                    resident += to - from;
                }
            }
        }

        return resident;
    }

    /// <summary>Reads a piece into the scratch buffer (only to fill the page cache); a short or failed read leaves the rest to the page faults.</summary>
    public static void ReadPiece(SafeFileHandle file, long offset, Span<byte> scratch)
    {
        try
        {
            while (!scratch.IsEmpty)
            {
                int n = RandomAccess.Read(file, scratch, offset);
                if (n <= 0)
                {
                    return;
                }

                scratch = scratch[n..];
                offset += n;
            }
        }
        catch (IOException)
        {
            // The touch afterwards faults the pages in (and raises the error there if the mapping cannot be read either).
        }
    }

    /// <summary>Reads one byte per page of [<paramref name="data"/>, + <paramref name="length"/>).</summary>
    public static void Touch(byte* data, long length, long page)
    {
        if (length <= 0)
        {
            return;
        }

        long sum = 0;
        long first = page - ((nint)data & (nint)(page - 1));
        sum += data[0];
        for (long p = first; p < length; p += page)
        {
            sum += data[p];
        }

        GC.KeepAlive(sum);
    }
}
