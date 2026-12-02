using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
using Sharplight.Shaders;

namespace Sharplight.Metal;

/// <summary>
/// Brings a memory-mapped model file into memory before Metal wraps it (<see cref="MetalDevice.TryWrapMapping"/>), at the disk's
/// sequential speed: each 8 MiB piece is first read with a plain file read into a scratch buffer (large reads that fill the page cache),
/// then one byte per page of it is touched (soft faults that only map the cached pages). Touching alone faults the file in one small
/// read-ahead cluster at a time: 1.0-1.4 GB/s on the Mac mini's 3.3 GB/s disk (#932, docs/macos.md "Cold loads of large packages").
/// </summary>
/// <remarks>
/// Each piece is touched right after its read, so the pages are still cached when the file is larger than the free memory (reading the
/// whole file first and touching it afterwards read it twice there). Pieces whose pages are all in the page cache (<c>mincore</c>) are only
/// touched (reading them again cost a warm 4.9 GB load 170 ms instead of 60); pieces run on every load thread, at most four of them
/// reading. <c>SHARPLIGHT_MTL_PREFAULT_READ=0</c> touches only, as before #932.
/// </remarks>
internal static unsafe partial class MappedFilePrefault
{
    private const long PieceBytes = 8L << 20;

    /// <summary>File reads in flight: 2-6 measured alike on the Mac mini's SSD, 12 lost 10 %.</summary>
    private const int Readers = 4;

    [LibraryImport("libc", EntryPoint = "mincore", SetLastError = false)]
    private static partial int MinCore(nint address, nuint length, byte* vector);

    /// <summary>
    /// Faults [<paramref name="data"/>, + <paramref name="length"/>) in. With <paramref name="path"/> the range is
    /// [<paramref name="fileOffset"/>, + <paramref name="length"/>) of that file and is read through the file first; without it, or when the
    /// file cannot be opened, the pages are only touched.
    /// </summary>
    /// <returns>True when pieces of the range were read through the file (false: only touched, also when all of it was cached).</returns>
    public static bool Run(byte* data, long length, string? path, long fileOffset, long page)
    {
        SafeFileHandle? file = null;
        if (DiagnosticSwitches.PrefaultRead && !string.IsNullOrEmpty(path) && fileOffset >= 0)
        {
            try
            {
                file = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                file = null;
            }
        }

        using (file)
        using (var readers = new SemaphoreSlim(Readers))
        {
            long pieces = (length + PieceBytes - 1) / PieceBytes;
            int read = 0;
            Parallel.For(0L, pieces, LoadThreads.Options, () => (nint)0, (piece, _, scratch) =>
            {
                long start = piece * PieceBytes;
                long bytes = Math.Min(PieceBytes, length - start);
                if (file is not null && !IsCached(data + start, bytes, page))
                {
                    if (scratch == 0)
                    {
                        scratch = (nint)NativeMemory.Alloc((nuint)PieceBytes);
                    }

                    readers.Wait();
                    try
                    {
                        ReadPiece(file, fileOffset + start, new Span<byte>((void*)scratch, (int)bytes));
                    }
                    finally
                    {
                        readers.Release();
                    }

                    Volatile.Write(ref read, 1);
                }

                Touch(data + start, bytes, page);
                return scratch;
            }, scratch => NativeMemory.Free((void*)scratch));
            return read != 0;
        }
    }

    /// <summary>Whether every page of the range is in memory (<c>mincore</c>; false when it fails, so the range is read).</summary>
    private static bool IsCached(byte* data, long length, long page)
    {
        const int PagesPerPiece = 2048;
        long pages = (length + page - 1) / page;
        if (pages > PagesPerPiece)
        {
            return false;
        }

        byte* vector = stackalloc byte[PagesPerPiece];
        if (MinCore((nint)data, (nuint)length, vector) != 0)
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

    /// <summary>Reads a piece into the scratch buffer (only to fill the page cache); a short or failed read leaves the rest to the page faults.</summary>
    private static void ReadPiece(SafeFileHandle file, long offset, Span<byte> scratch)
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
            // The touch below faults the pages in (and raises the error there if the mapping cannot be read either).
        }
    }

    /// <summary>Reads one byte per page of [<paramref name="data"/>, + <paramref name="length"/>).</summary>
    private static void Touch(byte* data, long length, long page)
    {
        long sum = 0;
        for (long p = 0; p < length; p += page)
        {
            sum += data[p];
        }

        GC.KeepAlive(sum);
    }
}
