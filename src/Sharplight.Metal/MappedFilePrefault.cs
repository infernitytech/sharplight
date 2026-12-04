using System.Runtime.InteropServices;
using Sharplight.Runtime;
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
/// <para>
/// Locking (#1052): the parts of each piece that Metal will wrap are <c>mlock</c>ed right after the read, until the caller has made the
/// wrapped buffers resident (<c>requestResidency</c> wires the pages) and calls <see cref="Unlock"/>. Without it, a file that does not
/// fit the free memory loses its first pieces again before the wiring, which then faults them back in one read-ahead cluster at a time
/// (Mac mini, 7 GB file under memory pressure: 65-80 % still cached after the prefault, <c>requestResidency</c> 1.2-3.9 s instead of
/// 50-70 ms). <c>SHARPLIGHT_MTL_PREFAULT_LOCK=0</c> touches only; when <c>mlock</c> fails (wired-memory limit) the rest is touched.
/// </para>
/// </remarks>
internal static unsafe partial class MappedFilePrefault
{
    [LibraryImport("libc", EntryPoint = "mlock", SetLastError = false)]
    private static partial int MLock(nint address, nuint length);

    [LibraryImport("libc", EntryPoint = "munlock", SetLastError = false)]
    private static partial int MUnlock(nint address, nuint length);

    /// <summary>Unlocks the ranges <see cref="Run"/> locked (and clears the list).</summary>
    public static void Unlock(List<(nint Start, long Bytes)> locked)
    {
        lock (locked)
        {
            foreach (var (start, bytes) in locked)
            {
                _ = MUnlock(start, (nuint)bytes);
            }

            locked.Clear();
        }
    }

    /// <summary>
    /// Unlocks the whole pages of <paramref name="locked"/> that lie inside <paramref name="ranges"/> and keeps the rest in the list (#1307):
    /// the sources of weights that are copied (repacked, uploaded) must not stay locked while their copies are made resident, which wired
    /// them twice (a 8.2 GB Q8_0 GGUF wired ~17 GB and hung the 16 GB Mac mini). Pages a range shares with a neighbour stay locked.
    /// Returns the bytes unlocked.
    /// </summary>
    /// <param name="locked">The locked page-aligned ranges (<see cref="Run"/>'s list); updated in place.</param>
    /// <param name="ranges">The ranges to unlock (any order, need not be page-aligned).</param>
    /// <param name="page">The page size.</param>
    public static long UnlockInside(List<(nint Start, long Bytes)> locked, IEnumerable<(nint Start, long Bytes)> ranges, long page)
    {
        // The ranges' whole pages, sorted and merged.
        var holes = new List<(nint Start, nint End)>();
        foreach (var (start, bytes) in ranges.OrderBy(r => r.Start))
        {
            nint from = (start + (nint)(page - 1)) & ~(nint)(page - 1);
            nint to = (start + (nint)bytes) & ~(nint)(page - 1);
            if (to <= from)
            {
                continue;
            }

            if (holes.Count > 0 && from <= holes[^1].End)
            {
                holes[^1] = (holes[^1].Start, Math.Max(holes[^1].End, to));
            }
            else
            {
                holes.Add((from, to));
            }
        }

        long unlocked = 0;
        lock (locked)
        {
            if (holes.Count == 0 || locked.Count == 0)
            {
                return 0;
            }

            var kept = new List<(nint Start, long Bytes)>(locked.Count);
            foreach (var (start, bytes) in locked)
            {
                nint at = start;
                nint end = start + (nint)bytes;
                // First hole that ends after the range's start.
                int lo = 0;
                int hi = holes.Count;
                while (lo < hi)
                {
                    int mid = (lo + hi) / 2;
                    if (holes[mid].End <= at)
                    {
                        lo = mid + 1;
                    }
                    else
                    {
                        hi = mid;
                    }
                }

                for (int h = lo; h < holes.Count && holes[h].Start < end; h++)
                {
                    nint from = Math.Max(holes[h].Start, at);
                    nint to = Math.Min(holes[h].End, end);
                    if (from > at)
                    {
                        kept.Add((at, from - at));
                    }

                    _ = MUnlock(from, (nuint)(to - from));
                    unlocked += to - from;
                    at = to;
                }

                if (at < end)
                {
                    kept.Add((at, end - at));
                }
            }

            locked.Clear();
            locked.AddRange(kept);
        }

        return unlocked;
    }

    /// <summary>
    /// Faults [<paramref name="data"/>, + <paramref name="length"/>) in. With <paramref name="path"/> the range is
    /// [<paramref name="fileOffset"/>, + <paramref name="length"/>) of that file and is read through the file first; without it, or when the
    /// file cannot be opened, the pages are only touched.
    /// </summary>
    /// <param name="data">The mapping's first byte.</param>
    /// <param name="length">The mapping's size.</param>
    /// <param name="path">The mapped file, or null.</param>
    /// <param name="fileOffset">Offset of <paramref name="data"/> in <paramref name="path"/>.</param>
    /// <param name="page">The page size.</param>
    /// <param name="lockRanges">Ranges inside the mapping to keep locked in memory (sorted by start), or null.</param>
    /// <param name="locked">Receives the page-aligned ranges that were locked; the caller passes it to <see cref="Unlock"/>.</param>
    /// <param name="cancellationToken">Stops the run between pieces (the early prefault, <see cref="MappedFileEarlyPrefault"/>).</param>
    /// <param name="parallel">
    /// Where the pieces run: null for every load thread (<see cref="LoadThreads.Options"/>); the early prefault passes the thread pool with
    /// <see cref="MappedFileReads.Readers"/> pieces at a time, so it leaves the load threads to lowering and kernel loads (#936).
    /// </param>
    /// <returns>True when pieces of the range were read through the file (false: only touched, also when all of it was cached).</returns>
    public static bool Run(byte* data, long length, string? path, long fileOffset, long page,
        IReadOnlyList<(nint Start, long Bytes)>? lockRanges = null, List<(nint Start, long Bytes)>? locked = null,
        CancellationToken cancellationToken = default, ParallelOptions? parallel = null)
    {
        int locking = lockRanges is { Count: > 0 } && locked is not null && DiagnosticSwitches.PrefaultLock ? 1 : 0;
        var file = DiagnosticSwitches.PrefaultRead && fileOffset >= 0 ? MappedFileReads.TryOpen(path) : null;
        using (file)
        using (var readers = new SemaphoreSlim(MappedFileReads.Readers))
        {
            const long PieceBytes = MappedFileReads.PieceBytes;
            long pieces = (length + PieceBytes - 1) / PieceBytes;
            int read = 0;
            Parallel.For(0L, pieces, parallel ?? LoadThreads.Options, () => (nint)0, (piece, state, scratch) =>
            {
                if (cancellationToken.IsCancellationRequested)
                {
                    state.Stop();
                    return scratch;
                }

                long start = piece * PieceBytes;
                long bytes = Math.Min(PieceBytes, length - start);
                if (file is not null && !MappedFileReads.IsCached(data + start, bytes, page))
                {
                    if (scratch == 0)
                    {
                        scratch = (nint)NativeMemory.Alloc((nuint)PieceBytes);
                    }

                    readers.Wait();
                    try
                    {
                        MappedFileReads.ReadPiece(file, fileOffset + start, new Span<byte>((void*)scratch, (int)bytes));
                    }
                    finally
                    {
                        readers.Release();
                    }

                    Volatile.Write(ref read, 1);
                }

                if (Volatile.Read(ref locking) != 0 && !LockPiece((nint)(data + start), bytes, page, lockRanges!, locked!))
                {
                    Volatile.Write(ref locking, 0);
                }

                MappedFileReads.Touch(data + start, bytes, page);
                return scratch;
            }, scratch => NativeMemory.Free((void*)scratch));
            return read != 0;
        }
    }

    /// <summary>Locks the parts of [<paramref name="start"/>, + <paramref name="bytes"/>) inside <paramref name="ranges"/>; false when an <c>mlock</c> failed.</summary>
    private static bool LockPiece(nint start, long bytes, long page, IReadOnlyList<(nint Start, long Bytes)> ranges, List<(nint Start, long Bytes)> locked)
    {
        nint end = start + (nint)bytes;
        foreach (var range in ranges)
        {
            if (range.Start >= end)
            {
                break;
            }

            nint from = Math.Max(range.Start, start) & ~(nint)(page - 1);
            nint to = Math.Min(range.Start + (nint)range.Bytes, end);
            if (to <= from)
            {
                continue;
            }

            if (MLock(from, (nuint)(to - from)) != 0)
            {
                return false;
            }

            lock (locked)
            {
                locked.Add((from, to - from));
            }
        }

        return true;
    }
}
