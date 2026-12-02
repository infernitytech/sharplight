using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Runtime;

/// <summary>
/// Reads the memory-mapped weights that a placement's CPU segments use in place into the page cache, on a few background threads from the start
/// of the compilation on, in graph order. Without it the first pass faults them in: one read-ahead window at a time while the threads (or a
/// GPU's streamed copies) wait. Lookup tables (weights only <c>Gather</c> reads: a pass needs a few rows) and experts left on disk are not read;
/// nothing is read when the weights and the CPU's other memory do not fit the memory available with a reserve kept free (macOS: only the
/// weights in graph order that fit are read, see <see cref="Fit"/>).
/// </summary>
/// <remarks>
/// Linux: <c>MADV_WILLNEED</c> + <c>MADV_POPULATE_READ</c> per piece. macOS (#937): a file read of each piece through the weight's file
/// (<see cref="IWeightSource.TryGetFileRange"/>) and a touch of its pages (<see cref="MappedFileReads"/>), at most four reads in flight; pieces
/// already cached are only touched, ranges without a file only touched. Elsewhere nothing. <c>SHARPLIGHT_WEIGHT_WARMUP=0</c> turns it off.
/// Dispose stops and joins the threads; it must run before the mapped files close.
/// </remarks>
internal sealed unsafe class MappedWeightWarmup : IDisposable
{
    /// <summary>Less than this is left to page faults.</summary>
    private const long MinBytes = 256L << 20;
    /// <summary>The memory kept free on Linux, and the most kept free on macOS (<see cref="ReserveBytes"/>).</summary>
    private const long MaxReserveBytes = 4L << 30;
    private const long PieceBytes = MappedFileReads.PieceBytes;
    private const int MaxThreads = 8;

    private readonly (nint Start, long Bytes, int File, long FileOffset)[] _pieces;
    private readonly SafeFileHandle?[] _files;
    private readonly bool _readFiles;
    private readonly Thread[] _threads;
    private readonly long _startTicks = System.Diagnostics.Stopwatch.GetTimestamp();
    private readonly long _bytes;
    private readonly Action<string>? _timingLog;
    private int _read;
    private int _next;
    private int _done;
    private volatile bool _stop;

    /// <summary>Starts reading <paramref name="ranges"/>, the first of them first, with madvise (Linux) or file reads where a file is given (elsewhere).</summary>
    /// <param name="ranges">The ranges.</param>
    /// <param name="timingLog">Receives the warm-up's timing line, or null (<see cref="CompileOptions.EffectiveTimingLog"/>).</param>
    internal MappedWeightWarmup(IEnumerable<WarmupRange> ranges, Action<string>? timingLog = null)
        : this(ranges, readFiles: !MappedMemory.IsSupported, timingLog)
    {
    }

    /// <summary>Starts reading <paramref name="ranges"/>; <paramref name="readFiles"/> picks file reads + touches over madvise (tests).</summary>
    /// <param name="ranges">The ranges.</param>
    /// <param name="readFiles">Whether to read files instead of madvise.</param>
    /// <param name="timingLog">Receives the warm-up's timing line, or null.</param>
    internal MappedWeightWarmup(IEnumerable<WarmupRange> ranges, bool readFiles, Action<string>? timingLog = null)
    {
        _readFiles = readFiles;
        _timingLog = timingLog;
        var files = new List<SafeFileHandle?>();
        var fileIndex = new Dictionary<string, int>(StringComparer.Ordinal);
        var pieces = new List<(nint, long, int, long)>();
        foreach (var range in Merge(ranges))
        {
            int file = -1;
            if (readFiles && range.Path is { Length: > 0 } path && range.FileOffset >= 0)
            {
                if (!fileIndex.TryGetValue(path, out file))
                {
                    file = files.Count;
                    fileIndex[path] = file;
                    files.Add(MappedFileReads.TryOpen(path));
                }
            }

            for (long offset = 0; offset < range.Bytes; offset += PieceBytes)
            {
                pieces.Add((range.Start + (nint)offset, Math.Min(PieceBytes, range.Bytes - offset), file, range.FileOffset + offset));
            }
        }

        _pieces = [.. pieces];
        _bytes = pieces.Sum(p => p.Item2);
        _files = [.. files];
        int threads = Math.Clamp(Environment.ProcessorCount / 2, 1, MaxThreads);
        _threads = new Thread[readFiles ? Math.Min(threads, MappedFileReads.Readers) : threads];
        for (int i = 0; i < _threads.Length; i++)
        {
            _threads[i] = new Thread(Run) { IsBackground = true, Name = "Sharplight weight warm-up" };
            _threads[i].Start();
        }
    }

    /// <summary>Starts the warm-up of <paramref name="plan"/>'s weights, or returns null when there is nothing to read or no room for it.</summary>
    /// <param name="graph">The graph <paramref name="plan"/> places.</param>
    /// <param name="plan">The placement.</param>
    /// <param name="options">The compile options (weights on disk or already held elsewhere are left out).</param>
    public static MappedWeightWarmup? Start(ComputeGraph graph, PlacementPlan plan, CompileOptions options)
    {
        if (!(MappedMemory.IsSupported || OperatingSystem.IsMacOS()) || !options.EffectiveWeightWarmup)
        {
            return null;
        }

        var ranges = Ranges(graph, plan, options, out long copied, out long available, out long total);
        long bytes = ranges.Sum(r => r.Bytes);
        if (bytes < MinBytes)
        {
            return null;
        }

        var timingLog = options.EffectiveTimingLog;
        long reserve = ReserveBytes(total, OperatingSystem.IsMacOS());
        if (!OperatingSystem.IsMacOS())
        {
            if (bytes + copied + reserve > available)
            {
                if (timingLog is not null)
                {
                    timingLog($"[load] weight warm-up skipped: {bytes >> 20} MB mapped + {copied >> 20} MB copies + {reserve >> 20} MB reserve > {available >> 20} MB available");
                }

                return null;
            }

            return new MappedWeightWarmup(ranges, timingLog);
        }

        // macOS (#945): pages already in memory need none, and a prefix in graph order that fits is read even when the rest does not.
        long page = Environment.SystemPageSize;
        var fit = Fit(ranges, available - copied - reserve, r => r.Bytes - MappedFileReads.ResidentBytes((byte*)r.Start, r.Bytes, page), out long needed);
        long fitBytes = fit.Sum(r => r.Bytes);
        if (timingLog is not null && fitBytes < bytes)
        {
            timingLog($"[load] weight warm-up {(fitBytes < MinBytes ? "skipped" : $"cut to the first {fitBytes >> 20} MB")}: {bytes >> 20} MB mapped ({needed >> 20} MB not in memory) + {copied >> 20} MB copies + {reserve >> 20} MB reserve > {available >> 20} MB available");
        }

        if (fitBytes < MinBytes)
        {
            return null;
        }

        return new MappedWeightWarmup(fit, timingLog);
    }

    /// <summary>
    /// The memory kept free beside the weights, copies and states: 4 GiB on Linux (as since the warm-up began); on macOS an eighth of
    /// <paramref name="total"/>, at most 4 GiB (2 GiB on a 16 GB Mac, #945). macOS counts only free, inactive and purgeable pages as
    /// available (no file-backed active pages, no compressor), so the figure is low already.
    /// </summary>
    internal static long ReserveBytes(long total, bool macOS) =>
        macOS && total > 0 ? Math.Min(MaxReserveBytes, total / 8) : MaxReserveBytes;

    /// <summary>
    /// The ranges, in order, whose memory still to be brought in (<paramref name="needs"/>) adds up to at most <paramref name="budget"/>;
    /// the range that crosses it is cut in proportion (to whole pieces). Pages read early are only lost when they are evicted before the
    /// first pass reaches them, which a prefix that fits the free memory avoids; the first pass faults the rest in as it would anyway.
    /// </summary>
    /// <param name="ranges">The ranges in graph order.</param>
    /// <param name="budget">The bytes that may be brought in.</param>
    /// <param name="needs">The bytes of a range not in memory yet.</param>
    /// <param name="needed">The bytes of all ranges not in memory yet.</param>
    internal static List<WarmupRange> Fit(IReadOnlyList<WarmupRange> ranges, long budget, Func<WarmupRange, long> needs, out long needed)
    {
        var fit = new List<WarmupRange>();
        long used = 0;
        needed = 0;
        bool cut = false;
        foreach (var r in ranges)
        {
            long need = Math.Clamp(needs(r), 0, r.Bytes);
            needed += need;
            if (cut)
            {
                continue;
            }

            if (used + need <= budget)
            {
                fit.Add(r);
                used += need;
                continue;
            }

            cut = true;
            long left = Math.Max(0, budget - used);
            long bytes = need == 0 ? 0 : (long)((double)r.Bytes * left / need) / PieceBytes * PieceBytes;
            if (bytes > 0)
            {
                fit.Add(r with { Bytes = bytes });
            }
        }

        return fit;
    }

    /// <summary>A mapped range to read: its address, its length, and its file and offset there when it is a contiguous range of a file.</summary>
    internal readonly record struct WarmupRange(nint Start, long Bytes, string? Path = null, long FileOffset = -1);

    /// <summary>Joins ranges that continue each other in memory (and in the same file at the same distance), so small weights read as one piece.</summary>
    internal static List<WarmupRange> Merge(IEnumerable<WarmupRange> ranges)
    {
        var merged = new List<WarmupRange>();
        foreach (var r in ranges)
        {
            if (r.Bytes <= 0)
            {
                continue;
            }

            if (merged.Count > 0 && merged[^1] is var last && last.Start + (nint)last.Bytes == r.Start
                && (last.Path is null ? r.Path is null : last.Path == r.Path && last.FileOffset + last.Bytes == r.FileOffset))
            {
                merged[^1] = last with { Bytes = last.Bytes + r.Bytes };
            }
            else
            {
                merged.Add(r);
            }
        }

        return merged;
    }

    /// <summary>The mapped weights to read, in graph order.</summary>
    /// <param name="graph">The graph <paramref name="plan"/> places.</param>
    /// <param name="plan">The placement.</param>
    /// <param name="options">The compile options.</param>
    /// <param name="copied">Bytes of the weights those devices hold as copies of their own, and of their states.</param>
    /// <param name="available">The smallest memory available on the devices involved.</param>
    /// <param name="total">The smallest installed memory of the devices involved (0 when none).</param>
    internal static List<WarmupRange> Ranges(ComputeGraph graph, PlacementPlan plan, CompileOptions options, out long copied, out long available, out long total)
    {
        var tables = PlacementPlanner.TableWeights(graph);
        var seen = new HashSet<WeightInfo>();
        var states = new HashSet<StateDefinition>();
        var ranges = new List<WarmupRange>();
        copied = 0;
        available = long.MaxValue;
        total = long.MaxValue;
        foreach (var segment in plan.Segments)
        {
            var slot = plan.Slots[segment.DeviceSlot];
            if (!slot.Device.UsesMappedWeightsInPlace)
            {
                continue;
            }

            foreach (var v in segment.Nodes.SelectMany(n => n.Inputs))
            {
                if (v.State is { } state && states.Add(state))
                {
                    copied += PlacementPlanner.StateBytes(state, options);
                }

                if (v.Weight is not { } w || !seen.Add(w) || tables.Contains(w) || options.DiskExperts?.Find(w) is not null)
                {
                    continue;
                }

                if (w.Source.TryGetMapping(out _, out _) && w.Source.TryGetPointer() is var pointer and not 0)
                {
                    ranges.Add(w.Source.TryGetFileRange(out string path, out long fileOffset)
                        ? new WarmupRange(pointer, w.ByteSize, path, fileOffset)
                        : new WarmupRange(pointer, w.ByteSize));
                    available = Math.Min(available, Math.Min(slot.MemoryLimit ?? long.MaxValue, slot.Device.AvailableMemory));
                    total = Math.Min(total, slot.Device.Info.TotalMemory);
                }
                else
                {
                    copied += w.ByteSize;
                }
            }
        }

        total = total == long.MaxValue ? 0 : total;
        return ranges;
    }

    /// <summary>Whether every range was read (tests).</summary>
    internal bool IsComplete => Volatile.Read(ref _done) == _pieces.Length;

    /// <summary>Waits until everything is read (tests).</summary>
    internal void Wait()
    {
        foreach (var t in _threads)
        {
            t.Join();
        }
    }

    private void Run()
    {
        long page = Environment.SystemPageSize;
        byte* scratch = null;
        try
        {
            while (!_stop && Interlocked.Increment(ref _next) - 1 is var i && i < _pieces.Length)
            {
                var (start, bytes, file, fileOffset) = _pieces[i];
                if (!_readFiles)
                {
                    // The whole piece is queued at once; populating then waits for it and maps the pages (before Linux 5.14
                    // it does nothing: the reads are queued, which is most of it).
                    MappedMemory.WillNeed((void*)start, bytes);
                    MappedMemory.Populate((void*)start, bytes);
                }
                else
                {
                    // macOS: a fault reads one small cluster at a time; a file read of the piece fills the page cache at the disk's
                    // speed and the touch then only maps the cached pages (#932, #937).
                    if (file >= 0 && _files[file] is { } handle && !MappedFileReads.IsCached((byte*)start, bytes, page))
                    {
                        if (scratch is null)
                        {
                            scratch = (byte*)NativeMemory.Alloc((nuint)PieceBytes);
                        }

                        MappedFileReads.ReadPiece(handle, fileOffset, new Span<byte>(scratch, (int)bytes));
                        Volatile.Write(ref _read, 1);
                    }

                    MappedFileReads.Touch((byte*)start, bytes, page);
                }

                if (Interlocked.Increment(ref _done) == _pieces.Length && _timingLog is { } timingLog)
                {
                    double ms = System.Diagnostics.Stopwatch.GetElapsedTime(_startTicks).TotalMilliseconds;
                    string how = !_readFiles ? "madvise" : _read != 0 ? "file reads" : "page touches";
                    timingLog($"[load] weight warm-up: {_bytes >> 20} MB in {ms:F0} ms ({how}, {_bytes / 1e3 / Math.Max(ms, 1):F0} MB/s), {_threads.Length} threads");
                }
            }
        }
        finally
        {
            NativeMemory.Free(scratch);
        }
    }

    /// <summary>Stops the reads and waits for the pieces in flight.</summary>
    public void Dispose()
    {
        _stop = true;
        Wait();
        foreach (var file in _files)
        {
            file?.Dispose();
        }
    }
}
