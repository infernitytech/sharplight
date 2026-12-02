using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Runtime;

/// <summary>
/// Reads the memory-mapped weights that a placement's CPU segments use in place into the page cache, on a few background threads from the start
/// of the compilation on, in graph order. Without it the first pass faults them in: one read-ahead window at a time while the threads (or a
/// GPU's streamed copies) wait. Lookup tables (weights only <c>Gather</c> reads: a pass needs a few rows) and experts left on disk are not read;
/// nothing is read when the weights and the CPU's other memory do not fit the memory available with a reserve kept free.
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
    private const long ReserveBytes = 4L << 30;
    private const long PieceBytes = MappedFileReads.PieceBytes;
    private const int MaxThreads = 8;

    private readonly (nint Start, long Bytes, int File, long FileOffset)[] _pieces;
    private readonly SafeFileHandle?[] _files;
    private readonly bool _readFiles;
    private readonly Thread[] _threads;
    private readonly long _startTicks = System.Diagnostics.Stopwatch.GetTimestamp();
    private readonly long _bytes;
    private readonly bool _timing = FeatureToggles.Read("SHARPLIGHT_LOAD_TIMING") is "1" or "on" or "true";
    private int _read;
    private int _next;
    private int _done;
    private volatile bool _stop;

    /// <summary>Starts reading <paramref name="ranges"/>, the first of them first, with madvise (Linux) or file reads where a file is given (elsewhere).</summary>
    internal MappedWeightWarmup(IEnumerable<WarmupRange> ranges)
        : this(ranges, readFiles: !MappedMemory.IsSupported)
    {
    }

    /// <summary>Starts reading <paramref name="ranges"/>; <paramref name="readFiles"/> picks file reads + touches over madvise (tests).</summary>
    internal MappedWeightWarmup(IEnumerable<WarmupRange> ranges, bool readFiles)
    {
        _readFiles = readFiles;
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
        if (!(MappedMemory.IsSupported || OperatingSystem.IsMacOS()) || FeatureToggles.Read("SHARPLIGHT_WEIGHT_WARMUP") is "0" or "off" or "false")
        {
            return null;
        }

        var ranges = Ranges(graph, plan, options, out long copied, out long available);
        long bytes = ranges.Sum(r => r.Bytes);
        if (bytes < MinBytes || bytes + copied + ReserveBytes > available)
        {
            if (bytes >= MinBytes && FeatureToggles.Read("SHARPLIGHT_LOAD_TIMING") is "1" or "on" or "true")
            {
                Console.Error.WriteLine($"[load] weight warm-up skipped: {bytes >> 20} MB mapped + {copied >> 20} MB copies + {ReserveBytes >> 20} MB reserve > {available >> 20} MB available");
            }

            return null;
        }

        return new MappedWeightWarmup(ranges);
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
    internal static List<WarmupRange> Ranges(ComputeGraph graph, PlacementPlan plan, CompileOptions options, out long copied, out long available)
    {
        var tables = PlacementPlanner.TableWeights(graph);
        var seen = new HashSet<WeightInfo>();
        var states = new HashSet<StateDefinition>();
        var ranges = new List<WarmupRange>();
        copied = 0;
        available = long.MaxValue;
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
                }
                else
                {
                    copied += w.ByteSize;
                }
            }
        }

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

                if (Interlocked.Increment(ref _done) == _pieces.Length && _timing)
                {
                    double ms = System.Diagnostics.Stopwatch.GetElapsedTime(_startTicks).TotalMilliseconds;
                    string how = !_readFiles ? "madvise" : _read != 0 ? "file reads" : "page touches";
                    Console.Error.WriteLine($"[load] weight warm-up: {_bytes >> 20} MB in {ms:F0} ms ({how}, {_bytes / 1e3 / Math.Max(ms, 1):F0} MB/s), {_threads.Length} threads");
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
