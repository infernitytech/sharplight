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
/// Linux only. <c>SHARPLIGHT_WEIGHT_WARMUP=0</c> turns it off. Dispose stops and joins the threads; it must run before the mapped files close.
/// </remarks>
internal sealed unsafe class MappedWeightWarmup : IDisposable
{
    /// <summary>Less than this is left to page faults.</summary>
    private const long MinBytes = 256L << 20;
    private const long ReserveBytes = 4L << 30;
    private const long PieceBytes = 8L << 20;
    private const int MaxThreads = 8;

    private readonly (nint Start, long Bytes)[] _pieces;
    private readonly Thread[] _threads;
    private int _next;
    private int _done;
    private volatile bool _stop;

    /// <summary>Starts reading <paramref name="ranges"/>, the first of them first.</summary>
    internal MappedWeightWarmup(IEnumerable<(nint Start, long Bytes)> ranges)
    {
        var pieces = new List<(nint, long)>();
        foreach (var (start, bytes) in ranges)
        {
            for (long offset = 0; offset < bytes; offset += PieceBytes)
            {
                pieces.Add((start + (nint)offset, Math.Min(PieceBytes, bytes - offset)));
            }
        }

        _pieces = [.. pieces];
        _threads = new Thread[Math.Clamp(Environment.ProcessorCount / 2, 1, MaxThreads)];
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
        if (!MappedMemory.IsSupported || FeatureToggles.Read("SHARPLIGHT_WEIGHT_WARMUP") is "0" or "off" or "false")
        {
            return null;
        }

        var ranges = Ranges(graph, plan, options, out long copied, out long available);
        long bytes = ranges.Sum(r => r.Bytes);
        return bytes < MinBytes || bytes + copied + ReserveBytes > available ? null : new MappedWeightWarmup(ranges);
    }

    /// <summary>The mapped weights to read, in graph order.</summary>
    /// <param name="graph">The graph <paramref name="plan"/> places.</param>
    /// <param name="plan">The placement.</param>
    /// <param name="options">The compile options.</param>
    /// <param name="copied">Bytes of the weights those devices hold as copies of their own, and of their states.</param>
    /// <param name="available">The smallest memory available on the devices involved.</param>
    internal static List<(nint Start, long Bytes)> Ranges(ComputeGraph graph, PlacementPlan plan, CompileOptions options, out long copied, out long available)
    {
        var tables = PlacementPlanner.TableWeights(graph);
        var seen = new HashSet<WeightInfo>();
        var states = new HashSet<StateDefinition>();
        var ranges = new List<(nint, long)>();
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
                    ranges.Add((pointer, w.ByteSize));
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
        while (!_stop && Interlocked.Increment(ref _next) - 1 is var i && i < _pieces.Length)
        {
            var (start, bytes) = _pieces[i];
            // The whole piece is queued at once; populating then waits for it and maps the pages (before Linux 5.14
            // it does nothing: the reads are queued, which is most of it).
            MappedMemory.WillNeed((void*)start, bytes);
            MappedMemory.Populate((void*)start, bytes);
            Interlocked.Increment(ref _done);
        }
    }

    /// <summary>Stops the reads and waits for the pieces in flight.</summary>
    public void Dispose()
    {
        _stop = true;
        Wait();
    }
}
