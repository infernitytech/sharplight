using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving;

/// <summary>
/// A multi-sequence decoder graph compiled from a <see cref="MultiSequenceDecoderSpec"/>: the single-sequence graph rewritten by
/// <see cref="MultiSequence.Transform(ComputeGraph, int, int, int, int, int, int)"/> for the spec's slots and paged KV layout, with a device
/// sampling head where asked and possible, compiled on the spec's placement, plus what a decoder needs to drive it (block counts, the names
/// of the recurrent, KV and window-sized states, the rollback rows). The compile options are derived from the placement's here, in the
/// engine, so a new <see cref="CompileOptions"/> property reaches multi-sequence decoders without a change in their code.
/// </summary>
/// <remarks>
/// The decoder built over it takes ownership of <see cref="Compiled"/> and <see cref="Context"/>; dispose this object only when no decoder was
/// built (e.g. a compile-only run that fills the compilation cache).
/// </remarks>
public sealed class MultiSequenceCompilation : IDisposable
{
    private MultiSequenceCompilation(MultiSequenceDecoderSpec spec, CompiledModel compiled, CompiledModel? context, int maxLogitsRows, int kvBlockSize,
        int kvBlocks, MultiSequence.Result ms, int snapshotRows)
    {
        Spec = spec;
        Compiled = compiled;
        Context = context;
        MaxLogitsRows = maxLogitsRows;
        KvBlockSize = kvBlockSize;
        KvBlocks = kvBlocks;
        RollbackRows = ms.RollbackRows;
        SnapshotRows = snapshotRows;
        Window = ms.Window;
        WindowStates = [.. ms.WindowStates];
        RecurrentStates = [.. ms.States.Where(p => !MultiSequence.IsKvState(p.Key)).Select(p => p.Value.Name)];
        var kv = ms.States.Where(p => MultiSequence.IsKvState(p.Key) && !ms.WindowStates.Contains(p.Value.Name)).ToList();
        KvStates = kv.All(p => p.Key.Compression <= 1) ? [.. kv.Select(p => p.Value.Name)] : null;
    }

    /// <summary>The spec the graph was compiled from.</summary>
    public MultiSequenceDecoderSpec Spec { get; }

    /// <summary>The compiled multi-sequence graph (context length: the paged pool's rows, or slots · context for a contiguous cache).</summary>
    public CompiledModel Compiled { get; }

    /// <summary>The draft head's context pass compiled in <see cref="Compiled"/>'s state scope, or null.</summary>
    public CompiledModel? Context { get; }

    /// <summary>Bound of the <c>R</c> symbol the graph was compiled with (logits rows per step).</summary>
    public int MaxLogitsRows { get; }

    /// <summary>Paged cache: tokens per block (0: each slot owns its context's rows).</summary>
    public int KvBlockSize { get; }

    /// <summary>Paged cache: blocks in the pool.</summary>
    public int KvBlocks { get; }

    /// <summary>Rollback rows the recurrent ops were compiled with (<see cref="MultiSequence.Result.RollbackRows"/>).</summary>
    public int RollbackRows { get; }

    /// <summary>Paged recurrent model: spare rows of the recurrent states after the slots' for prefix-cache snapshots.</summary>
    public int SnapshotRows { get; }

    /// <summary>Keys per query of the window-sized caches (<see cref="MultiSequence.Result.Window"/>); 0 for none.</summary>
    public int Window { get; }

    /// <summary>Names of the window-sized caches.</summary>
    public IReadOnlyList<string> WindowStates { get; }

    /// <summary>Names of the states with a slot row other than KV caches (recurrent state).</summary>
    public IReadOnlyList<string> RecurrentStates { get; }

    /// <summary>Whether a slot holds state other than KV rows (then contexts cannot be truncated without rollback rows).</summary>
    public bool HasRecurrentState => RecurrentStates.Count > 0;

    /// <summary>
    /// Names of the paged KV caches when every one has a row per token (copied block by block to fork slots); null when some cache is laid out
    /// otherwise (compressed).
    /// </summary>
    public IReadOnlyList<string>? KvStates { get; }

    /// <summary>Compiles the multi-sequence decoder graph of <paramref name="spec"/>.</summary>
    /// <param name="spec">What to compile (<see cref="LlmModel.PlanBatchDecoder"/>).</param>
    public static MultiSequenceCompilation Compile(MultiSequenceDecoderSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        int slots = spec.Slots;
        int blockSize = spec.KvCacheTokens > 0 ? PagedKvLayout.DefaultBlockSize : 0;
        int blocksPerSlot = blockSize > 0 ? (spec.ContextLength + blockSize - 1) / blockSize : 0;
        int kvBlocks = blockSize > 0 ? (int)Math.Min(int.MaxValue / blockSize, (spec.KvCacheTokens + blockSize - 1) / blockSize) : 0;
        int spare = blockSize > 0 ? Math.Max(0, spec.StateSnapshots) : 0;
        int windowRows = blockSize > 0 && spec.WindowKv
            ? PagedKvLayout.WindowCacheRows(spec.Graph, slots, spec.StepRows, kvBlocks, blockSize, spec.WindowMargin, spec.WindowSlots)
            : 0;
        var ms = MultiSequence.Transform(spec.Graph, slots, blockSize, blocksPerSlot, spec.RollbackRows, spare, windowRows);
        var decoderGraph = spec.DeviceSampling && SamplingHead.CanAppend(ms.Graph) ? SamplingHead.Append(ms.Graph) : ms.Graph;
        var placement = spec.Placement;
        var c = placement.Compile;
        int maxLogitsRows = (int)Math.Min(spec.StepRows, Math.Max(slots, c.SymbolBounds.GetValueOrDefault("R", 1)));
        var bounds = new Dictionary<string, long>(c.SymbolBounds)
        {
            [Models.WellKnown.RunSymbol] = slots,
            ["R"] = maxLogitsRows,
        };
        var options = new CompileOptions
        {
            MaxTokens = spec.StepRows,
            ContextLength = blockSize > 0 ? (long)kvBlocks * blockSize : (long)slots * spec.ContextLength,
            SymbolBounds = bounds,
            DisabledFeatures = c.DisabledFeatures,
            ActivationPrecision = c.ActivationPrecision,
            SplitHalfMatMul = c.SplitHalfMatMul,
            MatrixPrecision = c.MatrixPrecision,
            SegmentTiming = c.SegmentTiming,
            TimingLog = c.TimingLog,
            WeightWarmup = c.WeightWarmup,
            RowInvariantRows = Math.Max(c.RowInvariantRows, spec.InvariantRows),
            BatchInvariant = c.BatchInvariant,
            ExactSingleRowActivations = c.ExactSingleRowActivations,
            MatMulKernels = c.MatMulKernels,
            Performance = c.Performance,
            CacheFor = c.CacheFor,
            Progress = c.Progress,
            CancellationToken = c.CancellationToken,
            SharedWeights = c.SharedWeights,
            DiskExperts = c.DiskExperts,
        };
        var compiled = CompiledModel.Compile(decoderGraph, placement.WithCompile(options));
        CompiledModel? context = null;
        if (spec.ContextGraph is not null)
        {
            try
            {
                context = CompileContextPass(compiled, spec.ContextGraph, placement, options with { Progress = null },
                    g => MultiSequence.Transform(g, slots, blockSize, blocksPerSlot, spec.RollbackRows, spare, windowRows).Graph);
            }
            catch
            {
                compiled.Dispose();
                throw;
            }
        }

        return new MultiSequenceCompilation(spec, compiled, context, maxLogitsRows, blockSize, kvBlocks, ms, spare);
    }

    /// <summary>Disposes the compiled models (only when no decoder took them over).</summary>
    public void Dispose()
    {
        Context?.Dispose();
        Compiled.Dispose();
    }

    /// <summary>
    /// Compiles a draft head's context pass in the state scope of <paramref name="main"/>, so it writes the main model's caches; null when its
    /// states are not all the main graph's or the two models do not both run on one device (each model would hold its own caches).
    /// </summary>
    private static CompiledModel? CompileContextPass(CompiledModel main, ComputeGraph contextGraph, PlacementOptions placement, CompileOptions options,
        Func<ComputeGraph, ComputeGraph> transform)
    {
        var graph = transform(contextGraph);
        var mainStates = StatesOf(main.Graph).ToHashSet();
        var states = StatesOf(graph).ToList();
        if (main.StateScope is null || states.Count == 0 || !states.All(mainStates.Contains) || SingleDevice(main) is not { } device)
        {
            return null;
        }

        var context = CompiledModel.Compile(graph, placement.WithCompile(options with { StateScope = main.StateScope }));
        if (SingleDevice(context) != device)
        {
            context.Dispose();
            return null;
        }

        return context;

        static IEnumerable<StateDefinition> StatesOf(ComputeGraph g)
            => g.Nodes.SelectMany(n => n.Inputs.Concat(n.Writes)).Where(v => v.Kind == ValueKind.State).Select(v => v.State!).Distinct();

        static IComputeDevice? SingleDevice(CompiledModel m)
        {
            var devices = m.Plan.Segments.Select(s => m.Plan.Slots[s.DeviceSlot].Device).Distinct().ToList();
            return devices.Count == 1 && m.Plan.StreamedSegments.Count == 0 ? devices[0] : null;
        }
    }
}
