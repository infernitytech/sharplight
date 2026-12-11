using System.Globalization;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Lowers a graph segment into a backend-neutral <see cref="KernelProgram"/>:
/// resolves views to strided tensor references, fuses elementwise chains into generated kernels,
/// specializes library kernels for the concrete shapes/formats, plans activation memory with
/// liveness-based reuse, and records read/write ranges for barrier placement.
/// </summary>
internal sealed partial class GraphLowerer
{
    private readonly GraphSegment _seg;
    private readonly SlangCompiler _compiler;
    private readonly LoweringOptions _opt;
    private readonly List<BufferDecl> _buffers = [];
    private readonly List<KernelLaunch> _launches = [];
    private readonly Dictionary<Value, TensorRef> _refs = [];
    private readonly Dictionary<WeightInfo, BufferDecl> _weightBuffers = [];
    private readonly Dictionary<StateDefinition, BufferDecl> _stateBuffers = [];
    private readonly Dictionary<Value, TensorRef> _inputRefs = [];
    private readonly Dictionary<Value, TensorRef> _outputRefs = [];
    private readonly HashSet<Value> _segmentOutputs;
    private readonly Dictionary<string, int> _scalarSlots = new(StringComparer.Ordinal);
    private readonly Dictionary<string, TensorRef> _producedSymbols = new(StringComparer.Ordinal);
    private readonly BufferDecl _arena;
    private readonly BufferDecl _runtime;
    private readonly ActivationAllocator _alloc = new(DiagnosticSwitches.ArenaFreshLevels, DiagnosticSwitches.ArenaFreshValues);

    /// <summary>Norm output → norm node computed inside its consumer's kernel (delta rule, rope).</summary>
    private readonly Dictionary<Value, Node> _absorbedNorms = [];

    /// <summary>
    /// q / k inputs of a delta rule that repeat each head of a source in place → the source and the repeats: the kernel reads key head
    /// h / repeats of the source (<c>GROUPED_HEADS</c>), so neither the repeat nor (with an absorbed L2 norm) the norm is materialized.
    /// </summary>
    private readonly Dictionary<Value, (Value Source, long Repeats)> _groupedKeyHeads = [];

    /// <summary>Batches served by the dual grouped GEMM of an expert product's halves, per group unit (see <c>LowerExpertHalves</c>).</summary>
    private readonly Dictionary<LoweringUnit, Func<Bindings, bool>> _halvesServed = [];

    /// <summary>Outputs of row gathers read in place by their fused consumer group (see <c>FoldRowGathers</c>).</summary>
    private readonly Dictionary<Value, Node> _foldedGathers = [];

    /// <summary>
    /// Routed expert sums (the [T, N] view of a MoE block's slot sum) whose one reader, a fused group with a row norm, sums the slots
    /// itself where the sum would run as its own launch (<see cref="FindSlotSumReaders"/>), and the slot rows once lowered: null until then.
    /// </summary>
    private readonly Dictionary<Value, SlotSumSource?> _slotSums = [];

    /// <summary>Rope output → rope node computed inside its CacheWrite.</summary>
    private readonly Dictionary<Value, Node> _absorbedRope = [];

    /// <summary>Key cache writes that also lower their layer's query rope and value cache write (see <see cref="GroupLayerRopes"/>).</summary>
    private readonly Dictionary<Node, (Node QueryRope, Node ValueWrite)> _ropeQkv = [];

    /// <summary>View → materialized root value.</summary>
    private readonly Dictionary<Value, Value> _root = [];

    /// <summary>Root → index of the last unit using it.</summary>
    private readonly LastUseMap _lastUse = new();

    /// <summary>Root → indices of the units producing or reading it (ascending; for <see cref="ActivationAllocator.Settled"/>).</summary>
    private readonly Dictionary<Value, List<int>> _accessors = [];

    /// <summary>Per unit (lowering order): its dependency level and the units producing its inputs.</summary>
    private int[] _unitLevels = [];
    private List<int>[] _unitInputs = [];

    /// <summary>The unit being lowered (-1 outside <see cref="LowerUnits"/>) and its ancestors at recent levels (built on demand).</summary>
    private int _unitIndex = -1;
    private HashSet<int>? _recentAncestors;

    /// <summary>The arena placement rule of this lowering, and the rules whose choices it compares with its own (<see cref="ActivationAllocator.Probes"/>).</summary>
    private readonly ArenaPlacementRule _rule;
    private readonly ArenaPlacementRule[] _probeRules;

    private GraphLowerer(GraphSegment seg, SlangCompiler compiler, LoweringOptions opt, ArenaPlacementRule rule, ArenaPlacementRule[] probeRules,
        bool plainRows = false)
    {
        _plainRows = plainRows;
        _seg = seg;
        _compiler = compiler;
        _opt = opt;
        _rule = rule;
        _probeRules = probeRules;
        if (opt.OrdersEveryDispatch)
        {
            _splitScratch = new BufferDecl?[1];
            _splitArrivals = new BufferDecl?[1];
        }

        _segmentOutputs = [.. seg.Outputs];
        _runtime = NewBuffer(BufferKind.Runtime, "runtime", 256);
        _arena = NewBuffer(BufferKind.Activations, "activations", 0);
        var scalars = seg.Graph.RuntimeScalars.OrderBy(s => s == WellKnown.PastScalar ? "" : s, StringComparer.Ordinal).ToList();
        for (int i = 0; i < scalars.Count; i++)
        {
            _scalarSlots[scalars[i]] = i;
        }
    }

    /// <summary>Lowers a graph segment into kernel launches with their buffers and hazard information.</summary>
    /// <param name="segment">The segment to lower; every node must satisfy <see cref="Supports"/>.</param>
    /// <param name="compiler">Compiler for the library and generated kernels (thread-safe).</param>
    /// <param name="options">Target, device limits and features the generated code may rely on.</param>
    /// <returns>The backend-neutral program; the lowerer is single-use and not thread-safe, but separate calls are independent.</returns>
    /// <exception cref="NotSupportedException">A node has no lowering for its shapes or types.</exception>
    /// <exception cref="KernelCompilationException">A kernel failed to compile.</exception>
    public static KernelProgram Lower(GraphSegment segment, SlangCompiler compiler, LoweringOptions options)
    {
        var rule = DiagnosticSwitches.ArenaRule;
        ArenaPlacementRule[] others = options.PlacementAlternatives && DiagnosticSwitches.ArenaFreshLevels > 0 && options.MatMulInputStatistics is null
            ? [.. Enum.GetValues<ArenaPlacementRule>().Where(r => r != rule)]
            : [];
        var lowerer = new GraphLowerer(segment, compiler, options, rule, others);
        var program = lowerer.Run();
        if (lowerer.InvariantRows > 0 && DiagnosticSwitches.RowInvariantSteps && program.ProducedSymbols.Count == 0 && program.InputStatistics.Count == 0)
        {
            // The plain form for the steps that are no speculative verification (#794): the same segment lowered as a compile without
            // row-invariant rows, run over this program's buffers when the step binds WellKnown.RowInvariantStepSymbol to 0.
            var plain = new GraphLowerer(segment, compiler, options, rule, [], plainRows: true);
            if (RowInvariantSteps.Merge(program, lowerer._arena, plain.Run(), plain._arena) is { } merged)
            {
                return merged;
            }
        }

        // Not for stateful programs (decoders: steps of few independent launches) nor ones CUDA orders by batches.
        if (others.Length == 0 || program.Launches.Count > PlacementAlternatives.MaxLaunches
            || program.Buffers.Any(b => b.Kind == BufferKind.State))
        {
            return program;
        }

        // Rules that chose another place at least once lower the segment differently from the first fresh-avoiding placement on (#608).
        var alternatives = new List<IReadOnlyList<KernelLaunch>>();
        for (int k = 0; k < others.Length; k++)
        {
            if (!lowerer._alloc.Disagreed[k])
            {
                continue;
            }

            var other = new GraphLowerer(segment, compiler, options, others[k], []);
            var alternative = other.Run();
            if (PlacementAlternatives.Map(program, lowerer._arena, alternative, other._arena, alternatives) is { } launches)
            {
                alternatives.Add(launches);
                lowerer._arena.Bytes = Math.Max(lowerer._arena.Bytes, other._arena.Bytes);
            }
        }

        program.PlacementAlternatives = alternatives;
        return program;
    }

    // ---- main --------------------------------------------------------------------------------
    private KernelProgram Run()
    {
        var formed = FormUnits();
        var units = Schedule(formed);
        if (!ReferenceEquals(units, formed) && PrefersGraphOrder(formed, units))
        {
            // Sorting by level would hold far more activations at once (#1273): keep graph order, with the levels Schedule set.
            units = formed;
            _graphOrder = true;
        }

        PlanChannelsLastConcats(units);
        PlanConvConcatInputs(units);
        PlanScaledConvInputs(units);
        PlanInt8ConvInputs(units);
        PlanPoolHeads(units);
        PlanScaledConcatTargets(units);
        PlanConcatSlices(units);
        if (_permutedSliceInputs.Count > 0)
        {
            // Concatenations with permuted inputs computed in place copy only their other inputs: schedule them by those (#437).
            units = Schedule(units, _permutedSliceInputs, byLevel: !_graphOrder);
        }

        // Multi-output groups emit their launches after their last member: no reader of a member may come between (#1935).
        units = GatherMultiGemmMembers(units);

        PlanConvPools(units);
        PlanInt8Residuals(units);
        ComputeLiveness(units);
        ExtendChannelsLastSources();
        ExtendInt8Residuals();
        ExtendConvConcatParts();
        ExtendScaledConcatTargets();
        PlanSharedConcatBuffers(units);
        LowerUnits(units);
        CopyNonMaterializedOutputs();
        foreach (var check in _deferredCopyChecks)
        {
            check();
        }

        CheckBf16Planes();

        _arena.Bytes = Math.Max(256, _alloc.HighWater);
        var resetLaunches = BuildResetLaunches();
        return new KernelProgram
        {
            Buffers = WithoutUnusedWeights(resetLaunches),
            Launches = _launches,
            ResetLaunches = resetLaunches,
            InputRefs = _inputRefs,
            OutputRefs = _outputRefs,
            RuntimeBuffer = _runtime,
            ScalarSlots = _scalarSlots,
            Symbols = CollectSymbols(),
            ProducedSymbols = _producedSymbols,
            InputStatistics = _inputStatistics,
            InputStatisticsCollector = _inputStatistics.Count > 0 ? _opt.MatMulInputStatistics : null,
        };
    }

    /// <summary>
    /// The buffers without weights no launch reads, e.g. the f32 copy of a weight that every consumer reads in a derived form
    /// (the split f16 parts): they are neither allocated nor uploaded.
    /// </summary>
    private List<BufferDecl> WithoutUnusedWeights(IReadOnlyList<KernelLaunch> resetLaunches)
    {
        var used = new HashSet<BufferDecl>();
        foreach (var launch in _launches.Concat(resetLaunches))
        {
            foreach (var arg in launch.Args)
            {
                if (arg is PointerArg pointer)
                {
                    used.Add(pointer.Buffer);
                }
            }

            foreach (var range in launch.Reads.Concat(launch.Writes))
            {
                used.Add(range.Buffer);
            }
        }

        foreach (var r in _inputRefs.Values.Concat(_outputRefs.Values))
        {
            used.Add(r.Buffer);
        }

        return [.. _buffers.Where(b => b.Kind != BufferKind.Weight || used.Contains(b))];
    }

    private void LowerUnits(List<LoweringUnit> units)
    {
        IndexUnitInputs(units);
        IndexSiblings(units);
        _alloc.Settled = SettledFor(_rule);
        _alloc.Probes = [.. _probeRules.Select(SettledFor)];
        // Memory of dead values is only recycled once a later dependency level starts: reusing it within the
        // same level would add a write-after-read hazard (and a barrier) between otherwise independent launches.
        var deferred = new List<(Value Root, int Level)>();
        int? batchLevel = null;
        for (int index = 0; index < units.Count; index++)
        {
            var unit = units[index];
            if (unit.Level != batchLevel)
            {
                // The generated kernels of one level share a launch (GraphLowerer.LaunchBatch.cs); the next level's may read them.
                FlushBatch();
                batchLevel = unit.Level;
                _levelLaunchStart = _launches.Count;
            }

            _alloc.Level = unit.Level;
            _unitIndex = index;
            _currentUnit = unit;
            _recentAncestors = null;
            FreeDeadValues(deferred, unit.Level);
            CollectInputStatistics(unit, after: false);
            _batchCapturing = !unit.IsView;
            LowerUnit(unit);
            _batchCapturing = false;
            CollectInputStatistics(unit, after: true);
            if (unit.Node is { } lowered)
            {
                NoteMatMulLowered(lowered);
            }

            FreeSplitScratch();

            foreach (var root in _lastUse.EndingAt(index))
            {
                deferred.Add((root, unit.Level));
            }
        }

        FlushBatch();
        _unitIndex = -1;
        _currentUnit = null;
    }

    /// <summary>The allocator's <see cref="ActivationAllocator.Settled"/> function under <paramref name="rule"/> (null: every fresh range counts).</summary>
    private Func<object, bool>? SettledFor(ArenaPlacementRule rule)
        => rule == ArenaPlacementRule.Levels ? null : owner => AccessesSettled(owner, rule);

    /// <summary>Records each unit's level and the units producing its inputs (<see cref="AccessesSettled"/>).</summary>
    private void IndexUnitInputs(List<LoweringUnit> units)
    {
        var producer = new Dictionary<Value, int>();
        _unitLevels = new int[units.Count];
        _unitInputs = new List<int>[units.Count];
        for (int i = 0; i < units.Count; i++)
        {
            _unitLevels[i] = units[i].Level;
            var inputs = new List<int>();
            foreach (var n in units[i].Nodes)
            {
                foreach (var v in n.Inputs.Concat(n.Writes))
                {
                    if (producer.TryGetValue(v, out int p) && p != i && !inputs.Contains(p))
                    {
                        inputs.Add(p);
                    }
                }
            }

            foreach (var n in units[i].Nodes)
            {
                foreach (var o in n.Outputs)
                {
                    producer[o] = i;
                }
            }

            _unitInputs[i] = inputs;
        }
    }

    /// <summary>
    /// True when every unit that accessed the bytes of <paramref name="owner"/> (a root value: its producer and readers; a boxed unit index:
    /// that unit's scratch) is an ancestor of the unit being lowered or lies more levels back than fresh bytes can: a writer there waits
    /// for those accesses through its inputs anyway, so reusing the bytes adds no hazard (#595).
    /// </summary>
    private bool AccessesSettled(object owner, ArenaPlacementRule rule)
    {
        if (_unitIndex < 0)
        {
            return false;
        }

        int oldest = _unitLevels[_unitIndex] - _alloc.FreshLevels - 1;
        if (owner is int unit)
        {
            return Settled(unit, oldest, rule);
        }

        if (owner is not Value root || !_accessors.TryGetValue(root, out var accessors))
        {
            return false;
        }

        foreach (int a in accessors)
        {
            if (!Settled(a, oldest, rule))
            {
                return false;
            }
        }

        return !_lastUse.TryGetValue(root, out int last) || last >= _unitLevels.Length || Settled(last, oldest, rule);
    }

    /// <summary>
    /// True when unit <paramref name="unit"/> lies below level <paramref name="oldest"/> or is an ancestor of the current unit (under
    /// <see cref="ArenaPlacementRule.DirectInputs"/>: one of its direct producers).
    /// </summary>
    private bool Settled(int unit, int oldest, ArenaPlacementRule rule)
    {
        if (unit >= _unitIndex)
        {
            return false;
        }

        if (_unitLevels[unit] < oldest)
        {
            return true;
        }

        if (rule == ArenaPlacementRule.DirectInputs)
        {
            return _unitInputs[_unitIndex].Contains(unit);
        }

        if (_recentAncestors is null)
        {
            // Levels never rise along an input edge, so ancestors at level >= oldest are reached through such units only.
            _recentAncestors = [];
            var stack = new Stack<int>();
            stack.Push(_unitIndex);
            while (stack.Count > 0)
            {
                foreach (int p in _unitInputs[stack.Pop()])
                {
                    if (_unitLevels[p] >= oldest && _recentAncestors.Add(p))
                    {
                        stack.Push(p);
                    }
                }
            }
        }

        return _recentAncestors.Contains(unit);
    }

    /// <summary>Releases the memory of values whose last use was in an earlier dependency level than <paramref name="level"/>.</summary>
    private void FreeDeadValues(List<(Value Root, int Level)> deferred, int level)
    {
        deferred.RemoveAll(entry =>
        {
            if (entry.Level >= level)
            {
                return false;
            }

            _alloc.Free(entry.Root, entry.Root);
            FreeCell(entry.Root, level);
            ReleaseRootScratch(entry.Root);
            return true;
        });
    }

    private void LowerUnit(LoweringUnit unit)
    {
        if ((unit.Node ?? (unit.Fused is [var only] ? only : null)) is { } single && TryLowerChannelsLastPart(single))
        {
            return;
        }

        if (unit.Dual is { } dual)
        {
            if (dual.A.Op.Name == "MatMulId")
            {
                LowerDualMatMulId(dual.A, dual.B, unit.Gathers ?? [], unit.Fused!, unit.FusedOutputs![0]);
            }
            else if (dual.A.Op.Name == "CodebookMatMul")
            {
                LowerDualCodebookMatMul(dual.A, dual.B, unit.Fused!, unit.FusedOutputs![0]);
            }
            else
            {
                LowerDualMatMul(dual.A, dual.B, unit.Fused!, unit.FusedOutputs![0]);
            }

            FreeTemps();
        }
        else if (unit.ExpertSum is { } sum)
        {
            LowerExpertSum(sum.Product, unit.Gathers ?? [], unit.Fused!, sum.Permute, sum.Reduce);
            FreeTemps();
        }
        else if (unit.ConvHead is { } conv)
        {
            var codes = unit.ConvCodes;
            LowerConv2d(conv, new ConvEpilogue(unit.Fused!, unit.FusedOutputs!.First(v => v != codes), codes), unit.PoolTail is { } tail ? ConvPoolOf(tail, conv) ?? throw new InvalidOperationException($"conv {conv.Output.Name}: the planned pool no longer applies.") : null);
            FreeTemps();
        }
        else if (unit is { MatMulHead: not null, NormTail: not null })
        {
            LowerResidualMatMul(unit);
            FreeTemps();
        }
        else if (unit.MatMulHead is { } matmulHead)
        {
            // A product sliced into column members (#1710): the int8 MMA GEMM may store the members' groups (NativeMmqEpilogueSource).
            _slicedHead = unit.SlicedEpilogues is null ? null : unit;
            var epilogue = new MatMulEpilogue(unit.Fused!, unit.FusedOutputs![0]);
            // A hyper-connection stream mix over the group's output (#2819): where the hand-written f16 GEMM's store writes the mix, neither
            // the product with its group nor the mix group's launch runs.
            var beforeMix = _launchCondition;
            if (unit.StreamMix is { } mix && EmitStreamMixGemm(matmulHead, epilogue, mix) is { } mixServed)
            {
                _streamMixServed[mix.Group] = mixServed;
                _launchCondition = b => (beforeMix?.Invoke(b) ?? true) && !mixServed(b);
            }

            LowerMatMulEpilogue(matmulHead, epilogue);
            _launchCondition = beforeMix;
            _slicedHead = null;
            FreeTemps();
        }
        else if (unit.Fused is not null)
        {
            // The group of an expert product's halves runs only for the batches its dual grouped GEMM does not serve, a column member
            // of a sliced product (#1710) only for those whose int8 MMA GEMM did not store it.
            var outer = _launchCondition;
            if (_halvesServed.Remove(unit, out var served))
            {
                _launchCondition = b => (outer?.Invoke(b) ?? true) && !served(b);
            }

            // A stream mix runs only for the batches whose gate GEMM did not store it (#2819).
            if (_streamMixServed.Remove(unit, out var mixed))
            {
                var before = _launchCondition;
                _launchCondition = b => (before?.Invoke(b) ?? true) && !mixed(b);
            }

            // An attention output's codes run only for the batches whose attention did not write their q8_1 rows (#1715).
            if (AttentionCodesServed(unit) is { } codesServed)
            {
                var before = _launchCondition;
                _launchCondition = b => (before?.Invoke(b) ?? true) && !codesServed(b);
            }

            // A gated attention output runs only for the batches whose attention did not write the product (#1480).
            var gate = AttentionGateServed(unit);
            if (gate?.Served is { } gateServed)
            {
                var before = _launchCondition;
                _launchCondition = b => (before?.Invoke(b) ?? true) && !gateServed(b);
            }

            LowerElementwise(unit.Fused, unit.FusedOutputs!, unit.NormTail, unit.NormHead, poolHead: unit.PoolHead);
            if (_slicedMemberCopies.TryGetValue(unit, out var kvCopy))
            {
                // A column member whose f16 K / V copy the product's store writes (#1940): converted where this group ran instead.
                EmitKvHalfConversion(kvCopy, unit.Fused, _ => true);
            }

            _launchCondition = outer;
            if (gate is not null)
            {
                EmitAttentionGateCodes(gate);
            }
        }
        else if (unit.Halves is { } halves && unit.Node!.Op.Name == "MatMulId")
        {
            LowerExpertHalves(unit.Node, unit.BiasAdd, unit.Gathers?.FirstOrDefault(), halves);
            FreeTemps();
        }
        else if (unit.BiasAdd is { } biasAdd)
        {
            if (unit.Node!.Op.Name == "MatMulId")
            {
                LowerExpertBias(unit.Node, biasAdd, unit.Gathers![0]);
            }
            else
            {
                LowerMatMulBias(unit.Node, biasAdd);
            }

            FreeTemps();
        }
        else
        {
            LowerNode(unit.Node!);
        }
    }

    /// <summary>Segment outputs that are views (or inputs) need a dense copy in an output buffer.</summary>
    private void CopyNonMaterializedOutputs()
    {
        foreach (var output in _seg.Outputs)
        {
            if (_outputRefs.ContainsKey(output))
            {
                continue;
            }

            var src = Ref(output);
            var dst = Dense(NewBuffer(BufferKind.Output, "out:" + output.Name, 0), output);
            dst.Buffer.Bytes = dst.MaxBytes;
            EmitCopy(src, dst, $"copy {output.Name}");
            _outputRefs[output] = dst;
        }
    }

    /// <summary>
    /// Symbolic dimensions (other than the context length, expressions of it, and the counts the segment computes itself) the segment's
    /// tensors depend on, and the per-step symbols that no tensor has but launches read (<see cref="_stepSymbols"/>).
    /// </summary>
    private List<string> CollectSymbols()
        => [.. _seg.Nodes.SelectMany(n => n.Outputs.Concat(n.Inputs)).Select(v => v.Shape.Symbol).OfType<string>()
            .Where(s => !OnlyContext(s) && !_producedSymbols.ContainsKey(s)).Concat(_stepSymbols).Distinct()];

    /// <summary>
    /// Per-step symbols that are no tensor dimension but choose launches or grids (<see cref="WellKnown.EmptyRunsStepSymbol"/>): they key a
    /// segment's recorded steps like the dimensions do.
    /// </summary>
    private readonly HashSet<string> _stepSymbols = new(StringComparer.Ordinal);

    /// <summary>Whether <paramref name="symbol"/> is the context length or an expression of it alone (fixed when the segment is compiled).</summary>
    private static bool OnlyContext(string symbol)
        => symbol == WellKnown.ContextSymbol
            || (!SymbolicExpression.IsSymbolName(symbol) && SymbolicExpression.Parse(symbol).Atoms().All(a => a == WellKnown.ContextSymbol));

    /// <summary>
    /// A host-readable i32 slot into which a kernel writes the value of the data-dependent symbol <paramref name="symbol"/>
    /// (see <see cref="KernelProgram.ProducedSymbols"/>).
    /// </summary>
    private TensorRef ProduceSymbol(string symbol)
    {
        var slot = new TensorRef(NewBuffer(BufferKind.Output, "count:" + symbol, 16), 0, DataType.I32, [1], [1], null);
        _producedSymbols[symbol] = slot;
        return slot;
    }

    private Value RootOf(Value v)
    {
        // A slice may lie in a value that is itself a slice of a concatenation (TryPlanPermutedSlice): follow the chain to its end.
        while (_root.TryGetValue(v, out var r) && r != v)
        {
            v = r;
        }

        return v;
    }

    // ---- buffers & refs ----------------------------------------------------------------------
    private BufferDecl NewBuffer(BufferKind kind, string name, long bytes, WeightInfo? w = null, StateDefinition? s = null, byte[]? init = null)
    {
        var b = new BufferDecl { Id = _buffers.Count, Kind = kind, Name = name, Bytes = bytes, Weight = w, State = s, InitialData = init };
        _buffers.Add(b);
        return b;
    }

    private long Bound(Dim d) => d.IsSymbolic ? _opt.Compile.Bound(d.Symbol!) : d.Fixed;

    private long[] BoundShape(Shape s) => [.. s.Dims.Select(Bound)];

    private TensorRef Dense(BufferDecl buf, Value v, long byteOffset = 0)
    {
        var shape = BoundShape(v.Shape);
        return new TensorRef(buf, byteOffset, v.Type, shape, TensorRef.DenseStrides(shape), v.Shape.Symbol);
    }

    /// <summary>
    /// True for expert tensors in MXFP4 ([E, N, K], N % 16 == 0) whose consumers (the MatMulId kernels) read the aligned
    /// <see cref="WeightRepack.Mxfp4Split"/> layout.
    /// </summary>
    private static bool UseMxfp4Repack(WeightInfo w)
        => !DiagnosticSwitches.NoWeightRepack && DiagnosticSwitches.Mxfp4Repack && w.Type == DataType.MXFP4 && w.Shape.Rank == 3
           && w.Shape.Dims.All(d => !d.IsSymbolic) && w.Shape[1].Fixed % WeightRepacker.Mxfp4GroupRows == 0 && w.Shape[2].Fixed % 32 == 0;

    /// <summary>
    /// The aligned split layout for block-scaled FP8 weights (<see cref="WeightRepack.Fp8B32Split"/>,
    /// <see cref="WeightRepack.Fp8B128Split"/>) when their rows are a multiple of 16 bytes, else null.
    /// <c>SHARPLIGHT_REPACK_FP8=0</c> keeps the stored block layout.
    /// </summary>
    private static WeightRepack? Fp8SplitRepack(WeightInfo w)
    {
        if (DiagnosticSwitches.NoWeightRepack || !DiagnosticSwitches.Fp8Repack || w.Shape.Rank < 1 || w.Shape[-1].IsSymbolic)
        {
            return null;
        }

        long k = w.Shape[-1].Fixed;
        if (w.Type == DataType.F8E4M3_B128 && k % 512 == 0)
        {
            return WeightRepack.Fp8B128Split;
        }

        return w.Type == DataType.F8E4M3_B32 && k % 128 == 0 ? WeightRepack.Fp8B32Split : null;
    }

    /// <summary>
    /// The weight a buffer holds for <paramref name="w"/>: its Q4_0 / Q8_0 form where <see cref="LoweringOptions.SymmetricZeroBlocks"/> applies
    /// (one derived source per model weight, so every compilation uploads the same), else <paramref name="w"/>. Streamed weights keep the stored
    /// blocks (they are copied from the mapped file at every execution).
    /// </summary>
    private WeightInfo SymmetricBlockWeight(WeightInfo w)
    {
        if (!_opt.SymmetricZeroBlocks || !w.SymmetricZero || _opt.Compile.StreamWeights || SymmetricBlockSource.Target(w.Type) is not { } type)
        {
            return w;
        }

        return DerivedWeightCache.Get(w, "symmetric-blocks", () => new WeightInfo
        {
            Name = w.Name, Type = type, Shape = w.Shape, Source = new SymmetricBlockSource(w.Source, w.Type), InputOrder = w.InputOrder,
            Activations = w.Activations,
        });
    }

    /// <summary>
    /// K divisor from which Q8_0 weights take <see cref="WeightRepack.Q8_0Split"/>: 64 keeps the row bytes (17 K / 16) and the scale part
    /// (K / 16) multiples of 4, so the quants are 4-byte aligned (8 / 16 from K % 128 / 256; the kernels read them by <c>Q8R_ALIGN</c>).
    /// So gpt-oss's q8_0 LM head [2880 → 201088] reaches the int8 GEMMs (#1449; at K % 128 only it stayed in the 34-byte blocks).
    /// </summary>
    private const long Q8_0SplitMinK = 64;

    /// <summary>
    /// Sets the device-friendly layout of weight buffer <paramref name="wb"/> of <paramref name="v"/> where one applies (aligned quants for wide
    /// loads; the same byte size except <see cref="WeightRepack.Nvfp4GsPlanar"/>, see <see cref="WeightRepacker.RepackedBytes"/>).
    /// </summary>
    private void ChooseRepack(Value v, BufferDecl wb)
    {
        var w = wb.Weight ?? v.Weight!;
        if (!DiagnosticSwitches.NoWeightRepack && w.Type == DataType.Q8_0 && w.Shape.Rank >= 1 && !w.Shape[-1].IsSymbolic && w.Shape[-1].Fixed % Q8_0SplitMinK == 0)
        {
            wb.Repack = WeightRepack.Q8_0Split;
            wb.RepackRowElements = w.Shape[-1].Fixed;
        }
        else if (UseMxfp4Repack(w))
        {
            wb.Repack = WeightRepack.Mxfp4Split;
            wb.RepackRowElements = w.Shape[-1].Fixed;
        }
        else if (NativeFp4PlanarWeight(v))
        {
            wb.Repack = w.Type == DataType.NVFP4_GS ? WeightRepack.Nvfp4GsPlanar : WeightRepack.Nvfp4Planar;
            wb.RepackRowElements = w.Shape[-1].Fixed;
        }
        else if (NativeFp8GroupedWeight(v))
        {
            wb.Repack = Fp8BlockScaled || DiagnosticSwitches.Fp8Ue8m0WeightsOnly ? WeightRepack.Fp8B128GroupedUe8m0 : WeightRepack.Fp8B128Grouped;
            wb.RepackRowElements = w.Shape[-1].Fixed;
        }
        else if (Fp8SplitRepack(w) is { } fp8Split)
        {
            wb.Repack = fp8Split;
            wb.RepackRowElements = w.Shape[-1].Fixed;
        }
        else if (LibraryHalfWeight(v))
        {
            wb.Repack = WeightRepack.Bf16ToF16;
            wb.RepackRowElements = w.Shape[-1].Fixed;
        }
        else if (CompactQ4zWeight(v, w))
        {
            wb.Repack = WeightRepack.Q4zG32Compact;
            wb.RepackRowElements = w.Shape[-1].Fixed;
        }
    }

    /// <summary>Returns the tensor reference of a value, materializing leaves (weights, states, inputs) on demand.</summary>

    private TensorRef Ref(Value v)
    {
        if (_refs.TryGetValue(v, out var r))
        {
            return r;
        }

        switch (v.Kind)
        {
            case ValueKind.Weight:
                var w = v.Weight!;
                if (!_weightBuffers.TryGetValue(w, out var wb))
                {
                    var stored = SymmetricBlockWeight(w);
                    _weightBuffers[w] = wb = NewBuffer(BufferKind.Weight, stored.Name, stored.ByteSize, w: stored);
                    // Streamed and sparse expert compilations keep the stored layout: they copy their weights from the mapped file at every
                    // execution, which page-locked or imported pages allow without the host (repacking would take it, and staging).
                    if (!_opt.Compile.StreamWeights)
                    {
                        ChooseRepack(v, wb);
                        // The device layout's size (smaller than the stored bytes for Nvfp4GsPlanar, #1269, and Q4zG32Compact, #2344).
                        wb.Bytes = WeightRepacker.RepackedBytes(wb.Repack, wb.RepackRowElements, wb.Bytes);
                    }
                }

                r = Dense(wb, v);
                if (wb.Weight is { } held && held.Type != w.Type)
                {
                    r = r with { Type = held.Type };
                }

                if (wb.Repack == WeightRepack.Q8_0Split)
                {
                    r = r with { Type = ShaderTypes.Q8_0R };
                }
                else if (wb.Repack == WeightRepack.Mxfp4Split)
                {
                    r = r with { Type = ShaderTypes.MXFP4R };
                }
                else if (wb.Repack == WeightRepack.Fp8B32Split)
                {
                    r = r with { Type = ShaderTypes.F8E4M3_B32R };
                }
                else if (wb.Repack == WeightRepack.Fp8B128Split)
                {
                    r = r with { Type = ShaderTypes.F8E4M3_B128R };
                }
                else if (wb.Repack is WeightRepack.Fp8B128Grouped or WeightRepack.Fp8B128GroupedUe8m0)
                {
                    r = r with { Type = ShaderTypes.F8E4M3_B128G };
                }
                else if (wb.Repack is WeightRepack.Nvfp4Planar or WeightRepack.Nvfp4GsPlanar)
                {
                    r = r with { Type = wb.Repack == WeightRepack.Nvfp4GsPlanar ? ShaderTypes.NVFP4P_GS : ShaderTypes.NVFP4P };
                }
                else if (wb.Repack == WeightRepack.Bf16ToF16)
                {
                    r = r with { Type = DataType.F16 };
                }
                else if (wb.Repack == WeightRepack.Q4zG32Compact)
                {
                    r = r with { Type = ShaderTypes.Q4Z_G32C };
                }

                break;
            case ValueKind.State:
                var s = v.State!;
                if (!_stateBuffers.TryGetValue(s, out var sb))
                {
                    _stateBuffers[s] = sb = NewBuffer(BufferKind.State, s.Name, PlacementPlanner.StateBytes(s, _opt.Compile), s: s);
                }

                r = Dense(sb, v);
                break;
            case ValueKind.Constant:
                r = Dense(NewBuffer(BufferKind.Weight, "const:" + v.Name, v.ConstantData!.Length, init: v.ConstantData), v);
                break;
            default:
                // Graph input, or an activation produced by a previous segment.
                var ib = NewBuffer(BufferKind.Input, "in:" + v.Name, 0);
                r = Dense(ib, v);
                ib.Bytes = Math.Max(16, r.MaxBytes);
                _inputRefs[v] = r;
                break;
        }
        _refs[v] = r;
        return r;
    }

    /// <summary>Allocates a dense result tensor for a node output (activation arena or output buffer).</summary>
    private TensorRef Produce(Value v)
    {
        if (_refs.TryGetValue(v, out var existing))
        {
            return existing; // fused launch + its unfused fallback launches
        }

        TensorRef r;
        if (_sharedConcatBuffers.TryGetValue(v, out var shared))
        {
            // A later member of a shared concatenation buffer (PlanSharedConcatBuffers): the owner allocates.
            r = Produce(shared.Owner) with { Symbol = v.Shape.Symbol };
        }
        else if (_concatSlices.TryGetValue(v, out var slice))
        {
            r = ConcatSlice(v, slice);
        }
        else if (_segmentOutputs.Contains(v))
        {
            var ob = NewBuffer(BufferKind.Output, "out:" + v.Name, 0);
            r = Dense(ob, v);
            ob.Bytes = Math.Max(16, r.MaxBytes);
            _outputRefs[v] = r;
        }
        else
        {
            var shape = BoundShape(v.Shape);
            long bytes = v.Type.ByteSize(shape.Aggregate(1L, (a, b) => a * b));
            r = TakeCell(v, bytes) is { } cell
                ? new TensorRef(cell, 0, v.Type, shape, TensorRef.DenseStrides(shape), v.Shape.Symbol)
                : new TensorRef(_arena, _alloc.Allocate(v, Math.Max(bytes, 16)), v.Type, shape, TensorRef.DenseStrides(shape), v.Shape.Symbol);
        }
        _refs[v] = r;
        return r;
    }

    private static PointerArg Pointer(TensorRef r) => new(r.Buffer, r.ByteOffset);

    private static BufferRange Range(TensorRef r) => new(r.Buffer, r.ByteOffset, r.ByteOffset + r.MaxBytes);

    private static string Num(double v) => v.ToString("R", CultureInfo.InvariantCulture);
    internal static string F(float v)
    {
        if (float.IsPositiveInfinity(v))
        {
            return "(1.0/0.0)";
        }

        if (float.IsNegativeInfinity(v))
        {
            return "(-1.0/0.0)";
        }

        var s = v.ToString("R", CultureInfo.InvariantCulture);
        if (!s.Contains('.') && !s.Contains('E') && !s.Contains('e'))
        {
            s += ".0";
        }

        return s;
    }

    private KernelArg TokenArg(TensorRef r, long multiplier = 1) =>
        r.Symbol is null ? new UIntArg((uint)(r.Shape[0] * multiplier)) : new SymbolArg(r.Symbol, multiplier);

    internal static long Rows(Bindings b, TensorRef r) => r.Symbol is null ? r.Shape[0] : b[r.Symbol];

    private Dictionary<string, string> Macros(params (string, object)[] items)
    {
        // Sized for the items: the callers' macro sets have dozens of entries, and growing them was a measurable part of lowering (#1952).
        var d = new Dictionary<string, string>(items.Length + 2, StringComparer.Ordinal) { ["SG"] = _opt.SubgroupSize.ToString(CultureInfo.InvariantCulture) };
        if (Fp8BlockScaled)
        {
            // Power-of-two scales of every E4M3 activation row (e4m3.slang), which the block-scaled FP8 GEMM needs.
            d["E4M3_UE8M0"] = "1";
        }

        foreach (var (k, v) in items)
        {
            d[k] = v switch
            {
                bool b => b ? "1" : "0",
                float f => F(f),
                double x => Num(x),
                _ => Convert.ToString(v, CultureInfo.InvariantCulture)!,
            };
        }

        return d;
    }

    private CompiledKernel Lib(string file, string entry, Dictionary<string, string> macros)
        => _compiler.CompileLibrary(file, entry, _opt.Target, macros, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);

    /// <summary>Extra condition for launches emitted while set (conditional fallback launches).</summary>
    private Func<Bindings, bool>? _launchCondition;

    /// <summary>Write group of the launches emitted while set (see <see cref="KernelLaunch.WriteGroup"/>).</summary>
    private object? _writeGroup;

    /// <summary>Disjoint-access group of the launches emitted while set (see <see cref="KernelLaunch.DisjointGroup"/>).</summary>
    private object? _disjointGroup;

    private void Emit(string name, IEnumerable<Node> nodes, IReadOnlyList<KernelVariant> variants, IReadOnlyList<KernelArg> args,
        IEnumerable<TensorRef> reads, IEnumerable<TensorRef> writes)
    {
        if (_launchCondition is { } cond)
        {
            variants = [.. variants.Select(v => v with { When = b => cond(b) && v.When(b) })];
        }

        CheckSplitScratchHeld(name, reads, writes);
        BufferRange[] written = [.. writes.Select(Range)];
        BufferRange[] read = [.. reads.Select(Range)];
        Node[] launchNodes = [.. nodes];
        variants = GuardBf16Writers(launchNodes, variants, written);
        FlushBatchBefore(read, written);
        object? group = _writeGroup;
        if (group is null && written.Length > 0 && _sliceWriteGroups.TryGetValue(written[0].Buffer, out var sliceGroup)
            && written.All(w => w.Buffer == written[0].Buffer))
        {
            group = sliceGroup;
        }

        _launches.Add(new KernelLaunch
        {
            Name = name,
            Variants = variants,
            Args = WithGridArgument(args),
            Reads = read,
            Writes = written,
            Nodes = launchNodes,
            WriteGroup = group,
            DisjointGroup = _disjointGroup,
        });
    }

    private static KernelVariant Always(CompiledKernel k, Func<Bindings, Grid> grid) => new(_ => true, k, grid);

    // ---- reset -------------------------------------------------------------------------------
    private List<KernelLaunch> BuildResetLaunches()
    {
        var list = new List<KernelLaunch>();
        if (_stateBuffers.Count == 0)
        {
            return list;
        }

        var k = Lib("data.slang", "fill", Macros());
        foreach (var b in _stateBuffers.Values)
        {
            uint count = (uint)(b.Bytes / 4);
            uint groups = Math.Min(65535u, Grid.Div(count, 256));
            list.Add(new KernelLaunch
            {
                Name = "reset " + b.Name,
                Variants = [Always(k, _ => new Grid(groups))],
                Args = [new PointerArg(b, 0), new UIntArg(count), new UIntArg(0), new UIntArg(groups * 256)],
                Reads = [],
                Writes = [new BufferRange(b, 0, b.Bytes)],
            });
        }
        return list;
    }
}
