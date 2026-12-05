using System.Text.RegularExpressions;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

// Matrix products and embedding lookups; weights stay in their (possibly quantized) storage format.
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary>The value as a weight operand: weights/constants are used in place, activations must be dense.</summary>
    private TRef WeightOperand(Value v)
    {
        var r = Ref(v);
        return IsStatic(v) ? r : Dense(r);
    }

    /// <summary>The latest read-ahead of each large mapped table (<see cref="ReadAheadFor"/>).</summary>
    private readonly Dictionary<Models.WeightInfo, TableReadAhead> _tableReadAheads = [];

    private void LowerGather(Node n)
    {
        var ins = n.Inputs;
        var table = Ref(ins[0]);
        var indices = Ref(ins[1]);
        var y = NewDense(n.Output);
        var format = Quant.FormatOf(table.Type)!.Value;
        if (!IsStatic(ins[0]))
        {
            table = Dense(table);
        }

        AddStep(new GatherOp(table, indices, y, format, ReadAheadFor(ins[0], table, indices, format)), table, indices, y);
        _refs[n.Output] = y;
    }

    /// <summary>The read-ahead of the gather of <paramref name="indices"/> from a large memory-mapped table, or null when it needs none.</summary>
    private TableReadAhead? ReadAheadFor(Value table, TRef rows, TRef indices, WeightFormat format)
    {
        if (table.Weight is not { } weight || weight.ByteSize < TableReadAhead.MinTableBytes || !weight.Source.TryGetMapping(out _, out _) || !TableReadAhead.Enabled)
        {
            return null;
        }

        if (_tableReadAheads.TryGetValue(weight, out var readAhead) && readAhead.TryAdd(indices))
        {
            return readAhead;
        }

        _tableReadAheads[weight] = readAhead = new TableReadAhead(rows, rows.Dims[1..].Aggregate(1L, (a, d) => a * d) / Quant.BlockSize(format) * Quant.BlockBytes(format));
        readAhead.TryAdd(indices);
        return readAhead;
    }

    /// <summary>
    /// <c>SHARPLIGHT_CPU_INT_DOT_EXCLUDE=&lt;regex&gt;</c>: matmuls whose weight name matches keep f32 activations even with
    /// <see cref="DeviceFeatures.IntDot"/> (diagnostics: bisecting which products the 8-bit activations move, #125).
    /// </summary>
    private static readonly Regex? s_intDotExclude =
        FeatureToggles.Read("SHARPLIGHT_CPU_INT_DOT_EXCLUDE") is { Length: > 0 } pattern ? new Regex(pattern, RegexOptions.CultureInvariant) : null;

    /// <summary>Whether the matmul (or the expert pair it leads) quantizes its activations to 8 bits for integer dots.</summary>
    private bool UsesIntDot(Node n) => _features.Contains(DeviceFeatures.IntDot)
        && (_options.AllowReducedPrecision || !n.Attributes.Get(StandardOps.F32ActivationsAttribute, false))
        && s_intDotExclude?.IsMatch(n.Inputs[1].Name ?? string.Empty) != true;

    private void LowerMatMul(Node n)
    {
        if (_dynamicInt8.TryGetValue(n, out var dynamicInt8))
        {
            LowerDynamicInt8(n, dynamicInt8);
            return;
        }

        var ins = n.Inputs;
        var x = RowContig(RefF32(ins[0]));
        var w = WeightOperand(ins[1]);
        var format = Quant.FormatOf(w.Type)!.Value;
        var y = NewDense(n.Output);
        bool intDot = UsesIntDot(n);
        CollectInputStatistics(x, null, (ins[1], 1));
        var epilogue = AbsorbEpilogue(n.Output, y, columnBias: true);
        AddStep(new MatMulOp(x, w, y, format, intDot, IsStatic(ins[1]), epilogue), Touched(x, w, y, epilogue?.ColumnBias, epilogue?.Residual));
        _refs[n.Output] = y;
    }

    /// <summary>Additive codebook (AQLM) product: decoded from the codes row by row (<see cref="CodebookMatMulOp"/>).</summary>
    private void LowerCodebookMatMul(Node n)
    {
        var ins = n.Inputs;
        var x = RowContig(RefF32(ins[0]));
        var codes = Ref(ins[1]);
        var books = Ref(ins[2]);
        var scales = Ref(ins[3]);
        var y = NewDense(n.Output);
        AddStep(new CodebookMatMulOp(x, codes, books, scales, y), x, codes, books, scales, y);
        _refs[n.Output] = y;
    }

    /// <summary>Mixture-of-experts matmul: the weight is [experts, N, K] and a per-row index selects the expert.</summary>
    private void LowerMatMulId(Node n)
    {
        var ins = n.Inputs;
        var x = RowContig(RefF32(ins[0]));
        var w = Ref(ins[1]);
        var expertIndex = Dense(Ref(ins[2]));
        if (!IsStatic(ins[1]))
        {
            w = Dense(w);
        }

        var format = Quant.FormatOf(w.Type)!.Value;
        var y = NewDense(n.Output);
        bool intDot = UsesIntDot(n);
        var disk = DiskExperts(ins[1]);
        // A gate / up pair runs as one op when both weights are resident or both are on disk.
        var pair = IsStatic(ins[1]) ? PairedMatMulId(n) : null;
        if (pair is not null && (disk is null) != (DiskExperts(pair.Inputs[1]) is null))
        {
            pair = null;
        }

        int experts = (int)w.Dims[0];
        CollectInputStatistics(x, expertIndex, pair is null ? [(ins[1], experts)] : [(ins[1], experts), (pair.Inputs[1], experts)]);
        if (pair is not null)
        {
            // Gate and up projections of the experts: one pass over both, with the gated activation SiLU(gate) * up when it follows.
            var w2 = Ref(pair.Inputs[1]);
            var y2 = NewDense(pair.Output);
            var disk2 = DiskExperts(pair.Inputs[1]);
            if (GatedActivation(n, pair) is { } gated)
            {
                bool gateFirst = gated.Gate == n;
                var h = NewDense(gated.Mul.Output);
                var (gateWeight, gateOut, upWeight, upOut) = gateFirst ? (w, y, w2, y2) : (w2, y2, w, y);
                var binding = Binding(gateFirst ? disk : disk2, gateFirst ? disk2 : disk);
                AddStep(new MatMulIdOp(x, gateWeight, expertIndex, gateOut, format, intDot, upWeight, upOut, h, disk: binding), x, w, expertIndex, y, w2, y2, h);
                _refs[gated.Silu.Output] = gateOut;
                _refs[gated.Mul.Output] = h;
                _absorbed.Add(gated.Silu);
                _absorbed.Add(gated.Mul);
            }
            else
            {
                AddStep(new MatMulIdOp(x, w, expertIndex, y, format, intDot, w2, y2, disk: Binding(disk, disk2)), x, w, expertIndex, y, w2, y2);
            }

            _refs[n.Output] = y;
            _refs[pair.Output] = y2;
            _absorbed.Add(pair);
            return;
        }

        if (WeightedSlotSum(n) is { } sum && RefF32(sum.Weights) is { IsDense: true } slotWeights)
        {
            // The weighted sum over the slots that follows (an MoE layer's output): written by the product, y is its scratch.
            var summed = NewDense(sum.ReduceSum.Output);
            AddStep(new MatMulIdOp(x, w, expertIndex, y, format, intDot, slotWeights: slotWeights, slotSum: summed, disk: Binding(disk, null)), x, w, expertIndex, y, slotWeights, summed);
            _refs[n.Output] = y;
            _refs[sum.Mul.Output] = y;
            _refs[sum.Permute.Output] = y;
            _refs[sum.ReduceSum.Output] = summed;
            _absorbed.Add(sum.Mul);
            _absorbed.Add(sum.Permute);
            _absorbed.Add(sum.ReduceSum);
            return;
        }

        AddStep(new MatMulIdOp(x, w, expertIndex, y, format, intDot, disk: Binding(disk, null)), x, w, expertIndex, y);
        _refs[n.Output] = y;
    }

    /// <summary>
    /// With <see cref="DeviceOptions.MatMulInputStatistics"/> on the device: a step before the product that adds its activation rows
    /// <paramref name="x"/> to the statistics of each product weight (by weight name, with its expert count) the collector accepts. Nothing
    /// otherwise, and nothing for products whose weight is an activation.
    /// </summary>
    private void CollectInputStatistics(TRef x, TRef? ids, params (Value Weight, int Experts)[] weights)
    {
        if (_device.MatMulInputStatistics is not { } statistics)
        {
            return;
        }

        var entries = weights.Where(w => w.Weight.Kind == ValueKind.Weight)
            .Select(w => statistics.Track(w.Weight.Weight?.Name ?? w.Weight.Name ?? $"value{w.Weight.Id}", w.Experts, checked((int)x.Dims[^1])))
            .OfType<MatMulInputStatistics.Entry>().ToArray();
        if (entries.Length > 0)
        {
            AddStep(new MatMulInputStatsOp(x, ids, entries, statistics.MinRows), ids is null ? [x] : [x, ids]);
        }
    }

    /// <summary>
    /// A next-layer expert prediction (<c>ExpertPrefetch</c>): a step that hands the predicted experts to the expert store, or nothing when
    /// the predicted layer's weights are not on disk.
    /// </summary>
    private void LowerExpertPrefetch(Node n)
    {
        if (_options.DiskExperts is not { } store)
        {
            return;
        }

        var tensors = n.Attributes.Get("weights", "").Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(store.FindByName).OfType<Runtime.Experts.DiskExpertTensor>().ToArray();
        if (tensors.Length == 0)
        {
            return;
        }

        var ids = Dense(Ref(n.Inputs[0]));
        var admission = Runtime.Experts.ExpertPrediction.AdmissionAt((int)n.Attributes.Get("ahead", 1L));
        if (n.Inputs.Length > 1)
        {
            var scores = Dense(Ref(n.Inputs[1]));
            AddStep(new ExpertPrefetchOp(ids, scores, store, tensors, n.Attributes.Get("group", ""), Runtime.Experts.ExpertPrediction.ReadsAhead, admission), ids, scores);
        }
        else
        {
            AddStep(new ExpertPrefetchOp(ids, null, store, tensors, n.Attributes.Get("group", ""), Runtime.Experts.ExpertPrediction.ReadsAhead, admission), ids);
        }
    }

    /// <summary>The disk-backed form of an expert weight (<see cref="CompileOptions.DiskExperts"/>), or null when it is resident.</summary>
    private Runtime.Experts.DiskExpertTensor? DiskExperts(Value weight)
        => weight.Weight is { } w && _options.DiskExperts is { } store ? store.Find(w) : null;

    /// <summary>The expert cache binding of an op whose first (and second) weight are on disk, or null when they are resident.</summary>
    private DiskExpertBinding? Binding(Runtime.Experts.DiskExpertTensor? first, Runtime.Experts.DiskExpertTensor? second)
        => first is null ? null : new DiskExpertBinding(_options.DiskExperts!, first, second);

    /// <summary>
    /// The weighted slot sum after an expert product <paramref name="n"/> ([T, S, N]): <c>ReduceSum(Permute(Mul(y, w), 0, 2, 1))</c> with slot
    /// weights w of [T, S, 1], each node the sole consumer of the previous one; null when the product is not followed by it.
    /// </summary>
    private (Value Weights, Node Mul, Node Permute, Node ReduceSum)? WeightedSlotSum(Node n)
    {
        var shape = n.Output.Shape;
        if (shape.Rank != 3 || SoleConsumer(n.Output) is not { Op.Name: "Mul" } mul || !mul.Output.Shape.Equals(shape))
        {
            return null;
        }

        var weights = mul.Inputs[0] == n.Output ? mul.Inputs[1] : mul.Inputs[0];
        if (weights.Shape.Rank != 3 || !weights.Shape[0].Equals(shape[0]) || !weights.Shape[1].Equals(shape[1]) || weights.Shape[2] is not { IsSymbolic: false, Fixed: 1 }
            || !_refs.ContainsKey(weights) && !IsStatic(weights))
        {
            return null;
        }

        if (SoleConsumer(mul.Output) is not { Op.Name: "Permute" } permute || !permute.Attributes.Get("perm", Array.Empty<int>()).AsSpan().SequenceEqual([0, 2, 1])
            || SoleConsumer(permute.Output) is not { Op.Name: "ReduceSum" } reduce || reduce.Inputs.Length != 1
            || reduce.Output.Shape.Rank != 3 || !reduce.Output.Shape[1].Equals(shape[2]) || reduce.Output.Shape[2] is not { IsSymbolic: false, Fixed: 1 })
        {
            return null;
        }

        return (weights, mul, permute, reduce);
    }

    /// <summary>
    /// The MLP gating of an expert pair <paramref name="a"/> / <paramref name="b"/>: <c>Mul(Silu(gate), up)</c> (either operand order), each
    /// product read only by it and the SiLU only by the Mul, with the products' shape; null when the pair is not followed by it.
    /// </summary>
    private (Node Gate, Node Silu, Node Mul)? GatedActivation(Node a, Node b)
    {
        foreach (var (gate, up) in new[] { (a, b), (b, a) })
        {
            if (SoleConsumer(gate.Output) is { Op.Name: "Silu" } silu && SoleConsumer(silu.Output) is { Op.Name: "Mul" } mul
                && SoleConsumer(up.Output) == mul && mul.Output.Shape.Equals(gate.Output.Shape) && silu.Output.Shape.Equals(gate.Output.Shape))
            {
                return (gate, silu, mul);
            }
        }

        return null;
    }

    private void LowerBatchMatMul(Node n)
    {
        var a = n.Attributes;
        var x = RefF32(n.Inputs[0]);
        var z = RefF32(n.Inputs[1]);
        var y = NewDense(n.Output);
        AddStep(new BatchMatMulOp(x, z, y, a.Get("trans_a", false), a.Get("trans_b", false), a.Get("alpha", 1f)), x, z, y);
        _refs[n.Output] = y;
    }

    /// <summary>
    /// Another MatMulId of this segment not lowered yet that reads the same rows and ids as <paramref name="n"/> with a static weight of the same
    /// shape, type and precision switches (the gate and up projections of a layer's experts), or null. <see cref="DiagnosticSwitches.NoExpertPairs"/> turns it off.
    /// </summary>
    private Node? PairedMatMulId(Node n)
    {
        if (DiagnosticSwitches.NoExpertPairs || !_consumers.TryGetValue(n.Inputs[0], out var readers))
        {
            return null;
        }

        var weight = n.Inputs[1];
        foreach (var m in readers)
        {
            if (m != n && m.Op.Name == "MatMulId" && !_absorbed.Contains(m) && !_refs.ContainsKey(m.Output) && m.Inputs[2] == n.Inputs[2]
                && IsStatic(m.Inputs[1]) && m.Inputs[1].Type == weight.Type && m.Inputs[1].Shape.Equals(weight.Shape)
                && m.Attributes.Get(StandardOps.F32ActivationsAttribute, false) == n.Attributes.Get(StandardOps.F32ActivationsAttribute, false))
            {
                return m;
            }
        }

        return null;
    }
}
