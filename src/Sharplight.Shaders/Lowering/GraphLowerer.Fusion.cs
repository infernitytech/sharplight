using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    // ---- units & fusion ----------------------------------------------------------------------
    private static bool IsFusable(Node n) =>
        s_elementwise.Contains(n.Op.Name) && n.Outputs[0].Type == DataType.F32 &&
        n.Inputs.All(i => !i.Type.IsQuantized && (i.Type == DataType.F32 || i.Type == DataType.F16 || i.Type == DataType.BF16));

    /// <summary>
    /// Groups the segment's nodes into scheduling units: elementwise chains become fused groups, and neighbouring
    /// nodes that can run inside another unit's kernel (norms, matmul pairs, rope, ...) are folded into it.
    /// </summary>
    private List<LoweringUnit> FormUnits()
    {
        var consumers = ConsumersByValue();
        var units = GroupElementwiseChains();
        if (!DiagnosticSwitches.NoGroupMerge)
        {
            MergeElementwiseGroups(units);
        }

        FoldNormTails(units, consumers);
        FoldNormHeads(units, consumers);
        if (!DiagnosticSwitches.NoDualMatMul)
        {
            FoldDualMatMuls(units, consumers);
        }

        if (!DiagnosticSwitches.NoBiasFold)
        {
            FoldMatMulBiases(units, consumers);
        }

        AbsorbIntoConsumers(units, consumers);
        PlanConvQkPlanes(consumers);
        PlanConvValueBf16(consumers);
        if (!DiagnosticSwitches.NoRouterFusion)
        {
            FuseRouterTopK(units, consumers);
        }

        if (!DiagnosticSwitches.NoSoftmaxWeightedSum)
        {
            FoldSoftmaxWeightedSums(units, consumers);
        }

        if (!DiagnosticSwitches.NoMinMaxReduce)
        {
            FoldMinMaxReduces(units, consumers);
        }

        if (!DiagnosticSwitches.NoGatherFold)
        {
            FoldRowGathers(units, consumers);
        }

        if (!DiagnosticSwitches.NoExpertSum)
        {
            FoldExpertSums(units, consumers);
        }

        if (!DiagnosticSwitches.NoBiasFold && !DiagnosticSwitches.NoGatherFold)
        {
            FoldExpertBiases(units, consumers);
        }

        if (!DiagnosticSwitches.NoDualMatMul)
        {
            FindExpertHalves(units, consumers);
        }

        FoldScatterChains(units, consumers);
        if (!DiagnosticSwitches.NoConvEpilogue)
        {
            FoldConvEpilogues(units, consumers);
        }

        if (!DiagnosticSwitches.NoMatMulEpilogue)
        {
            FoldMatMulEpilogues(units, consumers);
        }

        if (!DiagnosticSwitches.NoMatMulEpilogue && DiagnosticSwitches.ResidualGemm)
        {
            FoldResidualMatMuls(units, consumers);
        }

        if (!DiagnosticSwitches.NoMatMulEpilogue && DiagnosticSwitches.NativeMmqSlicedEpilogue)
        {
            FindSlicedProductEpilogues(units, consumers);
        }

        if (!DiagnosticSwitches.NoGroupMerge)
        {
            MergeSiblingGroups(units, consumers);
        }

        FindFusedOutputs(units, consumers);
        FindAttentionCodeGroups(units, consumers);
        FindAttentionGateGroups(units, consumers);
        if (!DiagnosticSwitches.NoSlotSumFold)
        {
            FindSlotSumReaders(units, consumers);
        }

        FindMultiGemmGroups(units);
        PlanCodebookPanelSlots(units);
        IndexNormHeadUnits(units);
        if (!DiagnosticSwitches.NoMatMulEpilogue)
        {
            FindStreamMixes(units, consumers);
        }

        return units;
    }

    /// <summary>For every value, the nodes reading it (a node appears once per input slot that reads the value).</summary>
    private Dictionary<Value, List<Node>> ConsumersByValue()
    {
        var consumers = new Dictionary<Value, List<Node>>();
        foreach (var node in _seg.Nodes)
        {
            foreach (var input in node.Inputs)
            {
                if (!consumers.TryGetValue(input, out var list))
                {
                    consumers[input] = list = [];
                }

                list.Add(node);
            }
        }

        return consumers;
    }

    /// <summary>True when <paramref name="v"/> is a segment output or is read by a node outside <paramref name="group"/>.</summary>
    private bool EscapesGroup(Value v, Dictionary<Value, List<Node>> consumers, HashSet<Node> group)
        => _segmentOutputs.Contains(v) || (consumers.TryGetValue(v, out var readers) && readers.Any(c => !group.Contains(c)));

    /// <summary>One unit per view or non-fusable node; consecutive fusable elementwise nodes of one shape form a group.</summary>
    private List<LoweringUnit> GroupElementwiseChains()
    {
        var units = new List<LoweringUnit>();
        List<Node>? open = null;
        HashSet<Value>? openValues = null;

        void Close()
        {
            if (open is null)
            {
                return;
            }

            units.Add(new LoweringUnit { Fused = open });
            open = null;
            openValues = null;
        }

        foreach (var n in _seg.Nodes)
        {
            if (n.Op.Category == OpCategory.View)
            {
                // Any input: a view that also waits for another value (After) must follow the group producing it.
                if (openValues is not null && n.Inputs.Any(openValues.Contains))
                {
                    Close();
                }

                units.Add(new LoweringUnit { Node = n });
                continue;
            }

            if (IsFusable(n))
            {
                bool joins = open is not null && n.Outputs[0].Shape.Equals(open[0].Outputs[0].Shape) && n.Inputs.Any(openValues!.Contains)
                    && ExternalInputCount([.. open, n]) <= MaxFusedInputs;
                if (!joins)
                {
                    Close();
                    open = [];
                    openValues = [];
                }

                open!.Add(n);
                openValues!.Add(n.Outputs[0]);
                continue;
            }

            Close();
            units.Add(new LoweringUnit { Node = n });
        }

        Close();
        return units;
    }

    /// <summary>
    /// Most tensors a fused elementwise kernel reads: each is an 8-byte device address in the push constants, which the Vulkan spec only
    /// guarantees 128 bytes of (outputs and sizes need the rest). Longer chains (e.g. a 16-tap position-embedding resampling) split.
    /// </summary>
    private const int MaxFusedInputs = 12;

    /// <summary>Distinct values a group reads that no node of the group produces.</summary>
    private static int ExternalInputCount(IReadOnlyList<Node> group)
    {
        var produced = group.Select(n => n.Output).ToHashSet();
        return group.SelectMany(n => n.Inputs).Where(v => !produced.Contains(v)).Distinct().Count();
    }

    /// <summary>Units an elementwise group looks back for groups to merge (bounds the pass's cost on large graphs).</summary>
    private const int GroupMergeWindow = 16;

    /// <summary>
    /// Joins elementwise groups along data flow, not only graph order: a group reading an output of an earlier group of the
    /// same shape takes that group's nodes when no unit in between reads its outputs or writes anything (the earlier group
    /// then simply runs later). E.g. gpt-oss's clamped SwiGLU, whose gate and up clamps are separated by other nodes,
    /// becomes one kernel with the bias adds before it.
    /// </summary>
    private static void MergeElementwiseGroups(List<LoweringUnit> units)
    {
        for (int j = 0; j < units.Count; j++)
        {
            if (units[j].Fused is not { } later)
            {
                continue;
            }

            for (int i = j - 1; i >= Math.Max(0, j - GroupMergeWindow); i--)
            {
                if (units[i].Fused is not { } earlier || !earlier[0].Output.Shape.Equals(later[0].Output.Shape))
                {
                    continue;
                }

                var outputs = earlier.Select(n => n.Output).ToHashSet();
                if (!later.Any(n => n.Inputs.Any(outputs.Contains)) || ExternalInputCount([.. earlier, .. later]) > MaxFusedInputs)
                {
                    continue;
                }

                bool blocked = false;
                for (int u = i + 1; u < j && !blocked; u++)
                {
                    blocked = units[u].Nodes.Any(n => !n.Writes.IsEmpty || n.Inputs.Any(outputs.Contains));
                }

                if (blocked)
                {
                    continue;
                }

                units[j].Fused = [.. earlier, .. later];
                later = units[j].Fused!;
                units.RemoveAt(i);
                j--;
            }
        }
    }

    /// <summary>
    /// Pointers and sizes a sibling merge may give one fused kernel: 14 device addresses and the element count fit the 128 bytes of
    /// push constants Vulkan guarantees (see <see cref="MaxFusedInputs"/>).
    /// </summary>
    private const int MaxSiblingTensors = 14;

    /// <summary>
    /// Joins independent elementwise groups of one shape that read a common input (siblings: the two halves of a rotary embedding,
    /// x1 · cos − x2 · sin and x2 · cos + x1 · sin): the earlier group moves to the later one when no unit in between reads its
    /// outputs or writes anything, so one launch reads the shared inputs once and stores both results. Runs after the folds that
    /// attach norms, products, convolutions or expert sums to groups and only joins plain groups, so it takes nothing from them.
    /// </summary>
    private void MergeSiblingGroups(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var halves = units.Where(u => u.Halves is not null).Select(u => u.Halves!.Value.Group).ToHashSet();
        bool Plain(LoweringUnit u) => IsPlainElementwiseUnit(u) && u.Gathers is null && u.Absorbed is null && !halves.Contains(u) && u.SliceHead is null;
        HashSet<Value> External(List<Node> group)
        {
            var produced = group.Select(n => n.Output).ToHashSet();
            return [.. group.SelectMany(n => n.Inputs).Where(v => !produced.Contains(v))];
        }

        for (int j = 0; j < units.Count; j++)
        {
            if (!Plain(units[j]))
            {
                continue;
            }

            for (int i = j - 1; i >= Math.Max(0, j - GroupMergeWindow); i--)
            {
                var later = units[j].Fused!;
                if (!Plain(units[i]) || units[i].Fused is not { } earlier || !earlier[0].Output.Shape.Equals(later[0].Output.Shape))
                {
                    continue;
                }

                var outputs = earlier.Select(n => n.Output).ToHashSet();
                List<Node> merged = [.. earlier, .. later];
                var mergedSet = merged.ToHashSet();
                int tensors = ExternalInputCount(merged) + merged.Count(n => EscapesGroup(n.Output, consumers, mergedSet));
                if (!External(later).Overlaps(External(earlier)) || later.Any(n => n.Inputs.Any(outputs.Contains)) || tensors > MaxSiblingTensors)
                {
                    continue;
                }

                bool blocked = false;
                for (int u = i + 1; u < j && !blocked; u++)
                {
                    blocked = units[u].Nodes.Any(n => !n.Writes.IsEmpty || n.Inputs.Any(outputs.Contains));
                }

                if (blocked)
                {
                    continue;
                }

                units[j].Fused = merged;
                units.RemoveAt(i);
                j--;
            }
        }
    }

    /// <summary>
    /// True when LayerNorm <paramref name="norm"/> can head a fused elementwise group (<see cref="RowNormKernelSource.LayerNormMode"/>): rank-1
    /// f32 weight and bias, a fixed row length, and an input that no view unit makes (the channel-strided rows of <c>layernorm_cs</c> stay
    /// with it). <c>SHARPLIGHT_LAYERNORM_HEAD=0</c> disables it.
    /// </summary>
    private static bool LayerNormHead(Node norm, HashSet<Value> viewOutputs)
    {
        var x = norm.Inputs[0];
        return DiagnosticSwitches.LayerNormHead && HasFusableNormWeight(norm) && (norm.Inputs.Length <= 2 || (norm.Inputs[2].Type == DataType.F32 && norm.Inputs[2].Shape.Rank == 1))
               && x.Type == DataType.F32 && x.Shape.Rank >= 2 && !x.Shape[-1].IsSymbolic && !viewOutputs.Contains(x);
    }

    /// <summary>True when a row norm's optional weight is a rank-1 f32 vector (the only form the fused kernel handles).</summary>
    private static bool HasFusableNormWeight(Node norm)
        => norm.Inputs.Length <= 1 || (norm.Inputs[1].Type == DataType.F32 && norm.Inputs[1].Shape.Rank == 1);

    /// <summary>
    /// An elementwise group directly followed by a row norm of one of its outputs becomes one kernel
    /// (e.g. residual Add + RmsNorm): saves a dispatch and a barrier. Not an unweighted norm read only by a later elementwise group
    /// (<see cref="NormBelongsToNextGroup"/>): that group computes it as its head instead.
    /// </summary>
    private void FoldNormTails(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        for (int i = 0; i + 1 < units.Count; i++)
        {
            if (units[i].Fused is not { } group || units[i + 1].Node is not { } norm || norm.Op.Name is not ("RmsNorm" or "L2Norm"))
            {
                continue;
            }

            var x = norm.Inputs[0];
            if (!group.Any(f => f.Output == x) || !x.Shape.Equals(group[0].Output.Shape) || x.Shape.Rank < 1 || x.Shape[-1].IsSymbolic)
            {
                continue;
            }

            if (!HasFusableNormWeight(norm) || NormBelongsToNextGroup(units, i + 1, consumers))
            {
                continue;
            }

            units[i].NormTail = norm;
            units.RemoveAt(i + 1);
        }
    }

    /// <summary>
    /// True when the unweighted row norm of unit <paramref name="at"/> is read only by the next elementwise group of its shape (views may sit
    /// in between), which <see cref="FoldNormHeads"/> then computes it in (#2771). As the tail of the group before it, the norm's output would
    /// be stored and read back by that group, a full pass over the rows more than as the group's head: Qwen4-35B-A3B's hyper-connection
    /// streams (residual Add, then a per-stream RMS norm multiplied by an [N, H] weight) took 109 + 72 µs per mixer at 2,048 rows that way.
    /// </summary>
    private bool NormBelongsToNextGroup(List<LoweringUnit> units, int at, Dictionary<Value, List<Node>> consumers)
    {
        var norm = units[at].Node!;
        var y = norm.Output;
        if (norm.Inputs.Length > 1 || _segmentOutputs.Contains(y) || !consumers.TryGetValue(y, out var readers))
        {
            return false;
        }

        int next = at + 1;
        while (next < units.Count && units[next].IsView && !units[next].Node!.Inputs.Contains(y))
        {
            next++;
        }

        return next < units.Count && units[next].Fused is { } group && y.Shape.Equals(group[0].Output.Shape) && readers.All(group.Contains);
    }

    /// <summary>
    /// A row norm whose output is consumed only by the next elementwise group (views of other values may sit in
    /// between) is computed in that group's kernel. A LayerNorm too (#1702: the static int8 QDQ files' <c>Clip(Round(LayerNorm(x) / s))</c>
    /// activation codes), into a group without a norm after it, over its own dense rows (<see cref="LayerNormHead"/>).
    /// </summary>
    private void FoldNormHeads(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        // The outputs of the view units (the loop removes only norm units, never a view): looked up per LayerNorm instead of a scan of the
        // units each (#1952).
        var viewOutputs = units.Where(u => u.IsView).Select(u => u.Node!.Output).ToHashSet();
        for (int i = 0; i < units.Count; i++)
        {
            if (units[i].Node is not { Op.Name: "RmsNorm" or "L2Norm" or "LayerNorm" } norm)
            {
                continue;
            }

            bool layerNorm = norm.Op.Name == "LayerNorm";
            if (layerNorm && !LayerNormHead(norm, viewOutputs))
            {
                continue;
            }

            int next = i + 1;
            while (next < units.Count && units[next].IsView && !units[next].Node!.Inputs.Contains(norm.Output))
            {
                next++;
            }

            if (next >= units.Count || units[next].Fused is not { } group || (units[next].NormTail is not null && (layerNorm || !DiagnosticSwitches.NormHeadAndTail)))
            {
                continue;
            }

            var y = norm.Output;
            if (_segmentOutputs.Contains(y) || !y.Shape.Equals(group[0].Output.Shape) || y.Shape.Rank < 1 || y.Shape[-1].IsSymbolic)
            {
                continue;
            }

            if (!consumers.TryGetValue(y, out var readers) || readers.Any(c => !group.Contains(c)))
            {
                continue;
            }

            if (!HasFusableNormWeight(norm))
            {
                continue;
            }

            units[next].NormHead = norm;
            units.RemoveAt(i);
            i--;
        }
    }

    /// <summary>Gate/up style matmul pairs (sharing x) feeding one elementwise group become one dual matvec unit.</summary>
    private void FoldDualMatMuls(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var unitOf = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Node is not null)
            {
                unitOf[unit.Node] = unit;
            }
        }

        var removed = new HashSet<LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Fused is not { } group || unit.NormHead is not null || unit.NormTail is not null)
            {
                continue;
            }

            var inGroup = group.ToHashSet();
            var external = group.SelectMany(n => n.Inputs).Where(v => !inGroup.Contains(v.Producer!)).Distinct().ToList();
            var products = external.Where(v => v.Producer is { Op.Name: "MatMul" or "MatMulId" or "CodebookMatMul" }).ToList();
            if (products.Count != 2 || products[0].Producer is not { } a || products[1].Producer is not { } b || a.Op.Name != b.Op.Name)
            {
                continue;
            }

            // Expert pairs may also read per-expert rows (the experts' biases) through the same routing in their epilogue.
            var gathers = external.Except(products).Select(v => v.Producer).ToList();
            if (a.Op.Name == "CodebookMatMul" ? external.Count != 2 || !AreDualCodebookPair(a, b)
                : a.Op.Name == "MatMul" ? external.Count != 2 || !AreDualMatMulPair(a, b)
                : !AreDualExpertPair(a, b) || gathers.Any(g => g is null || !IsExpertEpilogueGather(g, a) || !unitOf.ContainsKey(g)))
            {
                continue;
            }

            if (!unitOf.TryGetValue(a, out var unitA) || !unitOf.TryGetValue(b, out var unitB))
            {
                continue;
            }

            if (external.Any(v => _segmentOutputs.Contains(v) || consumers[v].Any(c => !inGroup.Contains(c))))
            {
                continue;
            }

            var escaping = group.Select(n => n.Output).Where(v => EscapesGroup(v, consumers, inGroup)).ToList();
            if (escaping.Count != 1 || !escaping[0].Shape.Equals(a.Output.Shape) || !group[0].Output.Shape.Equals(a.Output.Shape))
            {
                continue;
            }

            unit.Dual = (a, b);
            removed.Add(unitA);
            removed.Add(unitB);
            if (a.Op.Name == "MatMulId" && gathers.Count > 0)
            {
                unit.Gathers = [.. gathers.Select(g => g!)];
                foreach (var gather in gathers)
                {
                    _foldedGathers[gather!.Output] = gather;
                    removed.Add(unitOf[gather]);
                }
            }
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>
    /// A single-node Add group that adds a constant f32 row vector (weight, [N]) to the output of a weight MatMul, the Add being
    /// that output's only reader, joins the matmul's unit (<see cref="LoweringUnit.BiasAdd"/>): e.g. the q / k / v / o biases of
    /// attention projections.
    /// </summary>
    private void FoldMatMulBiases(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var unitOf = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Node is not null)
            {
                unitOf[unit.Node] = unit;
            }
        }

        var removed = new HashSet<LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Fused is not [{ Op.Name: "Add" } add] || unit.NormHead is not null || unit.NormTail is not null || unit.Dual is not null
                || unit.Gathers is not null)
            {
                continue;
            }

            int slot = add.Inputs[0].Producer is { Op.Name: "MatMul" } ? 0 : add.Inputs[1].Producer is { Op.Name: "MatMul" } ? 1 : -1;
            if (slot < 0)
            {
                continue;
            }

            var product = add.Inputs[slot];
            var bias = add.Inputs[1 - slot];
            var matmul = product.Producer!;
            if (!unitOf.TryGetValue(matmul, out var matmulUnit) || matmulUnit.BiasAdd is not null || matmulUnit.Absorbed is not null
                || _segmentOutputs.Contains(product) || !consumers.TryGetValue(product, out var readers) || readers.Count != 1)
            {
                continue;
            }

            var w = matmul.Inputs[1];
            if (w.Kind != ValueKind.Weight || w.Shape.Rank != 2 || w.Shape[0].IsSymbolic || WeightFormat(w.Type) is null
                || bias.Kind != ValueKind.Weight || bias.Type != DataType.F32 || bias.Shape.Rank != 1 || !bias.Shape[0].Equals(w.Shape[0])
                || !add.Output.Shape.Equals(product.Shape) || add.Output.Type != DataType.F32)
            {
                continue;
            }

            matmulUnit.BiasAdd = add;
            removed.Add(unit);
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>
    /// A single-node Add group that adds the per-expert bias rows of the routed experts (a folded row gather by the same routing)
    /// to an expert product (MatMulId), the Add being the product's only reader, joins the product's unit
    /// (<see cref="LoweringUnit.BiasAdd"/> with the gather in <see cref="LoweringUnit.Gathers"/>): e.g. gpt-oss's gate / up biases.
    /// </summary>
    private void FoldExpertBiases(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var unitOf = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Node is not null)
            {
                unitOf[unit.Node] = unit;
            }
        }

        var removed = new HashSet<LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Fused is not [{ Op.Name: "Add" } add] || unit.Gathers is not [{ } gather] || unit.NormHead is not null
                || unit.NormTail is not null || unit.Dual is not null || unit.ExpertSum is not null)
            {
                continue;
            }

            int slot = add.Inputs[0].Producer is { Op.Name: "MatMulId" } && add.Inputs[1] == gather.Output ? 0
                : add.Inputs[1].Producer is { Op.Name: "MatMulId" } && add.Inputs[0] == gather.Output ? 1 : -1;
            if (slot < 0)
            {
                continue;
            }

            var product = add.Inputs[slot];
            var matmul = product.Producer!;
            if (!unitOf.TryGetValue(matmul, out var matmulUnit) || matmulUnit.BiasAdd is not null || matmulUnit.Absorbed is not null
                || _segmentOutputs.Contains(product) || !consumers.TryGetValue(product, out var readers) || readers.Count != 1
                || !IsExpertEpilogueGather(gather, matmul) || add.Output.Type != DataType.F32 || !add.Output.Shape.Equals(product.Shape))
            {
                continue;
            }

            matmulUnit.BiasAdd = add;
            matmulUnit.Gathers = [gather];
            removed.Add(unit);
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>
    /// Marks expert products whose output (after an optional folded bias Add) is only read as its two halves along the last axis
    /// by one elementwise group (<see cref="LoweringUnit.Halves"/>): gpt-oss's fused gate / up projection. The units stay in place;
    /// the product's lowering emits the dual grouped GEMM that stores the group.
    /// </summary>
    private void FindExpertHalves(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var unitOf = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Node is not null)
            {
                unitOf[unit.Node] = unit;
            }
        }

        foreach (var unit in units)
        {
            if (unit.Fused is not { } group || unit.NormHead is not null || unit.NormTail is not null || unit.Dual is not null
                || unit.ExpertSum is not null || unit.Gathers is not null || unit.ConvHead is not null || unit.MatMulHead is not null)
            {
                continue;
            }

            var inGroup = group.ToHashSet();
            var external = group.SelectMany(n => n.Inputs).Where(v => v.Producer is null || !inGroup.Contains(v.Producer)).Distinct().ToList();
            if (external.Count != 2 || external.Any(v => v.Producer is not { Op.Name: "Slice" } || _segmentOutputs.Contains(v)
                || !consumers.TryGetValue(v, out var r) || r.Any(c => !inGroup.Contains(c))))
            {
                continue;
            }

            var low = external[0].Producer!;
            var high = external[1].Producer!;
            var whole = low.Inputs[0];
            if (high.Inputs[0] != whole || whole.Shape.Rank != 3 || whole.Shape[2].IsSymbolic || whole.Type != DataType.F32)
            {
                continue;
            }

            long width = whole.Shape[2].Fixed;
            (long Axis, long Start, long Length) Of(Node s) => (NormAxis(s.Attributes.Get("axis", 0L), 3), s.Attributes.Get("start", 0L), s.Attributes.Get("length", 0L));
            var (la, ls, ll) = Of(low);
            var (ha, hs, hl) = Of(high);
            if (ls != 0)
            {
                (low, high, la, ls, ll, ha, hs, hl) = (high, low, ha, hs, hl, la, ls, ll);
            }

            if (la != 2 || ha != 2 || ls != 0 || ll != width / 2 || hs != width / 2 || hl != width / 2 || width % 32 != 0)
            {
                continue;
            }

            // The whole output: the product itself, or the output of its folded bias Add; read by the two slices only.
            if (_segmentOutputs.Contains(whole) || !consumers.TryGetValue(whole, out var readers) || readers.Count != 2
                || !readers.Contains(low) || !readers.Contains(high))
            {
                continue;
            }

            Node? product = whole.Producer switch
            {
                { Op.Name: "MatMulId" } p => p,
                { Op.Name: "Add" } add => add.Inputs.Select(v => v.Producer).FirstOrDefault(p => p is { Op.Name: "MatMulId" } m && unitOf.TryGetValue(m, out var u) && u.BiasAdd == add),
                _ => null,
            };
            if (product is null || !unitOf.TryGetValue(product, out var productUnit) || productUnit.Absorbed is not null || productUnit.Halves is not null
                || (whole.Producer != product && productUnit.BiasAdd != whole.Producer) || (whole.Producer == product && productUnit.BiasAdd is not null)
                || group.Select(n => n.Output).Count(v => EscapesGroup(v, consumers, inGroup)) != 1)
            {
                continue;
            }

            productUnit.Halves = (unit, low, high);
        }
    }

    /// <summary>
    /// A plain elementwise group whose inputs are one Conv output (read nowhere else), at most one other value of the
    /// same shape (a residual) and at most <see cref="MaxConvEpilogueArgs"/> scalars or per-channel vectors becomes the conv's store
    /// epilogue: e.g. Relu, Add(conv, shortcut) + Relu in ResNets, or Mul by a constant (RAFT's mask head).
    /// The conv then runs at the group's place, so no unit in between may write state.
    /// </summary>
    private void FoldConvEpilogues(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var position = new Dictionary<Node, int>();
        for (int i = 0; i < units.Count; i++)
        {
            if (units[i].Node is { Op.Name: "Conv" } conv)
            {
                position[conv] = i;
            }
        }

        var removed = new HashSet<LoweringUnit>();
        for (int j = 0; j < units.Count; j++)
        {
            var unit = units[j];
            if (unit.Fused is not { } group || unit.Dual is not null || unit.NormHead is not null || unit.NormTail is not null
                || unit.Gathers is not null || unit.Absorbed is not null)
            {
                continue;
            }

            var inGroup = group.ToHashSet();
            var external = group.SelectMany(n => n.Inputs).Where(v => v.Producer is null || !inGroup.Contains(v.Producer)).Distinct().ToList();
            // The first conv whose output only the group reads, not just the first conv: a residual Add of two conv outputs whose
            // shortcut conv has other readers (mobilenetv2's first residual of a stage reads the previous block's project conv first, #573).
            var candidates = external.Select(v => v.Producer).OfType<Node>()
                .Where(p => p.Op.Name == "Conv" && position.ContainsKey(p) && consumers[p.Output].All(inGroup.Contains)).ToList();
            // Int8 convolutions (#1722): the last one scheduled, so that a residual block's shortcut conv still runs beside its first conv
            // instead of waiting for the second (ResNet-18 QDQ batch 1 on an RTX 4090: 0.176 ms with the epilogue in the shortcut, 0.159 without).
            var conv = candidates.Count > 1 && candidates.All(UseConvInt8) ? candidates.MaxBy(p => position[p]) : candidates.FirstOrDefault();
            if (conv is null || _segmentOutputs.Contains(conv.Output) || conv.Output.Type != DataType.F32 || conv.Output.Shape.Rank != 4)
            {
                continue;
            }

            var shape = conv.Output.Shape;
            var kinds = external.Where(v => v != conv.Output).Select(v => ConvEpilogueArgKind(v, shape)).ToList();
            // The int8 convolution's store epilogue (CUDA #1709, Vulkan #1723) takes any number of literals, per-channel vectors and residuals.
            bool int8 = ConvInt8EpilogueFits(conv, group, external, shape);
            if (!int8 && (external.Count > MaxConvEpilogueArgs + 2 || kinds.Any(k => k < 0) || kinds.Count(k => k == 2) > 1 || kinds.Count(k => k != 2) > MaxConvEpilogueArgs)
                || group.Any(n => !n.Output.Shape.Equals(shape)))
            {
                continue;
            }

            var withConv = new HashSet<Node>(inGroup) { conv };
            var escaping = group.Select(n => n.Output).Where(v => EscapesGroup(v, consumers, withConv)).ToList();
            // An int8 convolution's store also writes the int8 channels-last form of codes that only int8 convolutions read (#1722).
            var codes = int8 && escaping.Count == 2 ? escaping.FirstOrDefault(v => IsConvInt8StoredCodes(conv, v, inGroup, consumers)) : null;
            if (codes is not null)
            {
                escaping.Remove(codes);
            }

            int at = position[conv];
            if (escaping.Count != 1 || at > j || removed.Contains(units[at])
                || units.Skip(at + 1).Take(j - at - 1).Any(u => u.Nodes.Any(n => !n.Writes.IsEmpty)))
            {
                continue;
            }

            unit.ConvHead = conv;
            unit.ConvCodes = codes;
            removed.Add(units[at]);
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>Most extra operands (scalars, per-channel vectors; besides the conv value and a residual) a conv store epilogue reads.</summary>
    private const int MaxConvEpilogueArgs = 2;

    /// <summary>
    /// How a conv epilogue reads <paramref name="v"/> for conv output shape <paramref name="shape"/> [N, O, HO, WO]: 0 one scalar,
    /// 1 one value per output channel ([O, 1, 1] or [1, O, 1, 1]), 2 a residual of the output's shape indexed like the output; -1 when
    /// it fits none of these or is not f32.
    /// </summary>
    private static int ConvEpilogueArgKind(Value v, Shape shape)
    {
        if (v.Type != DataType.F32)
        {
            return -1;
        }

        if (v.Shape.Equals(shape))
        {
            return 2;
        }

        int rank = v.Shape.Rank;
        bool OneAt(int i) => !v.Shape[i].IsSymbolic && v.Shape[i].Fixed == 1;
        if (rank <= 4 && Enumerable.Range(0, rank).All(OneAt))
        {
            return 0;
        }

        return rank is 3 or 4 && v.Shape[rank - 3] is { IsSymbolic: false } c && shape[1] is { IsSymbolic: false } o && c.Fixed == o.Fixed
               && OneAt(rank - 2) && OneAt(rank - 1) && (rank == 3 || OneAt(0)) ? 1 : -1;
    }

    /// <summary>
    /// A plain elementwise group whose inputs are one weight MatMul's output (read nowhere else) and at most
    /// <see cref="MaxMatMulEpilogueArgs"/> other f32 values, each a scalar, a row vector over the matmul's output columns (a bias,
    /// a per-channel scale) or a tensor of the output's shape (a residual), becomes the matmul's store epilogue
    /// (<see cref="LoweringUnit.MatMulHead"/>): f32 weights in the split-f16 GEMM, f16 / bf16 weights in the split-K reduction or the
    /// hand-written f16 GEMM's store (#1691), weights of the int-dot matvec in its decode store
    /// (e.g. the sigmoid of a linear-attention beta projection). The matmul then runs at the group's place, so no unit in between may write state.
    /// </summary>
    private void FoldMatMulEpilogues(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var position = new Dictionary<Node, int>();
        for (int i = 0; i < units.Count; i++)
        {
            if (units[i].Node is { Op.Name: "MatMul" } matmul && units[i].BiasAdd is null && units[i].Absorbed is null)
            {
                position[matmul] = i;
            }
        }

        var removed = new HashSet<LoweringUnit>();
        for (int j = 0; j < units.Count; j++)
        {
            var unit = units[j];
            if (unit.Fused is not { } group || unit.Dual is not null || unit.NormHead is not null || unit.NormTail is not null
                || unit.Gathers is not null || unit.Absorbed is not null || unit.ConvHead is not null || unit.ExpertSum is not null)
            {
                continue;
            }

            var inGroup = group.ToHashSet();
            var external = group.SelectMany(n => n.Inputs).Where(v => v.Producer is null || !inGroup.Contains(v.Producer)).Distinct().ToList();
            var matmul = external.Select(v => v.Producer).OfType<Node>().FirstOrDefault(p => p.Op.Name == "MatMul" && position.ContainsKey(p));
            if (matmul is null || external.Count(v => EpilogueLiteral(v) is null) > (NativeMmqEpilogueWeights(matmul) || MmqEpilogueWeights(matmul) ? MaxNativeMmqEpilogueArgs : MaxMatMulEpilogueArgs) + 1
                || _segmentOutputs.Contains(matmul.Output)
                || matmul.Output.Type != DataType.F32 || consumers[matmul.Output].Any(c => !inGroup.Contains(c)))
            {
                continue;
            }

            var w = matmul.Inputs[1];
            var shape = matmul.Output.Shape;
            bool intDotWeights = w.Type != DataType.F32 && w.Shape.Rank == 2 && w.Shape[1] is { IsSymbolic: false } k && !DiagnosticSwitches.NoIntDotEpilogue
                                 && UseIntDotMatvec(matmul, w.Type, k.Fixed);
            // #1691: f16 / bf16 weights too (an f16 ONNX encoder's bias + GELU / bias + residual): the split-K reduction or the hand-written
            // f16 GEMM's store applies the group, the group's own launch the other row counts (LowerMatMul).
            // #1757: not where the product runs on gemm_sg without its store epilogue (Apple GPUs without tensor operations): there the
            // folded group's own launch writes f32 rows and no f16 copy for the next GEMM, slower than the unfolded group.
            bool halfWeights = (w.Type == DataType.F16 || w.Type == DataType.BF16) && DiagnosticSwitches.HalfWeightEpilogues
                               && !SmallMatrixWithoutEpilogue(matmul);
            if (w.Kind is not (ValueKind.Weight or ValueKind.Constant) || (w.Type != DataType.F32 && !intDotWeights && !halfWeights && !NativeMmqEpilogueWeights(matmul) && !MmqEpilogueWeights(matmul))
                || w.Shape.Rank != 2 || w.Shape[0].IsSymbolic
                || group.Any(n => !n.Output.Shape.Equals(shape) || n.Output.Type != DataType.F32 || n.Inputs.Any(i => i.Type != DataType.F32))
                || external.Any(v => v != matmul.Output && MatMulEpilogueArgKind(v, shape, w.Shape[0]) < 0))
            {
                continue;
            }

            var withMatMul = new HashSet<Node>(inGroup) { matmul };
            var escaping = group.Select(n => n.Output).Where(v => EscapesGroup(v, consumers, withMatMul)).ToList();
            int at = position[matmul];
            if (escaping.Count != 1 || at > j || removed.Contains(units[at])
                || units.Skip(at + 1).Take(j - at - 1).Any(u => u.Nodes.Any(n => !n.Writes.IsEmpty)))
            {
                continue;
            }

            unit.MatMulHead = matmul;
            removed.Add(units[at]);
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>
    /// True when weight matmul <paramref name="matmul"/> runs on <c>gemm_sg</c> (Apple GPUs) in a form whose store applies no epilogue: the
    /// simdgroup-matrix form (M1-M4, or <c>SHARPLIGHT_GEMM_TM=0</c>), the tensor-operation form 1, or <c>SHARPLIGHT_SG_EPILOGUE=0</c> (#1757).
    /// </summary>
    private bool SmallMatrixWithoutEpilogue(Node matmul)
    {
        var w = matmul.Inputs[1];
        if (w.Shape.Rank != 2 || w.Shape[1].IsSymbolic)
        {
            return false;
        }

        long k = w.Shape[1].Fixed;
        return !CoopUsable(matmul, w.Type, k) && SmallMatrixGemmUsable(matmul, w.Type, k)
               && !(DiagnosticSwitches.SmallMatrixEpilogue && TensorOpsGemm && DiagnosticSwitches.TensorOpsGemmForm == 2);
    }

    /// <summary>
    /// True when the prompt-sized batches of <paramref name="matmul"/> run on the hand-written int8 MMA GEMM, whose store applies an epilogue
    /// (<see cref="NativeMmqEpilogueSource"/>, #1692): Q8_0 weights where the int8 GEMMs serve them on CUDA C++ compiles. The other launches
    /// of such a matmul leave the group to its own launch.
    /// </summary>
    private bool NativeMmqEpilogueWeights(Node matmul)
    {
        var w = matmul.Inputs[1];
        if (!DiagnosticSwitches.NativeMmqEpilogue || w.Type != DataType.Q8_0 || w.Shape.Rank != 2 || w.Shape[0].IsSymbolic || w.Shape[1].IsSymbolic)
        {
            return false;
        }

        long n = w.Shape[0].Fixed;
        long k = w.Shape[1].Fixed;
        return QuantizedActivationsAllowed(matmul) && UseNativeMmq(ShaderTypes.Q8_0R, k) && UseMmq(ShaderTypes.Q8_0R, n, k);
    }

    /// <summary>
    /// True when the prompt-sized batches of <paramref name="matmul"/> run on the Slang int8 GEMM in its integer form, whose store applies an
    /// epilogue (<see cref="MmqEpilogueSource"/>, #1704): Q8_0 weights with unit block scales times integer codes on SPIR-V compiles. The other
    /// launches of such a matmul leave the group to its own launch.
    /// </summary>
    private bool MmqEpilogueWeights(Node matmul)
    {
        var w = matmul.Inputs[1];
        if (!DiagnosticSwitches.MmqEpilogue || !DiagnosticSwitches.MmqInteger || _compiler.CompilesCuda(_opt.Target) || w.Type != DataType.Q8_0
            || w.Weight is not { UnitBlockScales: true } || w.Shape.Rank != 2 || w.Shape[0].IsSymbolic || w.Shape[1].IsSymbolic)
        {
            return false;
        }

        long k = w.Shape[1].Fixed;
        return k < (1L << 17) && QuantizedActivationsAllowed(matmul) && IntegerProductMmq(matmul, ShaderTypes.Q8_0R, k);
    }

    /// <summary>Most extra tensors (besides the product) a matmul store epilogue reads (one-element constants are literals).</summary>
    private const int MaxMatMulEpilogueArgs = 3;

    /// <summary>
    /// Most extra tensors the int8 MMA GEMM's store epilogue reads (<see cref="NativeMmqEpilogueSource"/>, #1710; the Slang int8 GEMM's
    /// <see cref="MmqEpilogueSource"/> and its split-K reduction since #1746, Params e0 .. e5): a group with more than
    /// <see cref="MaxMatMulEpilogueArgs"/> (DINOv2's o / down projection: scales, bias, layer-scale gamma, residual) folds only for
    /// the matmuls it serves, and only that GEMM applies it (the other launches run the group on its own).
    /// </summary>
    private const int MaxNativeMmqEpilogueArgs = 6;

    /// <summary>The tensors (not one-element constants) <paramref name="epilogue"/> reads besides <paramref name="matmul"/>'s product.</summary>
    private static int MatMulEpilogueTensorCount(Node matmul, MatMulEpilogue epilogue)
    {
        var produced = epilogue.Group.Select(n => n.Output).ToHashSet();
        return epilogue.Group.SelectMany(n => n.Inputs).Where(v => v != matmul.Output && !produced.Contains(v) && EpilogueLiteral(v) is null).Distinct().Count();
    }

    /// <summary>
    /// How a matmul epilogue reads <paramref name="v"/>: 0 one scalar, 1 a row vector indexed by the output column (its last
    /// dimension is the matmul's <paramref name="columns"/>, every other dimension 1), 2 a tensor of the output's shape
    /// <paramref name="shape"/> indexed like the output; -1 when it fits none of these or is not f32.
    /// </summary>
    private static int MatMulEpilogueArgKind(Value v, Shape shape, Dim columns)
    {
        if (v.Type != DataType.F32)
        {
            return -1;
        }

        if (v.Shape.Equals(shape))
        {
            return 2;
        }

        if (v.Shape.Rank == 0 || v.Shape.Dims.All(d => !d.IsSymbolic && d.Fixed == 1))
        {
            return 0;
        }

        return v.Shape[v.Shape.Rank - 1].Equals(columns) && v.Shape.Dims.Take(v.Shape.Rank - 1).All(d => !d.IsSymbolic && d.Fixed == 1) ? 1 : -1;
    }

    /// <summary>Two expert products (MatMulId) of the same x and routing over expert weights of one type and shape.</summary>
    private static bool AreDualExpertPair(Node a, Node b)
    {
        var w = a.Inputs[1];
        return a.Inputs[0] == b.Inputs[0] && a.Inputs[2] == b.Inputs[2] && w.Type == b.Inputs[1].Type && w.Shape.Equals(b.Inputs[1].Shape)
               && w.Kind == ValueKind.Weight && b.Inputs[1].Kind == ValueKind.Weight && w.Shape.Rank == 3 && w.Shape.Dims.All(d => !d.IsSymbolic)
               && WeightFormat(w.Type) is not null && SupportsMoe(a).IsSupported;
    }

    /// <summary>A row gather of an f32 [E, N] table by the routing of expert product <paramref name="product"/>, N its output width.</summary>
    private bool IsExpertEpilogueGather(Node gather, Node product)
        => gather.Op.Name == "GatherAxis" && IsFoldableRowGather(gather) && gather.Inputs[1] == product.Inputs[2] && gather.Inputs[0].Type == DataType.F32
           && gather.Inputs[0].Kind == ValueKind.Weight && gather.Inputs[0].Shape[1].Fixed == product.Inputs[1].Shape[1].Fixed
           && gather.Output.Shape.Equals(product.Output.Shape) && !_segmentOutputs.Contains(gather.Output);

    /// <summary>Two weight matmuls of the same x, weight type and shape that one dual kernel can compute.</summary>
    private static bool AreDualMatMulPair(Node a, Node b)
    {
        if (a.Inputs[0] != b.Inputs[0] || a.Inputs[1].Type != b.Inputs[1].Type || !a.Inputs[1].Shape.Equals(b.Inputs[1].Shape))
        {
            return false;
        }

        if (a.Inputs[1].Kind != ValueKind.Weight || b.Inputs[1].Kind != ValueKind.Weight || a.Inputs[1].Shape.Rank != 2)
        {
            return false;
        }

        return a.Inputs[1].Shape[1] is { IsSymbolic: false } k && k.Fixed % 8 == 0 && WeightFormat(a.Inputs[1].Type) is not null;
    }

    /// <summary>
    /// Lets a consumer compute the single-use producer in its own kernel: L2-normalized q/k inside a delta rule, an
    /// RmsNorm inside the rope of its row, and a rope inside the cache write that stores it.
    /// </summary>
    private void AbsorbIntoConsumers(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        bool SingleUse(Value v) => consumers.TryGetValue(v, out var readers) && readers.Count == 1 && !_segmentOutputs.Contains(v);

        var absorbed = new HashSet<Node>();
        foreach (var unit in units)
        {
            if (unit.Node is not { Op.Name: "GatedDeltaRule" } deltaRule)
            {
                continue;
            }

            // q and k heads repeated in place for grouped value heads: the kernel reads key head h / repeats instead.
            var repeatedQ = RepeatedHeads(deltaRule.Inputs[0], SingleUse);
            var repeatedK = RepeatedHeads(deltaRule.Inputs[1], SingleUse);
            bool grouped = !DiagnosticSwitches.NoGroupedKeyHeads && repeatedQ is { } rq && repeatedK is { } rk && rq.Repeats == rk.Repeats;
            for (int slot = 0; slot < 2; slot++)
            {
                var input = deltaRule.Inputs[slot];
                var v = input;
                if (grouped && (slot == 0 ? repeatedQ : repeatedK) is { } repeated)
                {
                    (unit.Absorbed ??= []).AddRange(repeated.Nodes);
                    absorbed.UnionWith(repeated.Nodes);
                    _groupedKeyHeads[input] = (repeated.Source, repeated.Repeats);
                    v = repeated.Source;
                }

                if (v.Producer is not { Op.Name: "L2Norm" } l2 || !SingleUse(v) || l2.Inputs.Length != 1)
                {
                    continue;
                }

                (unit.Absorbed ??= []).Add(l2);
                absorbed.Add(l2);
                _absorbedNorms[input] = l2;
            }
        }

        // Rope of an RmsNorm-ed row computes the norm itself; a rope whose only consumer is a cache write stores into the cache
        // (f16 / f32 caches; f8e4m3_b32 caches where rope_qkv's warp form can merge the layer, see RopeWritesCache; other quantized caches
        // are written by the quantizing cache_write_q).
        var unitOfNode = units.Where(u => u.Node is not null).ToDictionary(u => u.Node!);
        foreach (var unit in units)
        {
            if (unit.Node is { Op.Name: "Rope" } rope && rope.Inputs[0] is var rv && rv.Producer is { Op.Name: "RmsNorm" } rmsNorm
                && SingleUse(rv) && rmsNorm.Inputs.Length == 2
                && rmsNorm.Inputs[1].Type == DataType.F32 && rmsNorm.Inputs[1].Shape.Rank == 1 && rv.Shape.Rank == 3 && unitOfNode.ContainsKey(rmsNorm))
            {
                (unit.Absorbed ??= []).Add(rmsNorm);
                absorbed.Add(rmsNorm);
                _absorbedNorms[rv] = rmsNorm;
            }
        }

        foreach (var unit in units)
        {
            if (unit.Node is { Op.Name: "CacheWrite" } cacheWrite && cacheWrite.Inputs[1] is var cv && cv.Producer is { Op.Name: "Rope" } rope
                && SingleUse(cv) && unitOfNode.TryGetValue(rope, out var ropeUnit) && RopeWritesCache(cacheWrite.Inputs[0].Type)
                && cacheWrite.Attributes.Get("compression", 1L) == 1
                && cacheWrite.Inputs[0].Shape.Rank == 3 && cv.Shape.Rank == 3
                && cacheWrite.Inputs[0].Shape[1].Equals(cv.Shape[1]) && cacheWrite.Inputs[0].Shape[2].Equals(cv.Shape[2]))
            {
                unit.Absorbed = [.. ropeUnit.Absorbed ?? [], rope, .. unit.Absorbed ?? []];
                absorbed.Add(rope);
                _absorbedRope[cv] = rope;
            }
        }

        GroupLayerRopes(units, absorbed, SingleUse);
        units.RemoveAll(u => u.Node is not null && absorbed.Contains(u.Node));
    }

    /// <summary>
    /// True when a rope absorbed into a cache write of type <paramref name="cache"/> can store into it: f16 / f32 caches (rope_row's
    /// CACHE_OUT, rope_qkv), and f8e4m3_b32 caches where rope_qkv's warp form quantizes them (#1076, CUDA; when the layer does not merge,
    /// <see cref="LowerCacheWrite"/> runs the rope and cache_write_q as before).
    /// </summary>
    private bool RopeWritesCache(DataType cache)
        => !IsQuantizedKv(cache) || ((cache == DataType.F8E4M3_B32 || cache == DataType.F8E4M3) && !DiagnosticSwitches.NoRopeQkv && _compiler.CompilesCuda(_opt.Target) && RopeQkvWarp);

    /// <summary>
    /// The query rope, the key cache write (with its rope) and the value cache write of each cached attention: one unit of the key
    /// cache write, which lowers all three as one launch where their shapes allow (<see cref="LowerRopeQkv"/>). The three only read the
    /// q / k / v projections and write disjoint outputs, so the merged unit runs where the last of them would.
    /// </summary>
    private void GroupLayerRopes(List<LoweringUnit> units, HashSet<Node> absorbed, Func<Value, bool> singleUse)
    {
        // Targets that compile CUDA C++ only: on the SPIR-V target the fused kernel gave wrong rows past the first for heads of 64 or fewer
        // values (FusionTests.NormRopeIntoCache, benchmarks.md section 78.3; cause not found), so Vulkan keeps the separate launches.
        if (DiagnosticSwitches.NoRopeQkv || !_compiler.CompilesCuda(_opt.Target))
        {
            return;
        }

        var unitOf = units.Where(u => u.Node is not null && u.Fused is null && !absorbed.Contains(u.Node)).ToDictionary(u => u.Node!);
        var writesOf = units.Where(u => u.Node is { Op.Name: "CacheWrite" } && !absorbed.Contains(u.Node!) && u.Node!.Inputs[0].State is not null)
            .GroupBy(u => u.Node!.Inputs[0].State!).Where(g => g.Count() == 1).ToDictionary(g => g.Key, g => g.Single());
        // A cache that several attentions read (shared / cross-layer KV, e.g. Gemma 3n / 4's later layers reading an earlier layer's
        // cache) is written in its own layer: merging its writes with a reader's query rope from a later layer would delay the writes
        // past that layer's own attention (they would then follow the later query projection), so only caches with one reader fuse.
        var readers = units.Where(u => u.Node is { Op.Name: "CachedAttention" }).SelectMany(u => u.Node!.Inputs.Skip(1).Take(2))
            .Where(v => v.State is not null).GroupBy(v => v.State!).ToDictionary(g => g.Key, g => g.Count());
        // The merged key-write unit to move behind the unit (absorbed, removed later) that stood last of its three.
        var moves = new Dictionary<LoweringUnit, LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Node is not { Op.Name: "CachedAttention" } attention || attention.Inputs.Length < 3)
            {
                continue;
            }

            if (attention.Inputs[1].State is { } sharedKey && attention.Inputs[2].State is { } sharedValue
                && (readers.GetValueOrDefault(sharedKey) != 1 || readers.GetValueOrDefault(sharedValue) != 1))
            {
                if (DiagnosticSwitches.RopeQkvDebug)
                {
                    Console.Error.WriteLine($"rope q+k+v of {attention.Output.Name}: its caches have other readers");
                }

                continue;
            }

            if (attention.Inputs[0].Producer is not { Op.Name: "Rope" } queryRope || !unitOf.TryGetValue(queryRope, out var queryUnit)
                || attention.Inputs[1].State is not { } keyState || attention.Inputs[2].State is not { } valueState
                || !writesOf.TryGetValue(keyState, out var keyUnit) || !writesOf.TryGetValue(valueState, out var valueUnit) || keyUnit == valueUnit)
            {
                if (DiagnosticSwitches.RopeQkvDebug)
                {
                    Console.Error.WriteLine($"rope q+k+v of {attention.Output.Name}: no query rope unit ({attention.Inputs[0].Producer?.Op.Name}) or cache writes");
                }

                continue;
            }

            var keyWrite = keyUnit.Node!;
            var valueWrite = valueUnit.Node!;
            if (!_absorbedRope.TryGetValue(keyWrite.Inputs[1], out var keyRope) || _absorbedRope.ContainsKey(valueWrite.Inputs[1])
                || !RopeWritesCache(valueWrite.Inputs[0].Type) || valueWrite.Inputs[0].Type != keyWrite.Inputs[0].Type
                || valueWrite.Attributes.Get("compression", 1L) != 1
                || keyRope.Inputs.Length != queryRope.Inputs.Length || !keyRope.Inputs.Skip(1).SequenceEqual(queryRope.Inputs.Skip(1))
                || keyWrite.Inputs.Length != valueWrite.Inputs.Length || !keyWrite.Inputs.Skip(2).SequenceEqual(valueWrite.Inputs.Skip(2)))
            {
                if (DiagnosticSwitches.RopeQkvDebug)
                {
                    Console.Error.WriteLine($"rope q+k+v of {attention.Output.Name}: the ropes or the cache writes differ");
                }

                continue;
            }

            keyUnit.Absorbed = [.. keyUnit.Absorbed ?? [], .. queryUnit.Absorbed ?? [], queryRope, valueWrite];
            absorbed.Add(queryRope);
            absorbed.Add(valueWrite);
            if (ValueNormOf(valueWrite, singleUse) is { } valueNorm && unitOf.ContainsKey(valueNorm))
            {
                // #2349: the value rows' weight-less RmsNorm (Gemma 4's v_norm) in the merged launch (NORM_V) instead of a launch of its own.
                keyUnit.Absorbed = [.. keyUnit.Absorbed, valueNorm];
                absorbed.Add(valueNorm);
                _absorbedNorms[valueWrite.Inputs[1]] = valueNorm;
            }

            _ropeQkv[keyWrite] = (queryRope, valueWrite);
            // The merged launch reads the q / k / v projections, so it must run where the last of its three units stood: Schedule only
            // orders a unit after producers listed before it, and a layer may project its keys before its values and queries (Moonshine's
            // decoder writes the key cache first; #981: CUDA read the q / v rows before they were computed).
            var last = new[] { queryUnit, valueUnit }.MaxBy(units.IndexOf)!;
            if (units.IndexOf(last) > units.IndexOf(keyUnit))
            {
                moves[last] = keyUnit;
            }
        }

        if (moves.Count == 0)
        {
            return;
        }

        var moved = moves.Values.ToHashSet();
        var ordered = new List<LoweringUnit>(units.Count);
        foreach (var unit in units)
        {
            if (moved.Contains(unit))
            {
                continue;
            }

            ordered.Add(unit);
            if (moves.TryGetValue(unit, out var merged))
            {
                ordered.Add(merged);
            }
        }

        units.Clear();
        units.AddRange(ordered);
    }

    /// <summary>
    /// The weight-less RmsNorm producing value cache write <paramref name="valueWrite"/>'s [T, heads, D] f32 rows (read only there), which a
    /// merged <c>rope_qkv</c> launch computes itself (<c>NORM_V</c>, #2349); null when there is none or <c>SHARPLIGHT_ROPE_QKV_VNORM=0</c>.
    /// </summary>
    private static Node? ValueNormOf(Node valueWrite, Func<Value, bool> singleUse)
        => DiagnosticSwitches.RopeQkvValueNorm && valueWrite.Inputs[1] is { Producer: { Op.Name: "RmsNorm", Inputs.Length: 1 } norm } v && singleUse(v)
           && v.Type == DataType.F32 && v.Shape.Rank == 3 && norm.Inputs[0].Type == DataType.F32
               ? norm
               : null;

    /// <summary>
    /// The heads of <paramref name="v"/> [T, H * R, D] when it repeats each head of a [T, H, D] source R times in place
    /// (Reshape to [T, H, 1, D], Tile by [1, 1, R, 1], Reshape back: head h reads source head h / R), every step read only by the
    /// next: the source, R and the three nodes; else null.
    /// </summary>
    private static (Value Source, long Repeats, Node[] Nodes)? RepeatedHeads(Value v, Func<Value, bool> singleUse)
    {
        if (v.Producer is not { Op.Name: "Reshape" } outer || !singleUse(v) || v.Shape.Rank != 3
            || outer.Inputs[0] is not { Producer: { Op.Name: "Tile" } tile } tiled || !singleUse(tiled)
            || tile.Attributes.Get<long[]>("repeats") is not [1, 1, var repeats, 1] || repeats < 2
            || tile.Inputs[0] is not { Producer: { Op.Name: "Reshape" } inner } split || !singleUse(split) || split.Shape.Rank != 4
            || split.Shape[2] is not { IsSymbolic: false, Fixed: 1 }
            || inner.Inputs[0] is not { Shape.Rank: 3 } source
            || source.Shape[1].IsSymbolic || source.Shape[2].IsSymbolic || v.Shape[1].IsSymbolic || v.Shape[2].IsSymbolic
            || v.Shape[1].Fixed != source.Shape[1].Fixed * repeats || v.Shape[2].Fixed != source.Shape[2].Fixed)
        {
            return null;
        }

        return (source, repeats, [inner, tile, outer]);
    }

    /// <summary>
    /// Moves row gathers (GatherAxis on axis 0 of a [rows, N] table, output [indices..., N]) into the one plain fused group that
    /// reads them with the gather's own shape: the group loads table[index] in place, which saves the gather launch and its
    /// output (e.g. the per-expert biases added to MatMulId projections).
    /// </summary>
    private void FoldRowGathers(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var unitOfNode = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units.Where(u => u.Fused is not null))
        {
            foreach (var node in unit.Fused!)
            {
                unitOfNode[node] = unit;
            }
        }

        var folded = new HashSet<Node>();
        foreach (var unit in units)
        {
            if (unit.Node is not { Op.Name: "GatherAxis" } gather || !IsFoldableRowGather(gather) || _segmentOutputs.Contains(gather.Output)
                || !consumers.TryGetValue(gather.Output, out var readers) || readers.Count == 0
                || !unitOfNode.TryGetValue(readers[0], out var group) || readers.Any(r => !unitOfNode.TryGetValue(r, out var g) || g != group)
                || group.Dual is not null || group.NormHead is not null || group.NormTail is not null
                || !group.Fused![0].Output.Shape.Equals(gather.Output.Shape))
            {
                continue;
            }

            (group.Gathers ??= []).Add(gather);
            _foldedGathers[gather.Output] = gather;
            folded.Add(gather);
        }

        units.RemoveAll(u => u.Node is not null && folded.Contains(u.Node));
    }

    /// <summary>
    /// The routed-expert output of a MoE block: ReduceSum(Permute(group(MatMulId(x, W, ids), ...), 0, 2, 1)), the group an
    /// elementwise chain over the [T, S, N] expert outputs that may also read per-expert rows by the same ids (folded gathers) and
    /// per-slot scalars [T, S, 1] (the router weights). The group's unit takes the product, the permute and the sum
    /// (<see cref="LoweringUnit.ExpertSum"/>).
    /// </summary>
    private void FoldExpertSums(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var unitOf = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units)
        {
            foreach (var node in unit.Fused ?? (unit.Node is null ? [] : [unit.Node]))
            {
                unitOf[node] = unit;
            }
        }

        bool OnlyReader(Value v, Node reader) => !_segmentOutputs.Contains(v) && consumers.TryGetValue(v, out var r) && r.All(c => c == reader);

        var removed = new HashSet<LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Node is not { Op.Name: "ReduceSum" } reduce || reduce.Inputs[0].Producer is not { Op.Name: "Permute" } permute
                || permute.Attributes.Get<int[]>("perm") is not [0, 2, 1] || !OnlyReader(reduce.Inputs[0], reduce))
            {
                continue;
            }

            var summed = permute.Inputs[0];
            if (summed.Producer is not { } last || !unitOf.TryGetValue(last, out var group) || group.Fused is not { } fused || group.Dual is not null
                || group.NormHead is not null || group.NormTail is not null || group.ExpertSum is not null || group.ConvHead is not null
                || !OnlyReader(summed, permute)
                || !unitOf.TryGetValue(permute, out var permuteUnit))
            {
                continue;
            }

            var inGroup = fused.ToHashSet();
            if (fused.Any(n => n.Output != summed && EscapesGroup(n.Output, consumers, inGroup)))
            {
                continue;
            }

            var gathered = (group.Gathers ?? []).Select(g => g.Output).ToHashSet();
            var external = fused.SelectMany(n => n.Inputs).Where(v => !inGroup.Contains(v.Producer!) && !gathered.Contains(v)).Distinct().ToList();
            var products = external.Where(v => v.Producer is { Op.Name: "MatMulId" }).ToList();
            if (products is not [var product] || product.Producer is not { } matmul || !unitOf.TryGetValue(matmul, out var matmulUnit)
                || matmulUnit.Node != matmul || matmulUnit.Absorbed is not null || _segmentOutputs.Contains(product)
                || consumers[product].Any(c => !inGroup.Contains(c)) || product.Shape.Rank != 3 || !summed.Shape.Equals(product.Shape)
                || !fused[0].Output.Shape.Equals(product.Shape) || SupportsMoe(matmul) is not { IsSupported: true })
            {
                continue;
            }

            // Other inputs: per-slot f32 scalars [T, S, 1].
            bool PerSlotScalar(Value v) => v.Type == DataType.F32 && v.Shape.Rank == 3 && v.Shape[0].Equals(product.Shape[0])
                                           && v.Shape[1].Equals(product.Shape[1]) && v.Shape[2] is { IsSymbolic: false, Fixed: 1 };
            if (external.Any(v => v != product && !PerSlotScalar(v))
                || (group.Gathers ?? []).Any(g => g.Inputs[1] != matmul.Inputs[2] || g.Inputs[0].Type != DataType.F32))
            {
                continue;
            }

            group.ExpertSum = (matmul, permute, reduce);
            removed.Add(matmulUnit);
            removed.Add(permuteUnit);
            removed.Add(unit);
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>Most expert slots a fused group sums in place (<see cref="FindSlotSumReaders"/>): each is an input of its kernel.</summary>
    private const long SlotSumFoldMaxSlots = 8;

    /// <summary>
    /// Finds the routed expert sums (<see cref="LoweringUnit.ExpertSum"/>) read only, through one reshape to [T, N], by one fused group
    /// with a row norm after it (the residual Add + RmsNorm of the next layer's input): that group sums the slots in place where the sum
    /// would run as its own launch, in the launch's order, so the result is the same and the launch, its write and its barrier are saved.
    /// </summary>
    private void FindSlotSumReaders(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var claimed = new HashSet<LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.ExpertSum is not { } sum || _segmentOutputs.Contains(sum.Reduce.Output) || sum.Permute.Inputs[0] is not { Type.IsQuantized: false } slots
                || slots.Type != DataType.F32 || slots.Shape.Rank != 3 || slots.Shape[1].IsSymbolic || slots.Shape[1].Fixed > SlotSumFoldMaxSlots
                || slots.Shape[2].IsSymbolic || _segmentOutputs.Contains(slots)
                || !consumers.TryGetValue(sum.Reduce.Output, out var views) || views is not [{ Op.Name: "Reshape" } view]
                || _segmentOutputs.Contains(view.Output) || view.Output.Shape.Rank != 2 || !view.Output.Shape[0].Equals(slots.Shape[0])
                || !view.Output.Shape[1].Equals(slots.Shape[2]) || !consumers.TryGetValue(view.Output, out var readers) || readers.Count == 0)
            {
                continue;
            }

            var group = units.FirstOrDefault(u => u.Fused is { } fused && fused.Contains(readers[0]));
            if (group is not { NormTail: not null, NormHead: null, Dual: null, ConvHead: null, MatMulHead: null, ExpertSum: null }
                || readers.Any(r => !group.Fused!.Contains(r)) || !group.Fused![0].Output.Shape.Equals(view.Output.Shape)
                || !claimed.Add(group))   // one sum per group; a second one keeps its launch
            {
                continue;
            }

            _slotSums[view.Output] = null;
        }
    }

    /// <summary>True for a GatherAxis on axis 0 of a static [rows, N] float table with integer indices.</summary>
    private static bool IsFoldableRowGather(Node gather)
    {
        var table = gather.Inputs[0];
        var indices = gather.Inputs[1];
        return table.Shape.Rank == 2 && table.Shape.Dims.All(d => !d.IsSymbolic) && NormAxis(gather.Attributes.Get("axis", 0L), 2) == 0
               && (table.Type == DataType.F32 || table.Type == DataType.F16 || table.Type == DataType.BF16)
               && (indices.Type == DataType.I32 || indices.Type == DataType.I64) && indices.Shape.Rank >= 1;
    }

    /// <summary>
    /// Determines the materialized outputs of each fused group. Views were emitted as separate units in between; a
    /// fused group is emitted before any later unit consumes its outputs, which holds because units keep graph order.
    /// </summary>
    private void FindFusedOutputs(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        foreach (var unit in units.Where(u => u.Fused is not null))
        {
            var inGroup = unit.Nodes.ToHashSet();
            unit.FusedOutputs = [.. unit.Fused!.Select(n => n.Outputs[0]).Where(v => EscapesGroup(v, consumers, inGroup))];
        }
    }

    /// <summary>
    /// Orders units by dependency level (stable within a level) so independent launches are recorded next to
    /// each other and share barriers. Units touching the same state keep their relative order.
    /// </summary>
    private static List<LoweringUnit> Schedule(List<LoweringUnit> units) => Schedule(units, null);

    /// <summary>
    /// <see cref="Schedule(List{LoweringUnit})"/>, where a concatenation input in <paramref name="inPlace"/> (computed in its slice through
    /// a view, <see cref="_permutedSliceInputs"/>; the concatenation's launch does not read it) puts the concatenation at the level of
    /// the units that write the slice instead of after them, so its copies of the other inputs run next to those kernels.
    /// With <paramref name="byLevel"/> false the levels are set but the order is kept (<see cref="PrefersGraphOrder"/>).
    /// </summary>
    private static List<LoweringUnit> Schedule(List<LoweringUnit> units, Dictionary<Value, Value[]>? inPlace, bool byLevel = true)
    {
        var producer = new Dictionary<Value, int>();
        for (int i = 0; i < units.Count; i++)
        {
            foreach (var n in units[i].Nodes)
            {
                foreach (var o in n.Outputs)
                {
                    producer[o] = i;
                }
            }
        }

        var lastState = new Dictionary<object, int>();
        var finish = new int[units.Count];
        for (int i = 0; i < units.Count; i++)
        {
            int lv = 0;
            var states = new List<object>();
            foreach (var n in units[i].Nodes)
            {
                foreach (var v in n.Inputs.Concat(n.Writes))
                {
                    if (n.Op.Name == "Concat" && inPlace is not null && inPlace.TryGetValue(v, out var writers))
                    {
                        foreach (var written in writers)
                        {
                            if (producer.TryGetValue(written, out int w) && w != i)
                            {
                                lv = Math.Max(lv, units[w].Level);
                            }
                        }

                        continue;
                    }

                    if (producer.TryGetValue(v, out int p) && p != i)
                    {
                        lv = Math.Max(lv, finish[p]);
                    }

                    if (v.Kind == ValueKind.State)
                    {
                        if (lastState.TryGetValue(v.State!, out int q) && q != i)
                        {
                            lv = Math.Max(lv, finish[q]);
                        }

                        states.Add(v.State!);
                    }
                }
            }

            foreach (var st in states)
            {
                lastState[st] = i;
            }

            units[i].Level = lv;
            finish[i] = lv + (units[i].IsView ? 0 : 1);
        }
        if (DiagnosticSwitches.NoSchedule || !byLevel)
        {
            return units;
        }

        return [.. units.Select((u, i) => (u, i)).OrderBy(x => x.u.Level).ThenBy(x => x.i).Select(x => x.u)];
    }

    /// <summary>Adds unit <paramref name="u"/> to <paramref name="root"/>'s accessors (<see cref="_accessors"/>).</summary>
    private void NoteAccess(Value root, int u)
    {
        if (!_accessors.TryGetValue(root, out var list))
        {
            _accessors[root] = list = [];
        }

        if (list.Count == 0 || list[^1] != u)
        {
            list.Add(u);
        }
    }

    private void ComputeLiveness(List<LoweringUnit> units)
    {
        // Root of each value: views map to the root of their input; everything else is its own root.
        _rootVersion++;
        foreach (var u in units)
        {
            foreach (var n in u.Nodes)
            {
                foreach (var o in n.Outputs)
                {
                    _root[o] = _concatSlices.TryGetValue(o, out var slice) ? slice.Concat
                        : _channelsLastParts.TryGetValue(o, out var part) ? part.Concat
                        : n.Op.Category == OpCategory.View ? RootOf(n.Inputs[0]) : o;
                }
            }
        }

        for (int u = 0; u < units.Count; u++)
        {
            foreach (var n in units[u].Nodes)
            {
                foreach (var o in n.Outputs)
                {
                    _lastUse.TryAdd(RootOf(o), u);
                    NoteAccess(RootOf(o), u);
                }

                foreach (var i in n.Inputs)
                {
                    _lastUse[RootOf(i)] = u;
                    NoteAccess(RootOf(i), u);
                }
            }
        }

        foreach (var o in _seg.Outputs)
        {
            _lastUse[RootOf(o)] = int.MaxValue;
        }
    }
}
