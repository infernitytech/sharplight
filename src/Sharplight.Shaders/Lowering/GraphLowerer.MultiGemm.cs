using System.Globalization;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Largest batch the multi-output GEMM serves (<c>SHARPLIGHT_MULTI_GEMM_MAX_ROWS</c>; it bounds its split-K scratch). It serves only
    /// the batches whose members all run their own split-K launches, so above 256 rows only projections that stay on gemm_cm2 there take
    /// it: f16 projections with a bias row below <see cref="NativeBiasGemmMinRows"/>, at the row counts that still split K (mixed decode +
    /// prompt steps of 257 to ~512 rows). RTX PRO 4500, 16 decode rows + one or two prompts of 250-500 rows, GPU ms against 256: Qwen2.5-1.5B
    /// -0.5 to -1.6 %, gpt-oss-20b -0.5 % at 266 rows (benchmarks.md section 100.2).
    /// </summary>
    private static long MultiGemmMaxRows => DiagnosticSwitches.MultiGemmMaxRows ?? 1024;

    /// <summary>
    /// Largest row-invariant bucket the multi-output matvec serves (<c>SHARPLIGHT_MULTI_MATVEC_MAX_ROWS</c>). On Vulkan the merged launch is
    /// shorter in a profile but not in the step from 3 rows on, probably because the members' own launches overlap (no barrier between
    /// them; timestamps prevent that). 27B FP8 / Q8_0 f32 on an RTX PRO 6000, unprofiled steps against separate launches: 2 rows -0.3 / -0.4 %,
    /// 3 rows +0.7 / +0.8 %, 4 rows +0.7 / +0.5 %, 8 rows +0.7 / +0.3 %; CUDA FP8 -1 to +1 %, Q8_0 within noise (benchmarks.md section 216).
    /// </summary>
    private static long MultiMatvecMaxRows => DiagnosticSwitches.MultiMatvecMaxRows ?? 2;

    /// <summary>Most weight matrices one multi-output GEMM concatenates (splitk.slang MULTI).</summary>
    private const int MultiGemmMaxMembers = 3;

    /// <summary>The multi-output group of each member matmul (see <see cref="FindMultiGemmGroups"/>).</summary>
    private readonly Dictionary<Node, MultiGemmGroup> _multiGemmOf = [];

    /// <summary>
    /// Groups single-matmul units that read the same activations with weights of one format and K, all with a bias row or none
    /// (<see cref="LoweringUnit.BiasAdd"/>): the q / k / v projections. At most one member's width is not a multiple of 128 (the
    /// column tile of the multi-output GEMM); it goes last. Each member is still lowered on its own; see <see cref="EmitMultiGemm(MultiGemmGroup)"/>.
    /// </summary>
    private void FindMultiGemmGroups(List<LoweringUnit> units)
    {
        // The products of a split weight store into their columns of the concatenation joining them instead (#759), grouped for the
        // multi-output matvec only (#1885).
        var strided = StridedSplitProducts(units);
        FindSplitProductMatvecGroups(units, strided);
        if (!DiagnosticSwitches.MultiGemm)
        {
            return;
        }

        var byInput = new Dictionary<Value, List<(Node MatMul, bool Bias)>>();
        var splitProducts = strided.SelectMany(pieces => pieces).ToHashSet();
        foreach (var unit in units)
        {
            if (unit.Node is not { Op.Name: "MatMul" } matmul || unit.Fused is not null || unit.Absorbed is not null || unit.Halves is not null
                || unit.Gathers is not null || splitProducts.Contains(matmul) || BatchInvariantMatMul(matmul))
            {
                continue;
            }

            var w = matmul.Inputs[1];
            if (w.Kind != ValueKind.Weight || w.Shape.Rank != 2 || w.Shape[0].IsSymbolic || w.Shape[1].IsSymbolic || WeightFormat(w.Type) is null)
            {
                continue;
            }

            if (!byInput.TryGetValue(matmul.Inputs[0], out var list))
            {
                byInput[matmul.Inputs[0]] = list = [];
            }

            list.Add((matmul, unit.BiasAdd is not null));
        }

        FindCodebookMultiGemmGroups(units);
        foreach (var candidates in byInput.Values)
        {
            foreach (var kind in candidates.GroupBy(c => (c.MatMul.Inputs[1].Type, c.MatMul.Inputs[1].Shape[1].Fixed, c.Bias)))
            {
                var aligned = kind.Select(c => c.MatMul).Where(m => m.Inputs[1].Shape[0].Fixed % 128 == 0).ToList();
                var unaligned = kind.Select(c => c.MatMul).Where(m => m.Inputs[1].Shape[0].Fixed % 128 != 0).Take(1);
                var members = aligned.Take(MultiGemmMaxMembers - (unaligned.Any() && aligned.Count >= MultiGemmMaxMembers ? 1 : 0))
                    .Concat(unaligned).Take(MultiGemmMaxMembers).ToList();
                if (members.Count < 2)
                {
                    continue;
                }

                var group = new MultiGemmGroup { Members = members };
                foreach (var member in members)
                {
                    _multiGemmOf[member] = group;
                }
            }
        }
    }

    /// <summary>
    /// Moves the later members of every multi-output group (<see cref="_multiGemmOf"/>, <see cref="_multiMatvecOf"/>) right behind the group's
    /// first member in the final unit order. A group's launches are emitted after its last member, and each member's own launches skip the
    /// steps they serve, so no reader of a member's product may come before the last member. Sorting by level keeps the members together
    /// (one input, one level), graph order does not (#1935: <see cref="PrefersGraphOrder"/> kept graph order for MusicGen stereo-medium's
    /// conditioned decoder step, and the first group of the cross-attention keys and values over the conditioning rows was layer 0's k / v
    /// and layer 1's k; layer 0's attention read k / v before the group's launch had written them, every step from the first). The members
    /// read the same activations, so moving them up is legal unless a unit in between produces or writes something else they read; such
    /// a group is dissolved instead (its members are lowered on their own).
    /// </summary>
    private List<LoweringUnit> GatherMultiGemmMembers(List<LoweringUnit> units)
    {
        var groups = _multiGemmOf.Values.Concat(_multiMatvecOf.Values).Distinct().ToList();
        if (groups.Count == 0)
        {
            return units;
        }

        var unitOf = new Dictionary<Node, int>();
        for (int i = 0; i < units.Count; i++)
        {
            if (units[i].Node is { } node)
            {
                unitOf[node] = i;
            }
        }

        // Units moved behind unit i (by index), in their order.
        var behind = new Dictionary<int, List<int>>();
        var moved = new HashSet<int>();
        foreach (var group in groups)
        {
            var indices = group.Members.Select(m => unitOf.TryGetValue(m, out int i) ? i : -1).Order().ToList();
            if (indices[0] < 0 || indices.Distinct().Count() != indices.Count || indices.Any(moved.Contains) || indices.Any(behind.ContainsKey))
            {
                Dissolve(group);
                continue;
            }

            int first = indices[0];
            bool contiguous = indices.Select((u, j) => u == first + j).All(x => x);
            if (contiguous)
            {
                continue;
            }

            if (!indices.Skip(1).All(u => CanMoveUp(units, u, first)))
            {
                Dissolve(group);
                continue;
            }

            behind[first] = [.. indices.Skip(1)];
            moved.UnionWith(indices.Skip(1));
        }

        if (moved.Count == 0)
        {
            return units;
        }

        var order = new List<LoweringUnit>(units.Count);
        for (int i = 0; i < units.Count; i++)
        {
            if (moved.Contains(i))
            {
                continue;
            }

            order.Add(units[i]);
            if (behind.TryGetValue(i, out var later))
            {
                order.AddRange(later.Select(u => units[u]));
            }
        }

        return order;

        void Dissolve(MultiGemmGroup group)
        {
            foreach (var member in group.Members)
            {
                if (_multiGemmOf.TryGetValue(member, out var g) && g == group)
                {
                    _multiGemmOf.Remove(member);
                }

                if (_multiMatvecOf.TryGetValue(member, out g) && g == group)
                {
                    _multiMatvecOf.Remove(member);
                }
            }
        }
    }

    /// <summary>
    /// True when unit <paramref name="index"/> (a group member: a matmul whose product only later units read) may run right after unit
    /// <paramref name="after"/>: no unit between them produces or writes a value it reads or writes.
    /// </summary>
    private static bool CanMoveUp(List<LoweringUnit> units, int index, int after)
    {
        var touched = new HashSet<Value>();
        foreach (var n in units[index].Nodes)
        {
            touched.UnionWith(n.Inputs);
            touched.UnionWith(n.Writes);
        }

        for (int i = after + 1; i < index; i++)
        {
            foreach (var n in units[i].Nodes)
            {
                if (n.Outputs.Any(touched.Contains) || n.Writes.Any(touched.Contains))
                {
                    return false;
                }
            }
        }

        return true;
    }

    /// <summary>
    /// Records a member's fused split-K launch for its multi-output group (none: no group) and returns the condition its own
    /// launch adds: the bindings the multi-output GEMM does not serve.
    /// </summary>
    private Func<Bindings, bool> NoteMultiGemmPart(Node matmul, MultiGemmPart part)
    {
        if (!_multiGemmOf.TryGetValue(matmul, out var group))
        {
            return _ => true;
        }

        if (!group.Parts.TryAdd((matmul, part.Fp8), part))
        {
            group.Usable = false;
        }

        return b => !(group.Serves.TryGetValue(part.Fp8, out var serves) && serves(b));
    }

    /// <summary>
    /// Records a member's single-row matvec launch (<see cref="MatvecVariants"/> with <paramref name="macros"/>) for the multi-output
    /// matvec of its group (none: no group) and returns the variants of the member's launch, each also skipping the bindings that
    /// matvec serves.
    /// </summary>
    private KernelVariant[] MemberMatvecVariants(MatMulPlan p, Dictionary<string, string> macros, IEnumerable<KernelVariant> variants)
    {
        if (!DiagnosticSwitches.MultiMatvec || p.RowsPerLead != 1 || p.K < 1024 || p.K % 8 != 0 || !TryGetMatvecGroup(p.Node, out var group))
        {
            return [.. variants];
        }

        if (!group.MatvecParts.TryAdd(p.Node, new MultiMatvecPart(p.X, p.W, p.Y, macros, _launchCondition, p.RowCount, TokenArg(p.X, 1))))
        {
            group.MatvecUsable = false;
            return [.. variants];
        }

        return Unless([.. variants], b => !(group.MatvecServes?.Invoke(b) ?? false));
    }

    /// <summary>
    /// The multi-output matvec of a group (matmul.slang <c>matvec_sk_multi</c>) for the decode steps of one row and the row-invariant
    /// buckets (<see cref="InvariantBucket"/>: verification rows, up to <see cref="MultiMatvecMaxRows"/>; #156): one launch
    /// over the members' weights instead of one per member (Qwen3-8B-FP8 on an RTX PRO 6000: k and v alone at 6.9 µs each, ~0.6 TB/s).
    /// Each member keeps its own K split, rows per workgroup and fma chain, so every output equals its own launch's (and the batched
    /// rows of <see cref="InvariantRows"/> stay identical to single ones). Emitted when every member records a matvec of one format,
    /// K and activation tensor (<see cref="MemberMatvecVariants"/>); <c>SHARPLIGHT_MULTI_MATVEC=0</c> keeps the members' launches.
    /// </summary>
    private void EmitMultiMatvec(MultiGemmGroup group)
    {
        EmitBiasMultiMatvec(group);
        if (!group.MatvecUsable || MultiMatvecShared(group, group.MatvecParts) is not var (parts, shared))
        {
            return;
        }

        var first = parts[0];
        long k = first.Weight.Shape[1];
        long[] widths = [.. parts.Select(pt => pt.Weight.Shape[0])];
        var variants = new List<KernelVariant>();
        long previous = 0;
        for (long columns = 1; columns <= Math.Min(MatvecMaxRows, MultiMatvecMaxRows); columns *= 2)
        {
            long upTo = columns > 1 ? MatvecBucketRows(columns, first.Weight.Type, k, dual: false) : 1;
            if (upTo == 0)
            {
                continue;
            }

            // Single rows and row-invariant buckets on the rows-per-subgroup matvec (#1051, #1104) stay in the members' own launches.
            if (RowsPerSubgroupBucket(first.Weight.Type, k, columns))
            {
                previous = columns;
                continue;
            }

            // Biased members' single rows run the fused-bias launch (EmitBiasMultiMatvec); their matmul launch never sees one row.
            if (columns > 1 || group.BiasMatvecServes is null)
            {
                variants.Add(MultiMatvecVariant(parts, shared, k, widths, columns, previous, bias: false, upTo));
            }

            previous = columns;
        }

        if (variants.Count == 0)
        {
            return;
        }

        Func<Bindings, bool> serves = b => variants.Any(v => v.When(b));
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        var outer = _launchCondition;
        _launchCondition = null;
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} matvec_sk", group.Members, [.. variants],
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), Pointer(first.Output), .. weights, .. outputs, first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight)], [.. parts.Select(pt => pt.Output)]);
        _launchCondition = outer;
        group.MatvecServes = serves;
    }

    /// <summary>
    /// The MULTI_BIAS form of the multi-output matvec for q / k / v with a bias row (Qwen2.5, gpt-oss-20b): their single rows run the
    /// fused-bias split-K matvec of <see cref="LowerMatMulBias"/>, recorded in <see cref="MultiGemmGroup.BiasMatvecParts"/>; one launch
    /// computes all three with each member's split and fma chain and adds each member's bias after its partial sums, as its own launch
    /// does, so every output equals that launch's.
    /// </summary>
    private void EmitBiasMultiMatvec(MultiGemmGroup group)
    {
        if (!group.BiasMatvecUsable || MultiMatvecShared(group, group.BiasMatvecParts) is not var (parts, shared))
        {
            return;
        }

        var first = parts[0];
        long k = first.Weight.Shape[1];
        long[] widths = [.. parts.Select(pt => pt.Weight.Shape[0])];
        var variant = MultiMatvecVariant(parts, shared, k, widths, columns: 1, previous: 0, bias: true);
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        KernelArg[] biases = [.. parts.Select(pt => Pointer(pt.Bias!))];
        var outer = _launchCondition;
        _launchCondition = null;
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} +bias matvec_sk", [.. group.Members, .. parts.Select(pt => pt.Add!)],
            [variant],
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), Pointer(first.Output), .. weights, .. outputs, .. biases, first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight), .. parts.Select(pt => pt.Bias!)], [.. parts.Select(pt => pt.Output)]);
        _launchCondition = outer;
        group.BiasMatvecServes = variant.When;
    }

    /// <summary>
    /// The members' recorded matvec launches in member order and the macros they share (all but N and Y_STRIDE), or null when a member
    /// recorded none or they do not fit one multi-output launch (other activations, format or K, the dual form, other macros).
    /// </summary>
    private static (List<MultiMatvecPart> Parts, Dictionary<string, string> Shared)? MultiMatvecShared(MultiGemmGroup group,
        Dictionary<Node, MultiMatvecPart> recorded)
    {
        if (group.Members.Count > 3 || !group.Members.All(recorded.ContainsKey))
        {
            return null;
        }

        var parts = group.Members.Select(m => recorded[m]).ToList();
        var first = parts[0];
        static Dictionary<string, string> Shared(Dictionary<string, string> m)
            => m.Where(kv => kv.Key is not ("N" or "Y_STRIDE")).ToDictionary(kv => kv.Key, kv => kv.Value, StringComparer.Ordinal);
        var shared = Shared(first.Macros);
        if (parts.Any(pt => pt.Activations.Buffer != first.Activations.Buffer || pt.Activations.ByteOffset != first.Activations.ByteOffset
                            || pt.Weight.Type != first.Weight.Type || pt.Weight.Shape[1] != first.Weight.Shape[1] || shared.ContainsKey("DUAL")
                            || !Shared(pt.Macros).OrderBy(kv => kv.Key, StringComparer.Ordinal).SequenceEqual(shared.OrderBy(kv => kv.Key, StringComparer.Ordinal))))
        {
            return null;
        }

        return (parts, shared);
    }

    /// <summary>
    /// The variant of <c>matvec_sk_multi</c> for <paramref name="columns"/> rows of x (1, or a row-invariant bucket serving rows
    /// above <paramref name="previous"/>): each member keeps the K split and rows per workgroup of its own
    /// <see cref="MatvecVariants"/> launch (and sums by the same fma chain) at that column count (<see cref="InvariantSplitKMatvecRows"/> in the buckets), so every
    /// member's rows are bit-identical to its own launch and so to single-row steps. With <paramref name="bias"/>, the MULTI_BIAS form for
    /// the members' fused-bias single-row launches (<see cref="LowerMatMulBias"/>). <paramref name="upTo"/>: most rows served when the bucket
    /// stops below <paramref name="columns"/> (<see cref="MatvecBucketRows"/>; 0: <paramref name="columns"/>).
    /// </summary>
    private KernelVariant MultiMatvecVariant(List<MultiMatvecPart> parts, Dictionary<string, string> shared, long k, long[] widths, long columns,
        long previous, bool bias, long upTo = 0)
    {
        var macros = new Dictionary<string, string>(shared, StringComparer.Ordinal)
        {
            ["N"] = widths.Sum().ToString(CultureInfo.InvariantCulture),
            ["Y_STRIDE"] = widths.Sum().ToString(CultureInfo.InvariantCulture),
            ["MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture),
            ["MULTI_O1"] = widths[0].ToString(CultureInfo.InvariantCulture),
            ["MULTI_O2"] = (parts.Count > 2 ? widths[0] + widths[1] : widths.Sum()).ToString(CultureInfo.InvariantCulture),
            ["MV_COLS"] = columns.ToString(CultureInfo.InvariantCulture),
        };
        long workgroups = 0;
        long maxRows = 1;
        for (int i = 0; i < parts.Count; i++)
        {
            int sg = SplitKMatvecSubgroups(widths[i], k);
            long rows = SplitKMatvecRows(widths[i], dual: false);
            if (columns > 1)
            {
                rows = InvariantSplitKMatvecRows(widths[i], dual: false, rows);
            }

            maxRows = Math.Max(maxRows, rows);
            macros[$"MVM_SG{i}"] = sg.ToString(CultureInfo.InvariantCulture);
            macros[$"MVM_R{i}"] = rows.ToString(CultureInfo.InvariantCulture);
            macros[$"MVM_N{i}"] = widths[i].ToString(CultureInfo.InvariantCulture);
            macros[$"MVM_YS{i}"] = parts[i].Macros.TryGetValue("Y_STRIDE", out var ys) ? ys : widths[i].ToString(CultureInfo.InvariantCulture);
            if (i > 0)
            {
                macros[$"MVM_WG{i}"] = workgroups.ToString(CultureInfo.InvariantCulture);
            }

            workgroups += Grid.Div(widths[i], 8 / sg * rows);
        }

        if (parts.Count == 2)
        {
            macros["MVM_WG2"] = workgroups.ToString(CultureInfo.InvariantCulture);
        }

        if (bias)
        {
            macros["MULTI_BIAS"] = "1";
        }

        AddTransposedSums(macros);
        AddMatvecTuningMacros(macros);

        macros["MVM_PART"] = Math.Max(16, 8 * maxRows * columns).ToString(CultureInfo.InvariantCulture);
        Func<Bindings, bool> serves = b => parts.All(pt => (pt.Condition?.Invoke(b) ?? true) && pt.RowCount(b) is var r && r > previous && r <= (upTo > 0 ? upTo : columns));
        uint grid = (uint)workgroups;
        return new KernelVariant(serves, Lib("matmul.slang", "matvec_sk_multi", macros), _ => new Grid(grid));
    }

    /// <summary>
    /// Records a member's int-dot matvec launch for the multi-output int-dot matvec of its group (<see cref="EmitIntDotMultiMatvec"/>):
    /// only compiles of formats whose single rows take that matvec, and of those SPIR-V compiles where every variant sums by the explicit
    /// chunk chain (<c>MQ_FMA_CHAIN</c>), so the merged launch reproduces each member's own launch bit for bit, and WGSL compiles without
    /// row-invariant rows or batch invariance (#2481), where nothing needs the single-row launch to round as the members' own launches
    /// of more rows do (naga keeps no <c>precise</c>): their q / k / v projections are one launch instead of three, two barrier-separated
    /// dispatches less per layer on WebGPU. Returns whether it was recorded.
    /// </summary>
    private bool NoteIntDotMultiPart(MultiGemmGroup group, Node member, TensorRef quantized, TensorRef w, TensorRef y, long yStride,
        Dictionary<int, (Dictionary<string, string> Macros, int Subgroups, Func<Bindings, bool> Selects)> buckets, KernelArg tokens)
    {
        bool exact = _opt.Target == ShaderTarget.SpirV && buckets.Values.All(bk => bk.Macros.ContainsKey("MQ_FMA_CHAIN"))
                     || _opt.Target == ShaderTarget.Wgsl && (DiagnosticSwitches.RowInvariantRows ?? _opt.Compile.RowInvariantRows) <= 0
                        && !_opt.Compile.BatchInvariant;
        if (!DiagnosticSwitches.MultiMatvec || !DiagnosticSwitches.IntDotMultiMatvec || IntDotMinRows(w.Type) != 1 || buckets.Count == 0 || !exact)
        {
            return false;
        }

        if (!group.IntDotParts.TryAdd(member, new IntDotMultiPart(quantized, w, y, yStride, _launchCondition, tokens, buckets)))
        {
            group.IntDotUsable = false;
            return false;
        }

        return true;
    }

    /// <summary>
    /// The multi-output int-dot matvec of a group (mmvq.slang <c>mmvq_multi</c>, #470) for the single-row steps and the row-invariant
    /// buckets in the single-row layout (up to <see cref="MultiMatvecMaxRows"/> rows): one launch over the members' weights instead of
    /// one per member, as <see cref="EmitMultiMatvec"/> for the f32 matvec. Each member keeps its own K split (subgroups per row) and
    /// chunk sum, so every output equals its own launch's. Emitted when every member recorded a launch over the same q8_1 rows, format
    /// and K (<see cref="NoteIntDotMultiPart"/>); <c>SHARPLIGHT_INTDOT_MULTI_MATVEC=0</c> keeps the members' launches.
    /// </summary>
    private void EmitIntDotMultiMatvec(MultiGemmGroup group)
    {
        if (!group.IntDotUsable || group.Members.Count > 3 || !group.Members.All(group.IntDotParts.ContainsKey))
        {
            return;
        }

        var parts = group.Members.Select(m => group.IntDotParts[m]).ToList();
        var first = parts[0];
        if (parts.Any(pt => pt.Quantized.Buffer != first.Quantized.Buffer || pt.Quantized.ByteOffset != first.Quantized.ByteOffset
                            || pt.Weight.Type != first.Weight.Type || pt.Weight.Shape[1] != first.Weight.Shape[1]))
        {
            return;
        }

        static IEnumerable<KeyValuePair<string, string>> Shared(Dictionary<string, string> m)
            => m.Where(kv => kv.Key is not ("N" or "Y_STRIDE" or "MQ_SG")).OrderBy(kv => kv.Key, StringComparer.Ordinal);
        var variants = new List<KernelVariant>();
        foreach (int columns in first.Buckets.Keys.Order())
        {
            if (!parts.All(pt => pt.Buckets.TryGetValue(columns, out var bk) && Shared(bk.Macros).SequenceEqual(Shared(first.Buckets[columns].Macros))))
            {
                continue;
            }

            var members = parts.Select(pt => pt.Buckets[columns]).ToList();
            int subgroups = members.Max(bk => bk.Subgroups);
            var macros = new Dictionary<string, string>(Shared(first.Buckets[columns].Macros).ToDictionary(kv => kv.Key, kv => kv.Value), StringComparer.Ordinal)
            {
                ["MQ_SG"] = subgroups.ToString(CultureInfo.InvariantCulture),
                ["MQ_MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture),
                ["N"] = parts.Sum(pt => pt.Weight.Shape[0]).ToString(CultureInfo.InvariantCulture),
                ["Y_STRIDE"] = "1",
            };
            long workgroups = 0;
            for (int i = 0; i < parts.Count; i++)
            {
                macros[$"MQM_SG{i}"] = members[i].Subgroups.ToString(CultureInfo.InvariantCulture);
                macros[$"MQM_N{i}"] = parts[i].Weight.Shape[0].ToString(CultureInfo.InvariantCulture);
                macros[$"MQM_YS{i}"] = parts[i].YStride.ToString(CultureInfo.InvariantCulture);
                if (i > 0)
                {
                    macros[$"MQM_WG{i}"] = workgroups.ToString(CultureInfo.InvariantCulture);
                }

                workgroups += Grid.Div(parts[i].Weight.Shape[0], subgroups / members[i].Subgroups);
            }

            uint grid = (uint)workgroups;
            var selects = parts.Select(pt => (pt.Condition, pt.Buckets[columns].Selects)).ToList();
            variants.Add(new KernelVariant(b => selects.All(s => (s.Condition?.Invoke(b) ?? true) && s.Selects(b)),
                Lib("mmvq.slang", "mmvq_multi", macros), _ => new Grid(grid)));
        }

        if (variants.Count == 0)
        {
            return;
        }

        Func<Bindings, bool> serves = b => variants.Any(v => v.When(b));
        var outer = _launchCondition;
        _launchCondition = null;
        long k = first.Weight.Shape[1];
        Emit($"matmul multi [{k}→{string.Join("+", parts.Select(pt => pt.Weight.Shape[0]))}] {first.Weight.Type} int-dot", group.Members, [.. variants],
            [Pointer(first.Quantized), .. parts.Select(pt => Pointer(pt.Weight)), .. parts.Select(pt => Pointer(pt.Output)), first.Tokens],
            [first.Quantized, .. parts.Select(pt => pt.Weight)], [.. parts.Select(pt => pt.Output)]);
        _launchCondition = outer;
        group.IntDotServes = serves;
    }

    /// <summary>The bias row of a split-K reduction epilogue that is a lone Add of a row vector, else null.</summary>
    private static TensorRef? EpilogueBias(MatMulEpilogueCode? epilogue)
        => epilogue is { Group: [{ Op.Name: "Add" }], Args: [var bias], Kinds: [1] } ? bias : null;

    /// <summary>Marks matmul <paramref name="matmul"/> as lowered; after a group's last member, emits its multi-output GEMM.</summary>
    private void NoteMatMulLowered(Node matmul)
    {
        if (_multiMatvecOf.TryGetValue(matmul, out var matvecGroup) && ++matvecGroup.Lowered == matvecGroup.Members.Count)
        {
            // A split weight's strided products (#1885): only the matvec forms, which store each member with its own row stride.
            EmitMultiMatvec(matvecGroup);
            EmitIntDotMultiMatvec(matvecGroup);
            return;
        }

        if (_multiGemmOf.TryGetValue(matmul, out var group) && ++group.Lowered == group.Members.Count)
        {
            EmitMultiMatvec(group);
            EmitIntDotMultiMatvec(group);
            EmitNativeF16TallMultiGemm(group);
            EmitNativeFp8TallMultiGemm(group);
            EmitNativeFp4MultiGemm(group);
            EmitNativeMmqMultiGemm(group);
            EmitMultiGemmDense(group);
            EmitMultiGemm(group);
            foreach (var emit in group.AfterEmit)
            {
                emit();
            }

            group.AfterEmit.Clear();
            foreach (var panel in group.Panels)
            {
                _alloc.Free(panel, _unitIndex >= 0 ? _unitIndex : null);
            }

            group.Panels.Clear();
        }
    }

    /// <summary>
    /// Lowers the elementwise group <paramref name="epilogue"/> that reads matmul <paramref name="matmul"/>'s product as its own launch
    /// under <paramref name="condition"/>. For a member of a multi-output group, the bindings the group's GEMM serves are lowered
    /// after that GEMM (<see cref="MultiGemmGroup.AfterEmit"/>): it is emitted after the group's last member, so a launch emitted
    /// with this member would read the product before it is written (gpt-oss-20b's q / k / v biases on CUDA when the split-K
    /// reduction did not add them, 572eeb80; the biases of FP8 and int-dot projections). The other bindings keep their launch in place.
    /// </summary>
    private void LowerSeparateEpilogue(Node matmul, MatMulEpilogue epilogue, Func<Bindings, bool>? condition)
    {
        var outer = _launchCondition;
        if (!_multiGemmOf.TryGetValue(matmul, out var group) || group.Lowered >= group.Members.Count)
        {
            _launchCondition = condition;
            LowerElementwise(epilogue.Group, [epilogue.Output]);
            _launchCondition = outer;
            return;
        }

        // The multi-output matvec and the int8 MMA GEMM's multi-output form store no bias.
        Func<Bindings, bool> matvec = b => (group.MatvecServes?.Invoke(b) ?? false) || (group.MmqServes?.Invoke(b) ?? false);
        Func<Bindings, bool> dense = b => group.DenseServes?.Invoke(b) ?? false;
        Func<Bindings, bool> served = b => group.Serves.Values.Any(serves => serves(b)) || matvec(b) || dense(b);
        // Batches whose multi-output GEMM stored the bias (int-dot weights' q / k / v biases) need no launch after it; the multi-output
        // matvec stores none.
        Func<Bindings, bool> servedWithoutBias = b => group.Serves.Any(kv => !group.StoresBias.Contains(kv.Key) && kv.Value(b)) || matvec(b);
        _launchCondition = b => (condition?.Invoke(b) ?? true) && !served(b);
        LowerElementwise(epilogue.Group, [epilogue.Output]);
        _launchCondition = outer;
        group.AfterEmit.Add(() =>
        {
            if (group.Serves.Count == 0 && group.MatvecServes is null && group.MmqServes is null)
            {
                return;
            }

            var before = _launchCondition;
            _launchCondition = b => (condition?.Invoke(b) ?? true) && servedWithoutBias(b);
            LowerElementwise(epilogue.Group, [epilogue.Output]);
            _launchCondition = before;
        });
    }

    /// <summary>
    /// The multi-output GEMM of a group (splitk.slang MULTI): one gemm_cm2 or fp8 GEMM over the concatenated weight rows (each
    /// matrix its own buffer), K split, reduced in the last workgroup of each tile into every member's own output (with its
    /// bias). It serves the batches where every member runs its fused split-K launch and the concatenation splits K too, up to
    /// <see cref="MultiGemmMaxRows"/> rows; the members' split launches skip those (<see cref="MultiGemmGroup.Serves"/>). One
    /// launch instead of three, and the short k / v matrices share the grid of q (each split launch of a 512-row matrix runs a
    /// few column tiles). Each output element sums its K slices in the same order as its member's launch would if their splits
    /// agree; where the splits differ, its partial sums round differently (as between any two split counts).
    /// </summary>
    private void EmitMultiGemm(MultiGemmGroup group)
    {
        foreach (bool family in new[] { false, true })
        {
            // gemm_cm2's multi-output form only where the target compiles CUDA C++: on the NVIDIA Vulkan driver gpt-oss-20b's
            // 64-sequence decode step lost 2.5 % with it (16.85 → 17.28 ms; benchmarks.md section 61), the fp8 form gained 1 %.
            // SHARPLIGHT_MULTI_GEMM_VK_MIN_ROWS enables it there from a batch size on (#160, benchmarks.md section 139).
            long minRows = MatvecMaxRows + 1;
            if (!family && !_compiler.CompilesCuda(_opt.Target))
            {
                if (DiagnosticSwitches.MultiGemmVulkanMinRows is not { } vulkanMinRows)
                {
                    continue;
                }

                minRows = Math.Max(minRows, vulkanMinRows);
            }

            if (group.Members.All(m => group.Parts.ContainsKey((m, family))))
            {
                EmitMultiGemm(group, family, minRows);
            }
        }
    }

    /// <summary>The bindings the unsplit multi-output GEMM of <paramref name="matmul"/>'s group leaves to the member's own launches.</summary>
    private Func<Bindings, bool> OutsideMultiGemmDense(Node matmul)
        => _multiGemmOf.TryGetValue(matmul, out var group) ? b => !(group.DenseServes?.Invoke(b) ?? false) : _ => true;

    /// <summary>
    /// Records a member's gemm_cm2 launches for the unsplit multi-output GEMM of its group (<see cref="EmitMultiGemmDense"/>): bf16 / f16 weights, f16
    /// activations of which no row is scaled (row-ranged copies keep the members' launches and their range launch), an epilogue that
    /// is a lone bias row.
    /// </summary>
    private void NoteMultiGemmDensePart(MatMulPlan p, TensorRef activations, Dictionary<string, string> macros, MatMulEpilogueCode? epilogue,
        MatMulEpilogueCode? multiBias)
    {
        var stored = epilogue ?? multiBias;
        if (DiagnosticSwitches.MultiGemmDenseMinRows <= 0 || !_multiGemmOf.TryGetValue(p.Node, out var group) || _compiler.CompilesCuda(_opt.Target)
            || !MultiGemmCandidate(p) || p.RowsPerLead != 1 || p.WeightParts is not null || macros.ContainsKey("X_RS")
            || (p.W.Type != DataType.BF16 && p.W.Type != DataType.F16)
            || (stored is not null && EpilogueBias(stored) is null) || !DenseRowsOf(stored?.Output ?? p.Y, p.N))
        {
            return;
        }

        var condition = _launchCondition;
        if (!group.DenseParts.TryAdd(p.Node, new MultiGemmPart(false, activations, p.W, stored?.Output ?? p.Y, EpilogueBias(stored), macros,
                b => condition?.Invoke(b) ?? true, p.RowCount, p.X.Shape[0], TokenArg(p.X, 1))))
        {
            group.DenseUsable = false;
        }
    }

    /// <summary>
    /// The unsplit multi-output GEMM of a group (matmul.slang gemm_cm2 with MULTI and no SPLITK) on targets without CUDA C++: one launch
    /// over the concatenated weight rows for the batches whose concatenated grid of 128-row tiles fills a wave (below, wall times are equal: the separate launches overlap). Each
    /// tile stores dense rows of its member's output (with its bias row). Separate launches run in waves of their own: at 2048 rows on
    /// 188 SMs (376 workgroups at once) gpt-oss-20b's q [2880 → 4096] is 512 tiles, so a third of the second wave is idle, and k / v
    /// split K and reduce in a launch each. <c>SHARPLIGHT_MULTI_GEMM_DENSE_MIN_ROWS=0</c> keeps the members' launches.
    /// </summary>
    private void EmitMultiGemmDense(MultiGemmGroup group)
    {
        if (!group.DenseUsable || group.Members.Count > 3 || !group.Members.All(group.DenseParts.ContainsKey))
        {
            return;
        }

        var parts = group.Members.Select(m => group.DenseParts[m]).ToList();
        var first = parts[0];
        // Only with biases: their Adds run as launches of their own otherwise. Without them the separate launches overlap on the queue
        // and the one launch gains nothing (Llama-3.1-8B bf16 pp2048: -0.5 % to +0.2 %).
        if (parts.Any(pt => pt.Bias is null || pt.Activations.Buffer != first.Activations.Buffer
                            || pt.Activations.ByteOffset != first.Activations.ByteOffset || pt.Weight.Type != first.Weight.Type
                            || pt.Weight.Shape[1] != first.Weight.Shape[1] || pt.RowsMax != first.RowsMax
                            || new[] { "X_F16", "X_STRIDE", "WFMT", "ROW_BYTES" }.Any(key => pt.Macros.GetValueOrDefault(key) != first.Macros.GetValueOrDefault(key))))
        {
            return;
        }

        long[] widths = [.. parts.Select(pt => pt.Weight.Shape[0])];
        long n = widths.Sum();
        long k = first.Weight.Shape[1];
        bool Serves(long rows) => rows >= DiagnosticSwitches.MultiGemmDenseMinRows && Gemm2TileRowsFor(rows) == Gemm2TileRows
                                  && Grid.Div(n, Gemm2TileColumns) * Grid.Div(rows, Gemm2TileRows) >= GemmWaveTiles;
        if (!Serves(first.RowsMax) || widths.SkipLast(1).Any(w => w % Gemm2TileColumns != 0))
        {
            return;
        }

        var rowsOf = first.Rows;
        Func<Bindings, bool> serves = b => Serves(rowsOf(b)) && parts.All(pt => pt.Serves(b));
        var macros = new Dictionary<string, string>(Gemm2Macros(new Dictionary<string, string>(first.Macros)
        {
            ["N"] = n.ToString(CultureInfo.InvariantCulture),
            ["Y_STRIDE"] = n.ToString(CultureInfo.InvariantCulture),
        }, Gemm2TileRows))
        {
            ["MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture),
            ["MULTI_O1"] = widths[0].ToString(CultureInfo.InvariantCulture),
            ["MULTI_O2"] = (parts.Count > 2 ? widths[0] + widths[1] : n).ToString(CultureInfo.InvariantCulture),
            ["MULTI_BIAS"] = "1",
        };
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        KernelArg[] biases = [.. parts.Select(pt => Pointer(pt.Bias!))];
        var outer = _launchCondition;
        _launchCondition = null;
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} fused[Add]", group.Members,
            [new KernelVariant(serves, Lib("matmul.slang", "gemm_cm2", macros), b => new Grid(Grid.Div(n, Gemm2TileColumns), Grid.Div(rowsOf(b), Gemm2TileRows)))],
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), Pointer(first.Output), .. weights, .. outputs, .. biases, first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight), .. parts.Select(pt => pt.Bias!)], [.. parts.Select(pt => pt.Output)]);
        _launchCondition = outer;
        group.DenseServes = serves;
        if (DiagnosticSwitches.MultiGemmDebug)
        {
            Console.Error.WriteLine($"unsplit multi-output GEMM of {string.Join(", ", group.Members.Select(m => m.Output.Name))} up to {first.RowsMax} rows");
        }
    }

    /// <summary>
    /// The multi-output GEMM of <paramref name="group"/> on one kernel family (see <see cref="EmitMultiGemm(MultiGemmGroup)"/>), for
    /// batches of at least <paramref name="minRows"/> rows.
    /// </summary>
    private void EmitMultiGemm(MultiGemmGroup group, bool family, long minRows)
    {
        void Skip(string why)
        {
            if (DiagnosticSwitches.MultiGemmDebug)
            {
                Console.Error.WriteLine($"multi-output GEMM of {string.Join(", ", group.Members.Select(m => m.Output.Name))} not emitted: {why}");
            }
        }

        if (!group.Usable)
        {
            Skip("a member's split launch does not fit");
            return;
        }

        var parts = group.Members.Select(m => group.Parts[(m, family)]).ToList();
        var first = parts[0];
        bool fp8 = first.Fp8;
        bool bias = first.Bias is not null;
        if (parts.Any(pt => pt.Fp8 != fp8 || (pt.Bias is not null) != bias || pt.Activations.Buffer != first.Activations.Buffer
                            || pt.Activations.ByteOffset != first.Activations.ByteOffset || pt.Weight.Type != first.Weight.Type
                            || pt.Weight.Shape[1] != first.Weight.Shape[1] || !DenseRowsOf(pt.Output, pt.Weight.Shape[0]))
            || (fp8 && bias))
        {
            Skip("members differ (kernel, bias, activations, weights or output layout)");
            return;
        }

        foreach (var key in new[] { "X_F16", "X_STRIDE", "X_RS", "WFMT", "ROW_BYTES" })
        {
            if (parts.Any(pt => pt.Macros.GetValueOrDefault(key) != first.Macros.GetValueOrDefault(key)))
            {
                Skip("macro " + key + " differs");
                return;
            }
        }

        long[] widths = [.. parts.Select(pt => pt.Weight.Shape[0])];
        long n = widths.Sum();
        long k = first.Weight.Shape[1];
        long o1 = widths[0];
        long o2 = parts.Count > 2 ? widths[0] + widths[1] : n;
        long rowsMax = Math.Min(first.RowsMax, MultiGemmMaxRows);
        int blockK = DiagnosticSwitches.GemmBlockK == 64 && k % 64 == 0 ? 64 : 32;
        int TileRows(long rows) => fp8 ? MmqTileRowsFor(rows, n, k, 128, fp8: true) : Gemm2TileRowsFor(rows);
        int Columns(int tileRows) => fp8 ? MmqColumns(tileRows) : Gemm2Columns(tileRows);
        int Split(long rows) => DiagnosticSwitches.MultiGemmSplit ?? (fp8 ? QuantizedGemmSplit(n, k, rows, 128, fp8: true)
            : ChooseSplit(n, k, rows, TileRows(rows), Columns(TileRows(rows)), blockK, GemmWaveTiles));

        var tiledSplits = new SortedSet<(int TileRows, int Split)>();
        long scratchBytes = 0;
        long tiles = 0;
        for (long rows = minRows; rows <= rowsMax; rows++)
        {
            int split = Split(rows);
            int tileRows = TileRows(rows);
            if (split <= 1 || o1 % Columns(tileRows) != 0 || o2 % Columns(tileRows) != 0)
            {
                continue;
            }

            tiledSplits.Add((tileRows, split));
            scratchBytes = Math.Max(scratchBytes, split * rows * n * 4);
            tiles = Math.Max(tiles, Grid.Div(n, Columns(tileRows)) * Grid.Div(rows, tileRows));
        }

        if (tiledSplits.Count == 0)
        {
            Skip("no batch splits K");
            return;
        }

        var rowsOf = first.Rows;
        var fits = tiledSplits.ToHashSet();
        group.Serves[family] = b =>
        {
            long rows = rowsOf(b);
            return rows >= minRows && rows <= rowsMax && fits.Contains((TileRows(rows), Split(rows))) && parts.All(pt => pt.Serves(b));
        };

        if (DiagnosticSwitches.MultiGemmDebug)
        {
            Console.Error.WriteLine($"multi-output GEMM of {string.Join(", ", group.Members.Select(m => m.Output.Name))} ({(fp8 ? "fp8" : "gemm_cm2")}, "
                                    + $"bias {bias}): splits {string.Join(" ", tiledSplits)}");
        }

        if (bias)
        {
            group.StoresBias.Add(family);
        }

        var partial = SplitScratch(scratchBytes);
        bool fused = DiagnosticSwitches.MultiGemmFused && _opt.CrossWorkgroupFences;
        var arrivals = fused ? SplitArrivals(tiles) : null;
        var serves = group.Serves[family];
        var native = fp8 ? EmitNativeFp8MultiGemm(group, parts, widths, k, serves)
            : EmitNativeF16MultiGemm(group, parts, widths, k, serves) ?? EmitNativeKQuantMultiGemm(group, parts, widths, k, serves);
        Func<Bindings, bool> splitServes = native is null ? serves : b => serves(b) && !native(b);
        var variants = tiledSplits.Select(ts =>
        {
            var macros = fp8
                ? new Dictionary<string, string>(Fp8GemmMacros(first.Weight.Type, n, k, ts.TileRows, ts.Split))
                : new Dictionary<string, string>(Gemm2Macros(new Dictionary<string, string>(first.Macros)
                {
                    ["N"] = n.ToString(CultureInfo.InvariantCulture),
                    ["Y_STRIDE"] = n.ToString(CultureInfo.InvariantCulture),
                }, ts.TileRows, ts.Split)) { ["SPLITK"] = ts.Split.ToString(CultureInfo.InvariantCulture) };
            if (fused)
            {
                macros["SPLITK_FUSED"] = "1";
                AddCrossWorkgroupMacros(macros);
            }

            macros["MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture);
            macros["MULTI_O1"] = o1.ToString(CultureInfo.InvariantCulture);
            macros["MULTI_O2"] = o2.ToString(CultureInfo.InvariantCulture);
            macros["MULTI_BIAS"] = bias ? "1" : "0";
            var kernel = fp8 ? Lib("gemm_fp8.slang", "gemm_fp8", macros) : Lib("matmul.slang", "gemm_cm2", macros);
            int columns = Columns(ts.TileRows);
            return new KernelVariant(b => splitServes(b) && TileRows(rowsOf(b)) == ts.TileRows && Split(rowsOf(b)) == ts.Split, kernel,
                fp8 ? b => new Grid(Grid.Div(rowsOf(b), ts.TileRows), Grid.Div(n, columns), (uint)ts.Split)
                    : b => new Grid(Grid.Div(n, columns), Grid.Div(rowsOf(b), ts.TileRows), (uint)ts.Split));
        });

        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        KernelArg[] biases = bias ? [.. parts.Select(pt => Pointer(pt.Bias!))] : [];
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} split-k", group.Members, [.. variants],
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(partial), Pointer(first.Output), .. arrivals is null ? (KernelArg[])[] : [Pointer(arrivals)],
             .. weights, .. outputs, .. biases, first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight), .. bias ? parts.Select(pt => pt.Bias!) : []],
            fused ? [partial, .. parts.Select(pt => pt.Output), arrivals!] : [partial]);
        if (fused)
        {
            return;
        }

        // The reduction of the concatenated partials, each column stored to its member's output (with its bias); w is the row-ranged
        // f16 copy of the activations where the GEMM read one (its row scales are undone here), else the first weight.
        bool ranged = first.Macros.ContainsKey("X_RS");
        var reduceVariants = tiledSplits.Select(ts => ts.Split).Distinct().Select(splitCount =>
        {
            var macros = new Dictionary<string, string>(WithoutSplit(first.Macros))
            {
                ["N"] = n.ToString(CultureInfo.InvariantCulture),
                ["Y_STRIDE"] = n.ToString(CultureInfo.InvariantCulture),
                ["SPLITK"] = splitCount.ToString(CultureInfo.InvariantCulture),
                ["MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture),
                ["MULTI_O1"] = o1.ToString(CultureInfo.InvariantCulture),
                ["MULTI_O2"] = o2.ToString(CultureInfo.InvariantCulture),
                ["MULTI_BIAS"] = bias ? "1" : "0",
            };
            if (fp8)
            {
                macros.Remove("X_RS");
            }

            return new KernelVariant(b => splitServes(b) && Split(rowsOf(b)) == splitCount, Lib("matmul.slang", "splitk_reduce", macros),
                b => new Grid(Grid.Div(rowsOf(b) * n, 256)));
        });
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] split-k reduce", group.Members, [.. reduceVariants],
            [Pointer(partial), ranged && !fp8 ? Pointer(first.Activations) : Pointer(first.Weight), Pointer(first.Output), Pointer(first.Output),
             .. weights, .. outputs, .. biases, first.Tokens],
            [partial, .. ranged && !fp8 ? [first.Activations] : (TensorRef[])[], .. bias ? parts.Select(pt => pt.Bias!) : []],
            [.. parts.Select(pt => pt.Output)]);
    }

    /// <summary>
    /// Rows from which the multi-output decode form serves on 64-row token tiles (<see cref="EmitNativeFp8MultiGemm"/>). RTX PRO 4500,
    /// Qwen3-8B-FP8 decode steps (BatchBench <c>--text</c>, GPU ms, two alternated pairs): 48 sequences 15.58-15.59 → 15.45-15.48, 64: 16.65
    /// → 16.48, but 32: 14.66-14.67 → 14.92-14.98 (its 96 blocks of q / k / v run two waves at one block per SM, 42 µs against 40.6 + 2.8
    /// for the K split). Up to <see cref="NativeFp8ShortTileMaxRows"/> rows the 32-row token tiles serve instead (two blocks per SM), so
    /// the bound is their end (#1762; it was 48 from before the short tiles, which left 33-47 rows to the generated GEMM's K split):
    /// RTX PRO 6000, Qwen3.8-27B-NVFP4 (FP8 q / k / v and delta-net in-projections), 16 decode rows next to a prompt chunk of 17-31 rows
    /// (GPU ms) 22.03-23.17 → 21.46-22.58, the in-projection [5120 → 10240 + 6144] 79 µs (K split + reduce) → ~63 µs per layer.
    /// </summary>
    private const long NativeFp8MultiMinRows = 33;

    /// <summary>
    /// The decode form of the hand-written FP8 GEMM over the group's concatenated weight rows (<c>gemm_fp8_native.cu</c> MULTI: 64-row
    /// token and weight tiles, 32-row token tiles up to <see cref="NativeFp8ShortTileMaxRows"/> rows, each block in one member's matrix,
    /// storing to that member's output) for the decode batches of at most <see cref="NativeFp8ShortTileMaxRows"/> and of
    /// <see cref="NativeFp8MultiMinRows"/> to 64 rows the multi-output GEMM serves (<paramref name="serves"/>), when every member is a
    /// matrix the hand-written GEMM takes; batches of up to <see cref="Fp8DecodeKernelMaxRows"/> rows on the multi-output form of the
    /// register-streaming <c>gemm_fp8_decode.cu</c> (#1109, RTX 5090 at 16 rows: Qwen3-8B-FP8 q / k / v [4096 → 6144] 25.1 → 19.3 µs).
    /// Returns the batches it serves, or null. One launch instead of the K-split GEMM and its reduction (k and v alone on the decode form ran 16 blocks each, ~300 GB/s). Each output sums its K blocks in the order of the
    /// member's own decode-form launch.
    /// </summary>
    private Func<Bindings, bool>? EmitNativeFp8MultiGemm(MultiGemmGroup group, List<MultiGemmPart> parts, long[] widths, long k, Func<Bindings, bool> serves)
    {
        var first = parts[0];
        int columns = NativeFp8DecodeColumns;
        var xcap = DenseScaleCapacityOf(first.Activations);
        if (columns == NativeFp8Tile || DiagnosticSwitches.NativeGemmMinRows is not null || parts.Count > 3 || xcap <= 0
            || parts.Any(pt => !UseNativeFp8Gemm(pt.Weight.Type, pt.Weight.Shape[0], k)))
        {
            return null;
        }

        long n = widths.Sum();
        var rowsOf = first.Rows;
        Func<Bindings, bool> tall = b => serves(b) && rowsOf(b) >= NativeFp8MultiMinRows && rowsOf(b) <= 64;
        Func<Bindings, bool> shortRows = b => serves(b) && rowsOf(b) <= NativeFp8ShortTileMaxRows;
        Func<Bindings, bool> decode = b => tall(b) || shortRows(b);
        var multi = new Dictionary<string, string>
        {
            ["MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture),
            ["MULTI_O1"] = widths[0].ToString(CultureInfo.InvariantCulture),
            ["MULTI_O2"] = (parts.Count > 2 ? widths[0] + widths[1] : n).ToString(CultureInfo.InvariantCulture),
        };
        // Batches of at most Fp8DecodeKernelMaxRows rows on the register-streaming decode GEMM's multi-output form (#1109).
        bool streaming = UseFp8DecodeKernel(n, k) && widths.SkipLast(1).All(w => w % 128 == 0);
        Func<Bindings, bool> streams = b => streaming && shortRows(b) && rowsOf(b) <= Fp8DecodeKernelMaxRows;
        KernelVariant[] variants = [NativeFp8Variant(n, k, null, xcap, 64, columns, tall, rowsOf, multi),
            NativeFp8Variant(n, k, null, xcap, 32, columns, b => shortRows(b) && !streams(b), rowsOf, multi),
            .. streaming ? Fp8DecodeVariants(n, k, null, streams, rowsOf, multi) : []];
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} native", group.Members, variants,
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), .. weights, .. outputs, first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight)], [.. parts.Select(pt => pt.Output)]);
        return decode;
    }

    /// <summary>
    /// The decode form of the hand-written f16 GEMM over the group's concatenated weight rows (<c>gemm_f16_native.cu</c> H_CFG 2 with
    /// MULTI: each block's weight tile in one member's matrix, storing to that member's output with its bias) for the decode batches of
    /// <see cref="NativeF16DecodeMinRows"/> to 64 rows the multi-output GEMM serves (<paramref name="serves"/>), when every member takes
    /// the decode form and every member boundary is a multiple of its weight tile. Returns the batches it serves, or null. One launch
    /// instead of the K-split GEMM and its reduction.
    /// </summary>
    private Func<Bindings, bool>? EmitNativeF16MultiGemm(MultiGemmGroup group, List<MultiGemmPart> parts, long[] widths, long k, Func<Bindings, bool> serves)
    {
        var first = parts[0];
        long n = widths.Sum();
        int columns = NativeF16DecodeColumns(n);
        if (parts.Count > 3 || parts.Any(pt => !UseNativeF16Decode(pt.Weight.Type, n, k, pt.Macros)) || widths.SkipLast(1).Any(w => w % columns != 0))
        {
            return null;
        }

        bool bias = first.Bias is not null;
        var rowsOf = first.Rows;
        Func<Bindings, bool> decode = b => serves(b) && rowsOf(b) >= NativeF16DecodeMinRows && rowsOf(b) <= NativeF16DecodeTileRows;
        var multi = new Dictionary<string, string>
        {
            ["MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture),
            ["MULTI_O1"] = widths[0].ToString(CultureInfo.InvariantCulture),
            ["MULTI_O2"] = (parts.Count > 2 ? widths[0] + widths[1] : n).ToString(CultureInfo.InvariantCulture),
        };
        long? rangeScales = _rangeScales.TryGetValue(first.Activations, out long xrs) ? xrs : null;
        bool streamK = NativeF16DecodeStreamK(n, columns);
        var variant = NativeF16DecodeVariant(n, k, decode, rowsOf, bias, rangeScales, multi, streamK: streamK);
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        KernelArg[] firstBias = bias ? [Pointer(first.Bias!)] : [];
        KernelArg[] biases = bias ? [.. parts.Skip(1).Select(pt => Pointer(pt.Bias!))] : [];
        string label = $"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} native decode";
        KernelArg[] args = [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), .. firstBias, .. weights, .. outputs, .. biases, first.Tokens];
        TensorRef[] reads = [first.Activations, .. parts.Select(pt => pt.Weight), .. bias ? parts.Select(pt => pt.Bias!) : []];
        TensorRef[] writes = [.. parts.Select(pt => pt.Output)];
        if (streamK)
        {
            EmitStreamK(label, group.Members, [variant], args, reads, writes, NativeF16DecodeStreamKSlotBytes(columns));
        }
        else
        {
            Emit(label, group.Members, [variant], args, reads, writes);
        }

        return decode;
    }

    /// <summary>
    /// Records a member's launch on the hand-written f16 GEMM's prompt-sized tiles for its multi-output group (none: no group) and
    /// returns the condition its own launch adds: the bindings the group's multi-output form does not serve.
    /// </summary>
    private Func<Bindings, bool> NoteMultiGemmTallPart(Node matmul, MultiGemmTallPart part)
    {
        if (!DiagnosticSwitches.MultiGemmTall || !_multiGemmOf.TryGetValue(matmul, out var group) || !group.TallParts.TryAdd(matmul, part))
        {
            return _ => true;
        }

        return b => !(group.TallServes?.Invoke(b) ?? false);
    }

    /// <summary>The bindings of at least <paramref name="minRows"/> rows under the current launch condition.</summary>
    private Func<Bindings, bool> TallCondition(long minRows, Func<Bindings, long> rows)
    {
        var condition = _launchCondition;
        return b => (condition?.Invoke(b) ?? true) && rows(b) >= minRows;
    }

    /// <summary>The variants, each also requiring <paramref name="condition"/>.</summary>
    private static KernelVariant[] Unless(KernelVariant[] variants, Func<Bindings, bool> condition)
        => [.. variants.Select(v => v with { When = b => condition(b) && v.When(b) })];

    /// <summary>
    /// The multi-output form of the hand-written f16 GEMM's prompt-sized tiles (<c>gemm_f16_native.cu</c> H_CFG 0 / 1 with MULTI)
    /// over the concatenated weight rows of a group whose members all run on those tiles (<see cref="MultiGemmGroup.TallParts"/>):
    /// one launch instead of one per member, each block's weight tile in one member's matrix, storing to its output with its bias.
    /// The short k / v matrices alone fill less than a wave each (gpt-oss-20b at 2,008 rows: 2 x 16 blocks of 128 x 256 on 82 SMs,
    /// 51 µs each) and q leaves its fourth wave nearly empty; together they fill it (RTX PRO 4500, 2,048 rows: 378 + 2 x 51.4 →
    /// 406 µs per layer). Each output is the product its member's launch computes (the same tile and K order).
    /// <c>SHARPLIGHT_MULTI_GEMM_TALL=0</c> keeps the members' launches.
    /// </summary>
    private void EmitNativeF16TallMultiGemm(MultiGemmGroup group)
    {
        if (group.Members.Count > 3 || !group.Members.All(group.TallParts.ContainsKey))
        {
            return;
        }

        var parts = group.Members.Select(m => group.TallParts[m]).ToList();
        if (parts.Any(pt => pt.Fp8))
        {
            return;
        }

        var first = parts[0];
        bool bias = first.Bias is not null;
        if (parts.Any(pt => pt.Activations.Buffer != first.Activations.Buffer || pt.Activations.ByteOffset != first.Activations.ByteOffset
                            || (pt.Bias is not null) != bias || pt.RangeScales != first.RangeScales || pt.MinRows != first.MinRows
                            || pt.MaxRows != first.MaxRows || pt.Weight.Type != first.Weight.Type || pt.Weight.Shape[1] != first.Weight.Shape[1]
                            || !DenseRowsOf(pt.Output, pt.Weight.Shape[0]) || pt.Weight.Shape[0] % 2 != 0))
        {
            return;
        }

        long[] widths = [.. parts.Select(pt => pt.Weight.Shape[0])];
        long n = widths.Sum();
        long k = first.Weight.Shape[1];
        bool Allowed(int config) => widths.SkipLast(1).All(w => w % s_nativeF16TileColumns[config] == 0);
        if (!s_nativeF16Configs.Any(Allowed))
        {
            return;
        }

        var multi = new Dictionary<string, string>
        {
            ["MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture),
            ["MULTI_O1"] = widths[0].ToString(CultureInfo.InvariantCulture),
            ["MULTI_O2"] = (parts.Count > 2 ? widths[0] + widths[1] : n).ToString(CultureInfo.InvariantCulture),
        };
        Func<Bindings, bool> serves = b => parts.All(pt => pt.Serves(b));
        var rowsOf = first.Rows;
        // Members whose output the gated norm loads as bf16 (#1301: the z gate) store bf16 from their plane's rows on.
        long[]? y16 = parts.Any(pt => pt.Y16Min > 0) && widths.All(w => w % 4 == 0) ? [.. parts.Select(pt => pt.Y16Min)] : null;
        if (y16 is null && parts.Any(pt => pt.Y16Min > 0))
        {
            return;
        }

        // #1321: codebook products' decoded panels: up to the tile decode's rows the GEMM decodes every member's codes in its weight tile
        // loads (as their own launches do), above it reads the panels.
        var tiles = parts.Select(pt => CodebookTileOf(pt.Weight)).ToList();
        var cb = tiles[0];
        if (tiles.Any(t => (t is null) != (cb is null) || (t is not null && (!t.Macros.SequenceEqual(cb!.Macros) || t.MaxRows != cb.MaxRows))))
        {
            return;
        }

        KernelVariant[] Variants(bool sk, IReadOnlyDictionary<string, string> macros, Func<long, bool>? servedRows)
            => Unless(NativeF16Variants(n, k, first.MaxRows, null, rowsOf, first.MinRows, bias, first.RangeScales, Allowed, macros, sk, widths,
                y16Min: y16, servedRows: servedRows), serves);
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        KernelArg[] firstBias = bias ? [Pointer(first.Bias!)] : [];
        KernelArg[] biases = bias ? [.. parts.Skip(1).Select(pt => Pointer(pt.Bias!))] : [];
        TensorRef[] biasReads = bias ? [.. parts.Select(pt => pt.Bias!)] : [];
        string label = $"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} native{(bias ? " fused[Add]" : "")}";
        var outer = _launchCondition;
        _launchCondition = null;
        Func<long, bool>? panelRows = null;
        if (cb is not null)
        {
            var cbMacros = new Dictionary<string, string>(multi);
            foreach (var (key, value) in cb.Macros)
            {
                cbMacros[key] = value;
            }

            long most = cb.MaxRows;
            EmitNativeF16Rows(label + " tile-decode", group.Members, sk => Variants(sk, cbMacros, r => r <= most),
                [Pointer(first.Activations), Pointer(cb.Codes), Pointer(first.Output), .. firstBias, .. tiles.Skip(1).Select(t => Pointer(t!.Codes)), .. outputs,
                    .. biases, .. tiles.SelectMany(t => new[] { Pointer(t!.Books), Pointer(t.Scales) }), first.Tokens],
                [first.Activations, .. tiles.SelectMany(t => new[] { t!.Codes, t.Books, t.Scales }), .. biasReads], [.. parts.Select(pt => pt.Output)]);
            panelRows = r => r > most;
        }

        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        EmitNativeF16Rows(label, group.Members, sk => Variants(sk, multi, panelRows),
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), .. firstBias, .. weights, .. outputs, .. biases, first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight), .. biasReads], [.. parts.Select(pt => pt.Output)]);
        _launchCondition = outer;
        group.TallServes = serves;
    }

    /// <summary>
    /// The multi-output form of the hand-written FP8 GEMM's 128-row tiles (<c>gemm_fp8_tma.cu</c> MULTI) over the concatenated weight
    /// rows of a group whose members all run there on the same E4M3 activation rows (<see cref="MultiGemmGroup.TallParts"/> with
    /// <see cref="MultiGemmTallPart.Fp8"/>): one launch instead of one per member, each tile in one member's matrix, storing to its
    /// output, for the batches where the concatenation runs on 128-row tiles. The short k / v matrices alone fill 1.6 waves each
    /// (Qwen3-8B-FP8 at 2,048 rows: 128 tiles on 82 SMs, 72-79 µs). Each output is the product its member's launch computes (the same
    /// tile and K order). <c>SHARPLIGHT_MULTI_GEMM_TALL=0</c> keeps the members' launches.
    /// </summary>
    private void EmitNativeFp8TallMultiGemm(MultiGemmGroup group)
    {
        if (group.Members.Count > 3 || !group.Members.All(group.TallParts.ContainsKey))
        {
            return;
        }

        var parts = group.Members.Select(m => group.TallParts[m]).ToList();
        var first = parts[0];
        if (parts.Any(pt => !pt.Fp8 || pt.Bias is not null || pt.Activations.Buffer != first.Activations.Buffer
                            || pt.Activations.ByteOffset != first.Activations.ByteOffset || pt.MinRows != first.MinRows || pt.MaxRows != first.MaxRows
                            || pt.Weight.Type != first.Weight.Type || pt.Weight.Shape[1] != first.Weight.Shape[1]
                            || !DenseRowsOf(pt.Output, pt.Weight.Shape[0]) || pt.Weight.Shape[0] % NativeFp8Tile != 0 || pt.KSplit != first.KSplit)
            || DenseScaleCapacityOf(first.Activations) <= 0 || !NativeFp8TensorCopies)
        {
            return;
        }

        long xcap = DenseScaleCapacityOf(first.Activations);
        long[] widths = [.. parts.Select(pt => pt.Weight.Shape[0])];
        long n = widths.Sum();
        long k = first.Weight.Shape[1];
        var rowsOf = first.Rows;
        Func<Bindings, bool> serves = b => parts.All(pt => pt.Serves(b)) && NativeFp8TileRows(rowsOf(b), n, k, false) == NativeFp8Tile;
        bool uniform = parts.All(pt => pt.UniformScales);
        // Members whose output a bf16 reader loads (#1300: the z gate's norm, under Reduced the conv's in-projection) store bf16 from their
        // plane's rows on; every step the form serves has at least MinRows rows.
        long[] y16 = [.. parts.Select(pt => TmaY16Min(pt.Y16Min, first.MinRows))];
        // A fixed K split (#1640): the sliced tiles, tile by tile (batch-invariant serving runs no stream-K).
        int kSplit = first.KSplit;
        var variants = NativeFp8TmaVariants(n, k, null, xcap, serves, rowsOf, uniformScales: uniform, multiWidths: widths, streamK: false, y16Min: y16,
            kSplit: kSplit);
        var streamKVariants = kSplit == 1 && NativeFp8StreamKUsed(n, k, first.MinRows, first.MaxRows)
            ? NativeFp8TmaVariants(n, k, null, xcap, serves, rowsOf, uniformScales: uniform, multiWidths: widths, streamK: true, y16Min: y16) : [];
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        var outer = _launchCondition;
        _launchCondition = null;
        string label = $"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} fp8 native";
        KernelArg[] args = [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), .. weights, .. outputs, first.Tokens];
        TensorRef[] reads = [first.Activations, .. parts.Select(pt => pt.Weight)];
        TensorRef[] writes = [.. parts.Select(pt => pt.Output)];
        Emit(label, group.Members, variants, args, reads, writes);
        EmitStreamK(label, group.Members, streamKVariants, args, reads, writes, NativeFp8StreamKSlotBytes);
        _launchCondition = outer;
        group.TallServes = serves;
    }

    /// <summary>True when <paramref name="r"/> holds dense rows of <paramref name="width"/> values.</summary>
    private static bool DenseRowsOf(TensorRef r, long width)
        => r.Strides.Length >= 1 && r.Strides[^1] == 1 && r.Shape[^1] == width
           && Enumerable.Range(0, r.Shape.Length - 1).All(i => r.Strides[i] == r.Strides[i + 1] * r.Shape[i + 1]);
}
