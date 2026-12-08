using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The generated store epilogue of the Slang int8 GEMM (<c>mmq.slang</c> <c>gemm_mmq</c> with <c>MM_EPI</c>, #1704) and of its split-K
    /// reduction (<c>splitk_reduce</c>, #1746): the source before the kernel file (<c>mm_epi</c>, or with <paramref name="Members"/> the member
    /// functions and <c>MM_EPI_SPLIT_FUNCTION</c>), the tensors it reads with their access kinds (<see cref="MatMulEpilogueArgKind"/>; none
    /// for the split form, which reads its tensors itself), its one-element constants as float launch arguments (<see cref="EpilogueScalars"/>),
    /// the tensor it writes instead of the product, the fused group and its label. With <paramref name="Members"/> (<c>MM_EPI_YSPLIT</c>,
    /// <see cref="MmqSlicedEpilogueSource"/>): the outputs of the column members (<paramref name="Output"/> the first) and the member units.
    /// </summary>
    private sealed record MmqEpilogueCode(string Source, TensorRef[] Args, int[] Kinds, KernelArg[] Scalars, TensorRef Output, List<Node> Group, string Label,
        TensorRef[]? Members = null, LoweringUnit[]? MemberUnits = null, KvHalfCopy?[]? MemberCopies = null)
    {
        /// <summary>The members' outputs, or the group's output.</summary>
        public TensorRef[] Outputs => Members ?? [Output];

        /// <summary>The f16 copies of the members that attention reads as an f16 K / V cache (<see cref="SlicedMemberKvHalfCopy"/>, #1940), in member order.</summary>
        public KvHalfCopy[] HalfCopies => [.. (MemberCopies ?? []).OfType<KvHalfCopy>()];

        /// <summary>The tensors the launch writes, in the order of its pointer arguments: <see cref="Outputs"/>, then the f16 copies (<c>yh0</c> .. <c>yh2</c>).</summary>
        public TensorRef[] Writes => [.. Outputs, .. HalfCopies.Select(c => c.Copy)];

        /// <summary>
        /// True once every member copy's readers took it (<see cref="KvHalfCopy.HalfOnly"/>, settled after the segment is lowered): the store
        /// then skips the f32 rows of those members (<c>MM_EPI_YSPLIT_HO</c>).
        /// </summary>
        public bool HalfOnly => HalfCopies is { Length: > 0 } copies && copies.All(c => c.HalfOnly);
    }

    /// <summary>
    /// True when the Slang int8 GEMM serves plan <paramref name="p"/> in its integer form (<c>MQ_INTEGER</c>, #1704): repacked Q8_0 weights
    /// whose block scales are all 1 (<see cref="Models.WeightInfo.UnitBlockScales"/>: the integer products of static int8 QDQ files) times
    /// integer activation codes (<see cref="Graph.Optimization.QuantizedProducts.IsInt8"/>, block scale 1 as <c>quantize_q8_1</c>'s
    /// <c>Q8_INTEGER</c>), so the int32 block products sum over all of K and no block scale is read. K below 2^17 keeps the int32 sums exact.
    /// <c>SHARPLIGHT_MMQ_INTEGER=0</c> keeps the per-block scaling.
    /// </summary>
    private bool MmqIntegerProduct(MatMulPlan p)
        => DiagnosticSwitches.MmqInteger && p.W.Type == ShaderTypes.Q8_0R && p.K < (1L << 17) && p.Node.Inputs[1].Weight is { UnitBlockScales: true }
           && Graph.Optimization.QuantizedProducts.IsInt8(RootOf(p.Node.Inputs[0]));

    /// <summary>
    /// The store epilogue of <paramref name="epilogue"/> over the product of plan <paramref name="p"/> for the Slang int8 GEMM, or null when
    /// it does not apply: CUDA compiles with <c>SHARPLIGHT_MMQ_CUDA_EPILOGUE=0</c> (there the hand-written GEMM has its own,
    /// <see cref="NativeMmqEpilogueSource"/>, and this one serves the rows below it, #2102), an operand that is neither
    /// a scalar, a vector along the output columns nor a tensor of the product's shape, more than <see cref="MaxNativeMmqEpilogueArgs"/> tensors
    /// (#1746: DINOv2's scale, bias, layer-scale gamma and residual), a product that is not dense rows of N, a member of a q / k / v group or
    /// of split columns, or <c>SHARPLIGHT_MMQ_EPILOGUE=0</c>. A product sliced into column members (<see cref="LoweringUnit.SlicedEpilogues"/>)
    /// takes the split form (<see cref="MmqSlicedEpilogueSource"/>) where it fits. The expressions are those of the elementwise launch
    /// (<see cref="OpExpr"/>); one-element constants are float launch arguments, so the layers of an encoder share one kernel per shape.
    /// </summary>
    private MmqEpilogueCode? MmqEpilogueSource(MatMulPlan p, MatMulEpilogue epilogue)
    {
        var matmul = p.Node;
        if (!DiagnosticSwitches.MmqEpilogue || (_compiler.CompilesCuda(_opt.Target) && !DiagnosticSwitches.MmqCudaEpilogue) || !p.Y.IsDense
            || p.Macros["Y_STRIDE"] != p.N.ToString(CultureInfo.InvariantCulture) || _multiGemmOf.ContainsKey(matmul) || _columnSlices.Contains(matmul.Output)
            || _columnSlices.Contains(epilogue.Output) || !epilogue.Output.Shape.Equals(matmul.Output.Shape)
            || MatMulEpilogueTensorCount(matmul, epilogue) > MaxNativeMmqEpilogueArgs)
        {
            return null;
        }

        if (_slicedHead is { SlicedEpilogues: { } members, MatMulHead: { } head } && head == matmul
            && MmqSlicedEpilogueSource(p, epilogue, members) is { } sliced)
        {
            return sliced;
        }

        var name = new Dictionary<Value, string> { [matmul.Output] = "m0" };
        var inGroup = epilogue.Group.Select(n => n.Output).ToHashSet();
        var args = new List<TensorRef>();
        var kinds = new List<int>();
        var scalars = new EpilogueScalars();
        var columns = matmul.Inputs[1].Shape[0];
        foreach (var v in epilogue.Group.SelectMany(n => n.Inputs).Where(v => v != matmul.Output && !inGroup.Contains(v)).Distinct())
        {
            if (EpilogueLiteral(v) is not null)
            {
                name[v] = scalars.Of(v);
                continue;
            }

            int kind = MatMulEpilogueArgKind(v, matmul.Output.Shape, columns);
            if (kind < 0)
            {
                return null;
            }

            name[v] = "a" + args.Count;
            kinds.Add(kind);
            args.Add(AsDenseF32(Ref(v), "matmul-epilogue"));
        }

        var output = Produce(epilogue.Output);
        if (!output.IsDense || output.Type != DataType.F32)
        {
            return null;
        }

        var src = new StringBuilder();
        src.AppendLine("#include \"math_ext.slang\"");
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MM_EPI_SCALARS {scalars.Fields}");
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MM_EPI_SCALARS_READ {scalars.Reads}");
        // mm_epi.slang passes six tensor values from four tensors on (#1746).
        string tensors = args.Count > MaxMatMulEpilogueArgs ? "float a0, float a1, float a2, float a3, float a4, float a5" : "float a0, float a1, float a2";
        src.AppendLine(CultureInfo.InvariantCulture, $"float mm_epi(float m0, {tensors}{scalars.Parameters}) {{");
        foreach (var node in epilogue.Group)
        {
            var local = "v" + name.Count;
            src.AppendLine(CultureInfo.InvariantCulture, $"  float {local} = {OpExpr(node, [.. node.Inputs.Select(i => name[i])])};");
            name[node.Output] = local;
        }

        src.AppendLine(CultureInfo.InvariantCulture, $"  return {name[epilogue.Output]};");
        src.AppendLine("}");
        string label = $" fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]";
        return new MmqEpilogueCode(src.ToString(), [.. args], [.. kinds], scalars.Args, output, epilogue.Group, label);
    }

    /// <summary>
    /// The split store epilogue (<c>MM_EPI_YSPLIT</c>, #1746) of a product sliced into column members (<see cref="LoweringUnit.SlicedEpilogues"/>,
    /// a QDQ encoder's merged q / k / v projection) for the Slang int8 GEMM and its split-K reduction, as the CUDA GEMM's
    /// (<see cref="NativeMmqSlicedEpilogueSource"/>, #1710): member i's function <c>mm_epi{i}</c> applies the product's own group
    /// <paramref name="epilogue"/> (over the product's column, the member's first column + n) and then the member's group (over the member's
    /// column n), and the kernel stores its value to the member's output. Null when a member does not start at a multiple of the integer
    /// form's tile width, a member's output is not a dense f32 tensor of the arena, a group does not fit, more than
    /// <see cref="MaxNativeMmqEpilogueArgs"/> tensors are read or <c>SHARPLIGHT_MMQ_SLICED_EPILOGUE=0</c> (then the product's own epilogue
    /// applies alone).
    /// </summary>
    private MmqEpilogueCode? MmqSlicedEpilogueSource(MatMulPlan p, MatMulEpilogue epilogue, List<(Node Slice, LoweringUnit Group)> members)
    {
        var matmul = p.Node;
        long tile = Math.Max(MmqColumns(64, integer: true), MmqColumns(128, integer: true));
        if (!DiagnosticSwitches.MmqSlicedEpilogue || members.Count is < 2 or > 3
            || members.Any(m => m.Slice.Attributes.Get("start", 0L) % tile != 0))
        {
            return null;
        }

        var outputs = new List<TensorRef>();
        var memberOutputs = new List<Value>();
        foreach (var (_, unit) in members)
        {
            if (unit.FusedOutputs is not [var value])
            {
                return null;
            }

            var y = Produce(value);
            if (!y.IsDense || y.Type != DataType.F32 || (y.Buffer != _arena && !_segmentOutputs.Contains(value)))
            {
                return null;
            }

            memberOutputs.Add(value);
            outputs.Add(y);
        }

        var args = new List<TensorRef>();
        var argIndex = new Dictionary<Value, int>();
        var scalars = new EpilogueScalars();
        var functions = new StringBuilder();
        var calls = new List<string>();
        var src = new StringBuilder();
        src.AppendLine("#include \"math_ext.slang\"");
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MM_EPI_YSPLIT {members.Count}");
        var columns = matmul.Inputs[1].Shape[0];
        for (int m = 0; m < members.Count; m++)
        {
            var (slice, unit) = members[m];
            long start = slice.Attributes.Get("start", 0L);
            long length = slice.Attributes.Get("length", 0L);
            if (m > 0)
            {
                src.AppendLine(CultureInfo.InvariantCulture, $"#define MM_EPI_YSPLIT_O{m} {start}");
            }

            var name = new Dictionary<Value, string> { [matmul.Output] = "m0" };
            var parameters = new List<string>();
            var reads = new List<string>();
            bool Operand(Value v, Shape shape, Dim cols, long rowWidth, string column)
            {
                if (name.ContainsKey(v))
                {
                    return true;
                }

                if (EpilogueLiteral(v) is not null)
                {
                    name[v] = scalars.Of(v);
                    return true;
                }

                int kind = MatMulEpilogueArgKind(v, shape, cols);
                if (kind < 0)
                {
                    return false;
                }

                if (!argIndex.TryGetValue(v, out int index))
                {
                    index = args.Count;
                    argIndex[v] = index;
                    args.Add(AsDenseF32(Ref(v), "matmul-epilogue"));
                }

                name[v] = "a" + parameters.Count;
                parameters.Add($"float a{parameters.Count}");
                reads.Add(kind switch
                {
                    0 => $"p.e{index}[0]",
                    1 => $"p.e{index}[{column}]",
                    _ => $"p.e{index}[t * {rowWidth} + ({column})]",
                });
                return true;
            }

            var body = new StringBuilder();
            bool Statements(List<Node> group, Shape shape, Dim cols, long rowWidth, string column)
            {
                foreach (var node in group)
                {
                    if (!node.Inputs.All(input => Operand(input, shape, cols, rowWidth, column)))
                    {
                        return false;
                    }

                    var local = "v" + name.Count;
                    body.AppendLine(CultureInfo.InvariantCulture, $"  float {local} = {OpExpr(node, [.. node.Inputs.Select(i => name[i])])};");
                    name[node.Output] = local;
                }

                return true;
            }

            if (!Statements(epilogue.Group, matmul.Output.Shape, columns, p.N, $"n + {start}"))
            {
                return null;
            }

            name[slice.Output] = name[epilogue.Output];
            if (!Statements(unit.Fused!, slice.Output.Shape, slice.Output.Shape[slice.Output.Shape.Rank - 1], length, "n"))
            {
                return null;
            }

            // Every member function takes all of the scalars (the table is complete only after the last member).
            functions.AppendLine(CultureInfo.InvariantCulture, $"float mm_epi{m}(float m0{string.Concat(parameters.Select(a => ", " + a))}SL_MM_SCALAR_PARAMS) {{");
            functions.Append(body);
            functions.AppendLine(CultureInfo.InvariantCulture, $"  return {name[memberOutputs[m]]};");
            functions.AppendLine("}");
            calls.Add($"mm_epi{m}(m0{string.Concat(reads.Select(r => ", " + r))}SL_MM_SCALAR_READS)");
        }

        if (args.Count > MaxNativeMmqEpilogueArgs)
        {
            return null;
        }

        // The members attention reads as K / V get f16 copies the store writes too (#1940).
        KvHalfCopy?[] copies = [.. memberOutputs.Select((value, m) => SlicedMemberKvHalfCopy(value, outputs[m], members[m].Group))];

        src.AppendLine(CultureInfo.InvariantCulture, $"#define MM_EPI_SCALARS {scalars.Fields}");
        src.Append(functions.ToString().Replace("SL_MM_SCALAR_PARAMS", scalars.Parameters, StringComparison.Ordinal));
        calls = [.. calls.Select(c => c.Replace("SL_MM_SCALAR_READS", scalars.Reads, StringComparison.Ordinal))];
        // mm_epis(member, m0, p, t, n), expanded by mm_epi.slang after the kernel's Params (the reads need them).
        src.Append("#define MM_EPI_SPLIT_FUNCTION float mm_epis(uint member, float m0, Params p, uint64_t t, uint n) \\\n{ \\\n");
        for (int m = 0; m < calls.Count - 1; m++)
        {
            src.Append(CultureInfo.InvariantCulture, $"  if (member == {m}) {{ return {calls[m]}; }} \\\n");
        }

        src.Append(CultureInfo.InvariantCulture, $"  return {calls[^1]}; \\\n}}\n");
        List<Node> group = [.. epilogue.Group, .. members.SelectMany(mb => mb.Group.Fused!)];
        string label = $" fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]+{members.Count} slices fused[{string.Join(",", members[0].Group.Fused!.Select(g => g.Op.Name))}]";
        if (copies.Any(c => c is not null))
        {
            int mask = 0;
            for (int m = 0; m < copies.Length; m++)
            {
                mask |= copies[m] is null ? 0 : 1 << m;
            }

            src.AppendLine(CultureInfo.InvariantCulture, $"#define MM_EPI_YSPLIT_H {mask}");
            label += " →f16 k/v";
        }

        return new MmqEpilogueCode(src.ToString(), [.. args], [], scalars.Args, outputs[0], group, label, [.. outputs], [.. members.Select(mb => mb.Group)], copies);
    }

    /// <summary>The f16 K / V copies of column members (<see cref="SlicedMemberKvHalfCopy"/>) by their member unit, for the members' own launches.</summary>
    private readonly Dictionary<LoweringUnit, KvHalfCopy> _slicedMemberCopies = [];

    /// <summary>
    /// The f16 copy of column member <paramref name="unit"/>'s output <paramref name="value"/> (dense f32 rows <paramref name="y"/> in the arena)
    /// that the sliced store of a QDQ encoder's merged q / k / v projection writes beside (or instead of) its f32 rows (<c>MM_EPI_YSPLIT_H</c>,
    /// #1940), when every reader of the member is bidirectional attention reading it as K or V through views (<see cref="KvHalfCopyOf"/>):
    /// attention then reads K / V as an f16 cache as with a fused projection's copy (<see cref="ProducerKvHalfCopy"/>; the copy rounds as
    /// <c>fe</c>'s own conversion of f32 K / V, so the scores are the same). The member's own launches (the batches the store does not serve)
    /// convert their f32 rows (<see cref="EmitKvHalfConversion"/>). Null when not applicable or <c>SHARPLIGHT_ATTN_KV_F16_COPY=0</c>.
    /// </summary>
    private KvHalfCopy? SlicedMemberKvHalfCopy(Value value, TensorRef y, LoweringUnit unit)
    {
        if (_slicedMemberCopies.TryGetValue(unit, out var known))
        {
            return known;
        }

        if (!DiagnosticSwitches.AttentionKvHalfCopy || _launchCondition is not null || _opt.MatMulInputStatistics is not null
            || KvHalfCopyOf(value, y, y.Shape[^1]) is not { } copy)
        {
            return null;
        }

        if (copy.HasQueries || copy.Column0 != 0 || copy.Copy.ByteOffset % 16 != 0)
        {
            // Not a whole-member copy the store can write: attention must not find it (its scratch stays unused).
            _kvHalfCopies.Remove(value);
            return null;
        }

        _slicedMemberCopies[unit] = copy;
        return copy;
    }

    /// <summary>The epilogue's macros of <paramref name="code"/> over <paramref name="macros"/> (<c>MM_EPI</c>, the tensor count and kinds).</summary>
    /// <remarks>With <paramref name="halfOnly"/> the members with f16 copies store no f32 rows (<c>MM_EPI_YSPLIT_HO</c>, #1940).</remarks>
    private static Dictionary<string, string> MmqEpilogueMacros(MmqEpilogueCode code, Dictionary<string, string> macros, bool halfOnly = false)
    {
        var m = new Dictionary<string, string>(macros)
        {
            ["MM_EPI"] = "1",
            ["MM_EPI_ARGS"] = code.Args.Length.ToString(CultureInfo.InvariantCulture),
        };
        if (halfOnly)
        {
            int mask = 0;
            for (int i = 0; i < code.MemberCopies!.Length; i++)
            {
                mask |= code.MemberCopies[i] is null ? 0 : 1 << i;
            }

            m["MM_EPI_YSPLIT_HO"] = mask.ToString(CultureInfo.InvariantCulture);
        }

        for (int i = 0; i < code.Kinds.Length; i++)
        {
            m["MM_EPI_K" + i] = code.Kinds[i].ToString(CultureInfo.InvariantCulture);
        }

        return m;
    }

    /// <summary><c>gemm_mmq</c> compiled with the store epilogue <paramref name="code"/> (<c>MM_EPI</c>) and <paramref name="macros"/>.</summary>
    private CompiledKernel MmqEpilogueKernel(MmqEpilogueCode code, Dictionary<string, string> macros, bool halfOnly = false)
        => _compiler.Compile("mmq_epi.slang", code.Source + "#include \"mmq.slang\"\n", "gemm_mmq", _opt.Target, MmqEpilogueMacros(code, macros, halfOnly), _opt.Cache,
            cancellationToken: _opt.Compile.CancellationToken);

    /// <summary>
    /// <c>splitk_reduce</c> (matmul.slang) applying the store epilogue <paramref name="code"/> of the Slang int8 GEMM to the reduced sums (#1746),
    /// for the K-split launches of the GEMM (DINOv2-L at batch 1).
    /// </summary>
    private CompiledKernel MmqReduceEpilogueKernel(MmqEpilogueCode code, Dictionary<string, string> macros, bool halfOnly = false)
    {
        var m = MmqEpilogueMacros(code, macros, halfOnly);
        m["KERNEL_SPLITK_REDUCE"] = "1";
        return _compiler.Compile("mmq_reduce_epi.slang", code.Source + "#include \"matmul.slang\"\n", "splitk_reduce", _opt.Target, m, _opt.Cache,
            cancellationToken: _opt.Compile.CancellationToken);
    }
}
