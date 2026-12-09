using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>The unit with <see cref="LoweringUnit.SlicedEpilogues"/> being lowered (#1710), read by <see cref="NativeMmqEpilogueSource"/>.</summary>
    private LoweringUnit? _slicedHead;

    /// <summary>
    /// Marks the matmul epilogue units (<see cref="LoweringUnit.MatMulHead"/>) whose group output is read only by two or three Slice
    /// nodes along its last axis that cover it in order, from column tiles of the int8 MMA GEMM (starts at multiples of 128), each slice
    /// read only by one plain elementwise group of the slice's shape whose operations the GEMM's store expresses and whose other inputs
    /// are scalars, vectors over the slice's columns or tensors of its shape, with one value leaving the group
    /// (<see cref="LoweringUnit.SlicedEpilogues"/>, #1710): a QDQ encoder's merged q / k / v projection (<c>ProjectionMerge</c>), whose
    /// members each requantize their own output and add their bias. Only for matmuls the GEMM's store epilogue serves: the hand-written
    /// GEMM on CUDA C++ compiles (<see cref="NativeMmqEpilogueWeights"/>), the Slang integer form elsewhere (<see cref="MmqEpilogueWeights"/>,
    /// <see cref="MmqSlicedEpilogueSource"/>, #1746; member starts at multiples of its 64-column tiles, any elementwise operation). The member
    /// units stay in place.
    /// </summary>
    private void FindSlicedProductEpilogues(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        bool cuda = _compiler.CompilesCuda(_opt.Target);
        if (!cuda && !DiagnosticSwitches.MmqSlicedEpilogue)
        {
            return;
        }

        var unitOf = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units.Where(u => u.Fused is not null))
        {
            foreach (var node in unit.Fused!)
            {
                unitOf[node] = unit;
            }
        }

        var halves = units.Where(u => u.Halves is not null).Select(u => u.Halves!.Value.Group).ToHashSet();
        foreach (var head in units)
        {
            if (head is not { MatMulHead: { } matmul, Fused: { } g0, NormHead: null, NormTail: null, Dual: null, ConvHead: null, ExpertSum: null, Gathers: null, Absorbed: null }
                || head.SliceHead is not null || !(cuda ? NativeMmqEpilogueWeights(matmul) : MmqEpilogueWeights(matmul)))
            {
                continue;
            }

            var inG0 = new HashSet<Node>(g0) { matmul };
            var escaping = g0.Select(n => n.Output).Where(v => EscapesGroup(v, consumers, inG0)).ToList();
            if (escaping is not [var whole] || whole.Type != DataType.F32 || _segmentOutputs.Contains(whole) || !whole.Shape.Equals(matmul.Output.Shape)
                || whole.Shape.Rank < 2 || whole.Shape[whole.Shape.Rank - 1].IsSymbolic || !consumers.TryGetValue(whole, out var readers)
                || readers.Count is < 2 or > 3 || readers.Distinct().Count() != readers.Count || readers.Any(r => r.Op.Name != "Slice"))
            {
                continue;
            }

            int rank = whole.Shape.Rank;
            long width = whole.Shape[rank - 1].Fixed;
            var slices = readers.Select(r => (Node: r, Axis: NormAxis(r.Attributes.Get("axis", 0L), rank), Start: r.Attributes.Get("start", 0L),
                Length: r.Attributes.Get("length", 0L))).OrderBy(r => r.Start).ToList();
            // Members start at column tiles: the CUDA GEMM's 128 columns, the Slang integer form's 64 (#1746).
            long tile = cuda ? NativeMmqColumns : Math.Max(MmqColumns(64, integer: true), MmqColumns(128, integer: true));
            long end = 0;
            bool fits = true;
            foreach (var (_, axis, start, length) in slices)
            {
                fits &= axis == rank - 1 && start == end && length > 0 && start % tile == 0;
                end = start + length;
            }

            if (!fits || end != width)
            {
                continue;
            }

            var members = new List<(Node Slice, LoweringUnit Group)>();
            foreach (var (slice, _, _, length) in slices)
            {
                var part = slice.Output;
                if (_segmentOutputs.Contains(part) || !consumers.TryGetValue(part, out var partReaders) || partReaders.Count == 0
                    || !unitOf.TryGetValue(partReaders[0], out var unit) || partReaders.Any(r => !unit.Fused!.Contains(r))
                    || !IsPlainElementwiseUnit(unit) || unit.Gathers is not null || unit.Absorbed is not null || unit.SliceHead is not null
                    || halves.Contains(unit) || members.Any(m => m.Group == unit) || units.IndexOf(unit) < units.IndexOf(head)
                    || !SlicedMemberGroupFits(unit.Fused!, part, consumers, cuda))
                {
                    break;
                }

                members.Add((slice, unit));
            }

            if (members.Count != slices.Count)
            {
                continue;
            }

            head.SlicedEpilogues = members;
            foreach (var (_, unit) in members)
            {
                unit.SliceHead = head;
            }
        }
    }

    /// <summary>
    /// True when <paramref name="group"/> over column slice <paramref name="part"/> can be a member's store epilogue
    /// (<see cref="FindSlicedProductEpilogues"/>): operations of the GEMM's store, every node f32 of the slice's shape, the other inputs
    /// one-element constants, scalars, vectors over its columns or tensors of its shape, one value leaving the group. The operation
    /// list binds only the CUDA form (<paramref name="cuda"/>); the Slang form takes every elementwise expression.
    /// </summary>
    private bool SlicedMemberGroupFits(List<Node> group, Value part, Dictionary<Value, List<Node>> consumers, bool cuda)
    {
        var shape = part.Shape;
        var columns = shape[shape.Rank - 1];
        var inGroup = group.ToHashSet();
        var produced = group.Select(n => n.Output).ToHashSet();
        return group.All(n => (!cuda || s_nativeMmqEpilogueOps.Contains(n.Op.Name)) && n.Output.Shape.Equals(shape) && n.Output.Type == DataType.F32
                              && n.Inputs.All(i => i.Type == DataType.F32))
               && group.SelectMany(n => n.Inputs).Where(v => v != part && !produced.Contains(v))
                   .All(v => EpilogueLiteral(v) is not null || MatMulEpilogueArgKind(v, shape, columns) >= 0)
               && group.Select(n => n.Output).Count(v => EscapesGroup(v, consumers, inGroup)) == 1;
    }

    /// <summary>
    /// The store epilogue of a product sliced into column members (<see cref="LoweringUnit.SlicedEpilogues"/>, #1710) for the dense int8
    /// MMA GEMM's split-output form (<c>MQN_YSPLIT</c>): member i's function applies the product's own group <paramref name="epilogue"/> (over
    /// the product's column, the member's first column + n) and then the member's group (over the member's column n), and the GEMM stores
    /// its value to the member's output, and the f16 copies of the K / V members to theirs (<c>MQN_YSPLIT_H</c>, #2429, unless
    /// <c>SHARPLIGHT_NATIVE_MMQ_KV_F16=0</c>; the members' own launches convert). Null when a member's output is not a dense f32 tensor of the arena or a group does not fit (then
    /// the product's own epilogue applies alone, <see cref="NativeMmqEpilogueSource"/>).
    /// </summary>
    private NativeMmqEpilogueCode? NativeMmqSlicedEpilogueSource(MatMulPlan p, MatMulEpilogue epilogue, List<(Node Slice, LoweringUnit Group)> members)
    {
        var matmul = p.Node;
        if (members.Count is < 2 or > 3)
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
        var src = new StringBuilder();
        src.Append(NativeMmqEpilogueHelpers);
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MQN_YSPLIT {members.Count}");
        var calls = new List<string>();
        var columns = matmul.Inputs[1].Shape[0];
        for (int m = 0; m < members.Count; m++)
        {
            var (slice, unit) = members[m];
            long start = slice.Attributes.Get("start", 0L);
            long length = slice.Attributes.Get("length", 0L);
            if (m == 1)
            {
                src.AppendLine(CultureInfo.InvariantCulture, $"#define YSPLIT_O1 {start}");
            }
            else if (m == 2)
            {
                src.AppendLine(CultureInfo.InvariantCulture, $"#define YSPLIT_O2 {start}");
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
                    _ => $"p.e{index}[(unsigned long long)(t) * {rowWidth}ull + ({column})]",
                });
                return true;
            }

            var body = new StringBuilder();
            void Statements(List<Node> group, Shape shape, Dim cols, long rowWidth, string column, ref bool ok)
            {
                foreach (var node in group)
                {
                    foreach (var input in node.Inputs)
                    {
                        ok &= Operand(input, shape, cols, rowWidth, column);
                    }

                    if (!ok)
                    {
                        return;
                    }

                    var local = "v" + name.Count;
                    body.AppendLine(CultureInfo.InvariantCulture, $"    float {local} = {NativeMmqEpilogueExpression(node, name, scalars)};");
                    name[node.Output] = local;
                }
            }

            bool fits = true;
            Statements(epilogue.Group, matmul.Output.Shape, columns, p.N, $"(n) + {start}u", ref fits);
            if (!fits)
            {
                return null;
            }

            name[slice.Output] = name[epilogue.Output];
            Statements(unit.Fused!, slice.Output.Shape, slice.Output.Shape[slice.Output.Shape.Rank - 1], length, "(n)", ref fits);
            if (!fits)
            {
                return null;
            }

            // Every member function takes all of the scalars (the table is complete only after the last member).
            functions.AppendLine(CultureInfo.InvariantCulture, $"static __device__ __forceinline__ float sl_mqn_epi{m}(float m0{string.Concat(parameters.Select(a => ", " + a))}SL_MQN_SCALAR_PARAMS)");
            functions.AppendLine("{");
            functions.Append(body);
            functions.AppendLine(CultureInfo.InvariantCulture, $"    return {name[memberOutputs[m]]};");
            functions.AppendLine("}");
            calls.Add($"sl_mqn_epi{m}(m{string.Concat(reads.Select(r => ", " + r))}SL_MQN_SCALAR_READS)");
        }

        src.Append(functions.ToString().Replace("SL_MQN_SCALAR_PARAMS", scalars.Parameters, StringComparison.Ordinal));
        calls = [.. calls.Select(c => c.Replace("SL_MQN_SCALAR_READS", scalars.Reads, StringComparison.Ordinal))];
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MQN_EPI_SCALARS {scalars.Fields}");

        src.AppendLine(CultureInfo.InvariantCulture, $"#define MQN_EPI_FIELDS {string.Concat(args.Select((_, i) => $"const float* e{i}; "))}");
        string select = calls.Count == 2
            ? $"((member) == 0 ? {calls[0]} : {calls[1]})"
            : $"((member) == 0 ? {calls[0]} : (member) == 1 ? {calls[1]} : {calls[2]})";
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MQN_EPIS(member, m, n, t) {select}");
        List<Node> group = [.. epilogue.Group, .. members.SelectMany(mb => mb.Group.Fused!)];
        string label = $" fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]+{members.Count} slices fused[{string.Join(",", members[0].Group.Fused!.Select(g => g.Op.Name))}]";
        // The members attention reads as K / V get f16 copies the store writes too (#2429, as the Slang GEMM's MM_EPI_YSPLIT_H, #1940).
        KvHalfCopy?[] copies = DiagnosticSwitches.NativeMmqKvHalfCopy
            ? [.. memberOutputs.Select((value, m) => SlicedMemberKvHalfCopy(value, outputs[m], members[m].Group))]
            : new KvHalfCopy?[members.Count];
        var code = new NativeMmqEpilogueCode(src.ToString(), [.. args], scalars.Args, outputs[0], group, label, [.. outputs], [.. members.Select(mb => mb.Group)], copies);
        if (code.HalfMask != 0)
        {
            code = code with
            {
                Source = code.Source + string.Create(CultureInfo.InvariantCulture, $"#define MQN_YSPLIT_H {code.HalfMask}\n"),
                Label = label + " →f16 k/v",
            };
        }

        return code;
    }
}
