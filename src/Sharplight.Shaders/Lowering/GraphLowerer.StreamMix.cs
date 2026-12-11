using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The stream mix of gated hyper-connections over a matmul epilogue unit's output (<see cref="LoweringUnit.StreamMix"/>, #2819): the
/// <paramref name="Streams"/> Slice nodes cutting the product's group output [T, Streams·Width] into the streams' column blocks
/// (<paramref name="GateSlices"/>, stream order), and the plain elementwise group <paramref name="Group"/> of output [T, Width] that reads
/// them (Σ_s gate_s · xn_s / Streams in <c>HyperConnections.Mix</c>).
/// </summary>
internal sealed record StreamMixPlan(LoweringUnit Group, int Streams, long Width, Node[] GateSlices);

internal sealed partial class GraphLowerer
{
    /// <summary>The stream-mix groups (<see cref="StreamMixPlan.Group"/>) and the bindings whose mix the hand-written f16 GEMM's store wrote.</summary>
    private readonly Dictionary<LoweringUnit, Func<Bindings, bool>> _streamMixServed = [];

    /// <summary>
    /// Marks the matmul epilogue units (<see cref="LoweringUnit.MatMulHead"/> over f16 / bf16 weights, CUDA C++ compiles) whose group output
    /// [T, S·H] is read only by S Slice nodes along its last axis, one per column block of H (S of 2, 4 or 8), each read only by one plain
    /// elementwise group of output [T, H] whose other inputs are the same column blocks of f32 tensors of the product's shape (the
    /// hyper-connection streams xn), scalars, vectors over its H columns or tensors of its shape (<see cref="LoweringUnit.StreamMix"/>, #2819):
    /// the mix of <c>HyperConnections.Mix</c>, mixed[t, h] = Σ_s sigmoid(up(low))[t, s·H + h] · xn[t, s·H + h] / S. The hand-written f16
    /// GEMM then computes the S products of a column h in one thread and stores the group's [T, H] output (<c>H_MIX</c>), instead of writing
    /// the [T, S·H] gate that the group's launch read back. The group unit stays in place for the other row counts.
    /// </summary>
    private void FindStreamMixes(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        if (!DiagnosticSwitches.NativeStreamMix || !NativeGemmF16)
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

        var index = new Dictionary<LoweringUnit, int>();
        for (int i = 0; i < units.Count; i++)
        {
            index[units[i]] = i;
        }

        var claimed = units.Where(u => u.StreamMix is not null).Select(u => u.StreamMix!.Group).ToHashSet();
        var halves = units.Where(u => u.Halves is not null).Select(u => u.Halves!.Value.Group).ToHashSet();
        foreach (var head in units)
        {
            if (head is not { MatMulHead: { } matmul, Fused: { } g0, NormHead: null, NormTail: null, Dual: null, ConvHead: null, ExpertSum: null, Gathers: null, Absorbed: null }
                || head.SlicedEpilogues is not null || head.SliceHead is not null || head.StreamMix is not null
                || matmul.Inputs[1] is not { Kind: ValueKind.Weight or ValueKind.Constant, Shape.Rank: 2 } w || (w.Type != DataType.F16 && w.Type != DataType.BF16)
                || w.Shape[0].IsSymbolic || w.Shape[1].IsSymbolic || g0.Any(n => !s_nativeEpilogueOps.Contains(n.Op.Name)))
            {
                continue;
            }

            var inG0 = new HashSet<Node>(g0) { matmul };
            var escaping = g0.Select(n => n.Output).Where(v => EscapesGroup(v, consumers, inG0)).ToList();
            if (escaping is not [var gate] || gate.Type != DataType.F32 || _segmentOutputs.Contains(gate) || !gate.Shape.Equals(matmul.Output.Shape)
                || gate.Shape.Rank != 2 || gate.Shape[1].IsSymbolic || !consumers.TryGetValue(gate, out var readers)
                || readers.Count is not (2 or 4 or 8) || readers.Distinct().Count() != readers.Count || readers.Any(r => r.Op.Name != "Slice"))
            {
                continue;
            }

            int streams = readers.Count;
            long total = gate.Shape[1].Fixed;
            long width = total / streams;
            if (width * streams != total || width % 8 != 0
                || g0.SelectMany(n => n.Inputs).Where(v => v != matmul.Output && !inG0.Contains(v.Producer!) && EpilogueLiteral(v) is null)
                    .Any(v => MatMulEpilogueArgKind(v, gate.Shape, total) < 0))
            {
                continue;
            }

            var slices = new Node[streams];
            foreach (var slice in readers)
            {
                if (StreamSlice(slice, total, width) is { } s && slices[s] is null)
                {
                    slices[s] = slice;
                }
            }

            if (slices.Any(s => s is null) || slices.Any(s => _segmentOutputs.Contains(s.Output) || !consumers.TryGetValue(s.Output, out var r) || r.Count == 0)
                || !unitOf.TryGetValue(consumers[slices[0].Output][0], out var group) || claimed.Contains(group) || halves.Contains(group)
                || slices.Any(s => consumers[s.Output].Any(r => !group.Fused!.Contains(r)))
                || !IsPlainElementwiseUnit(group) || group.Gathers is not null || group.Absorbed is not null || group.SliceHead is not null
                || group.PoolHead is not null || index[group] < index[head] || !StreamMixGroupFits(group, slices, gate, width, consumers))
            {
                continue;
            }

            head.StreamMix = new StreamMixPlan(group, streams, width, slices);
            claimed.Add(group);
        }
    }

    /// <summary>The stream of a Slice node cutting column block s (of <paramref name="width"/>) out of rows of <paramref name="total"/> values, else null.</summary>
    private static int? StreamSlice(Node slice, long total, long width)
    {
        var input = slice.Inputs[0];
        if (slice.Op.Name != "Slice" || input.Shape.Rank != 2 || input.Shape[1].IsSymbolic || input.Shape[1].Fixed != total
            || NormAxis(slice.Attributes.Get("axis", 0L), 2) != 1 || slice.Attributes.Get("length", 0L) != width)
        {
            return null;
        }

        long start = slice.Attributes.Get("start", 0L);
        return start >= 0 && start % width == 0 && start / width < total / width ? (int)(start / width) : null;
    }

    /// <summary>
    /// True when the stream-mix <paramref name="group"/> over the stream slices <paramref name="slices"/> of <paramref name="gate"/> can be the
    /// hand-written f16 GEMM's <c>H_MIX</c> store (<see cref="FindStreamMixes"/>): operations of its store, every node f32 of the output's shape
    /// [T, <paramref name="width"/>], one value leaving the group, the other inputs one-element constants, scalars, vectors over its columns,
    /// tensors of its shape or stream slices of f32 tensors of the gate's shape, at most three tensors in all.
    /// </summary>
    private bool StreamMixGroupFits(LoweringUnit group, Node[] slices, Value gate, long width, Dictionary<Value, List<Node>> consumers)
    {
        var nodes = group.Fused!;
        var inGroup = nodes.ToHashSet();
        var produced = nodes.Select(n => n.Output).ToHashSet();
        var escaping = nodes.Select(n => n.Output).Where(v => EscapesGroup(v, consumers, inGroup)).ToList();
        if (escaping is not [var output] || output.Shape.Rank != 2 || !output.Shape[0].Equals(gate.Shape[0]) || output.Shape[1] is not { IsSymbolic: false } h
            || h.Fixed != width || nodes.Any(n => !s_nativeEpilogueOps.Contains(n.Op.Name) || !n.Output.Shape.Equals(output.Shape)
                                                  || n.Output.Type != DataType.F32 || n.Inputs.Any(i => i.Type != DataType.F32)))
        {
            return false;
        }

        var gateParts = slices.Select(s => s.Output).ToHashSet();
        var tensors = new HashSet<Value>();
        long total = gate.Shape[1].Fixed;
        foreach (var v in nodes.SelectMany(n => n.Inputs).Where(v => !produced.Contains(v) && !gateParts.Contains(v)).Distinct())
        {
            if (EpilogueLiteral(v) is not null)
            {
                continue;
            }

            if (v.Producer is { Op.Name: "Slice" } slice && StreamSlice(slice, total, width) is not null && slice.Inputs[0].Type == DataType.F32
                && slice.Inputs[0].Shape.Equals(gate.Shape))
            {
                tensors.Add(slice.Inputs[0]);
                continue;
            }

            if (MatMulEpilogueArgKind(v, output.Shape, output.Shape[1]) < 0)
            {
                return false;
            }

            tensors.Add(v);
        }

        return tensors.Count <= MaxMatMulEpilogueArgs;
    }

    /// <summary>
    /// The hand-written f16 GEMM of the gate product <paramref name="matmul"/> with its group <paramref name="epilogue"/> and the stream mix
    /// <paramref name="mix"/> in its store (<c>H_MIX</c>, #2819), for the row counts from <see cref="LibraryGemmMinRows"/>
    /// (<c>SHARPLIGHT_NATIVE_STREAM_MIX_MIN_ROWS</c>): it reads the f16 copy of the product's activations the product's own launches read
    /// and writes the mix group's output. Returns the bindings it serves (the product, its group and the mix group run for the others), or
    /// null when it does not apply (no launch emitted).
    /// </summary>
    private Func<Bindings, bool>? EmitStreamMixGemm(Node matmul, MatMulEpilogue epilogue, StreamMixPlan mix)
    {
        if (_multiGemmOf.ContainsKey(matmul) || _opt.Compile.BatchInvariant || BatchInvariantMatMul(matmul) || mix.Group.FusedOutputs is not [var output]
            || _columnSlices.Contains(output) || _concatSlices.ContainsKey(output) || _sharedConcatBuffers.ContainsKey(output)
            || (_refs.TryGetValue(output, out var existing) && !existing.IsDense))
        {
            return null;
        }

        var plan = PlanMatMul(matmul, Ref(matmul.Inputs[0]), Ref(matmul.Inputs[1]), batchInvariant: false);
        long rowsMax = plan.X.Shape[0] * plan.RowsPerLead;
        long minRows = Math.Max(DiagnosticSwitches.NativeStreamMixMinRows ?? LibraryGemmMinRows, NativeGemmMinRows);
        if (plan.BatchInvariant || (plan.SplitHalf && !plan.SplitActivationsOnly) || plan.RowsPerLead != 1 || plan.N != mix.Streams * mix.Width
            || !LibraryGemmUsable(plan.W.Type, plan.N, plan.K, plan.RowsPerLead, plan.X.Shape[0]) || rowsMax < minRows || !RowsReach(plan, minRows, rowsMax)
            || (QuantizedActivationsAllowed(matmul) && UseMmq(plan.W.Type, plan.N, plan.K)))
        {
            return null;
        }

        // The operands' tensors: dense f32 rows (the streams' of the gate's width, the others of the kinds MatMulEpilogueArgKind reads).
        var args = new List<Value>();
        foreach (var v in StreamMixTensors(matmul, epilogue, mix))
        {
            var r = Ref(v);
            // Read in pairs of 8 bytes (StreamMixSource).
            if (r.Type != DataType.F32 || !r.IsDense || r.ByteOffset % 8 != 0)
            {
                return null;
            }

            args.Add(v);
        }

        // The kernel's parameters e0 .. e2 (H_EPI_ARGS).
        if (args.Count > MaxMatMulEpilogueArgs)
        {
            return null;
        }

        var y = Produce(output);
        if (!y.IsDense || y.Type != DataType.F32)
        {
            return null;
        }

        // The f16 activations the product's own launches read (LowerMatMul: the same plan, the same condition), so one copy serves both.
        bool intDot = UseIntDotMatvec(matmul, plan.W.Type, plan.K);
        bool skinny = UseSkinnyGemm(plan) && WideFewRowMmaRows(plan) == MatvecMaxRows;
        var half = SharedHalfActivations(plan, intDot, skinny && !intDot, true, null);
        var x = LibraryActivations(plan, half);
        long? ranges = _rangeScales.TryGetValue(x, out long xrs) ? xrs : null;
        var (source, streamReads) = StreamMixSource(matmul, epilogue, mix, args, output);
        var inv = CultureInfo.InvariantCulture;
        var extra = new Dictionary<string, string> { ["H_MIX"] = mix.Streams.ToString(inv), ["H_EPI_ARGS"] = args.Count.ToString(inv) };
        // Per output: the f32 store and the operands' reads (each stream's value of a stream operand).
        int storeBytes = 4 + 4 * streamReads;
        var variants = new List<KernelVariant>();
        Node[] nodes = [matmul, .. epilogue.Group, .. mix.GateSlices, .. mix.Group.Fused!];
        string label = $"{MatMulLabel(plan)} native fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]+{mix.Streams} streams fused[{string.Join(",", mix.Group.Fused!.Select(g => g.Op.Name))}]";
        var refs = args.Select(a => Ref(a)).ToArray();
        EmitNativeF16(label, nodes,
            sk =>
            {
                // SHARPLIGHT_NATIVE_STREAM_MIX_CONFIG: one tile configuration for the mix (else the estimate's per row count).
                var forms = NativeF16Variants(mix.Width, plan.K, plan.X.Shape[0], null, b => plan.RowCount(b), minRows, rangeScales: ranges, extra: extra,
                    allowed: DiagnosticSwitches.NativeStreamMixConfig is { } only ? c => c == only : null, streamK: sk, weightRows: [plan.N],
                    epilogueSource: source, storeBytes: storeBytes, mix: mix.Streams);
                variants.AddRange(forms);
                return forms;
            },
            [Pointer(x), Pointer(plan.W), Pointer(y), .. refs.Select(r => Pointer(r)), TokenArg(plan.X)],
            [x, plan.W, .. refs], [y]);
        return variants.Count == 0 ? null : b => variants.Any(v => v.When(b));
    }

    /// <summary>
    /// The tensors the <c>H_MIX</c> store reads besides the product, in the order of its parameters <c>e0</c> ..: the product group's
    /// arguments, then the mix group's (a stream slice's whole tensor once).
    /// </summary>
    private static List<Value> StreamMixTensors(Node matmul, MatMulEpilogue epilogue, StreamMixPlan mix)
    {
        var result = new List<Value>();
        var producedG0 = epilogue.Group.Select(n => n.Output).ToHashSet();
        foreach (var v in epilogue.Group.SelectMany(n => n.Inputs).Where(v => v != matmul.Output && !producedG0.Contains(v) && EpilogueLiteral(v) is null))
        {
            if (!result.Contains(v))
            {
                result.Add(v);
            }
        }

        long total = mix.Streams * mix.Width;
        var produced = mix.Group.Fused!.Select(n => n.Output).ToHashSet();
        var gateParts = mix.GateSlices.Select(s => s.Output).ToHashSet();
        foreach (var v in mix.Group.Fused!.SelectMany(n => n.Inputs).Where(v => !produced.Contains(v) && !gateParts.Contains(v) && EpilogueLiteral(v) is null))
        {
            var tensor = v.Producer is { Op.Name: "Slice" } slice && StreamSlice(slice, total, mix.Width) is not null ? slice.Inputs[0] : v;
            if (!result.Contains(tensor))
            {
                result.Add(tensor);
            }
        }

        return result;
    }

    /// <summary>
    /// The CUDA source of the <c>H_MIX</c> store (gemm_f16_native.cu): <c>sl_mix(m0, m1, t, n, e0, ...)</c> computes, for the output columns
    /// n and n + 1 of row t (n even: a thread's column pair), the product group <paramref name="epilogue"/> on each stream's products
    /// m0[s], m1[s] (columns s·H + n, s·H + n + 1 of the product), the gate slices' values, and the mix group over them, reading the stream
    /// slices of <paramref name="args"/> at columns s·H + n of their rows and the other arguments as a matmul epilogue does, each pair of a
    /// tensor's adjacent values as one 8-byte load issued before the arithmetic; and the <c>H_MIX_EPI2</c> macro calling it. StreamReads:
    /// values read per output from tensors of rows (for the store estimate).
    /// </summary>
    private static (string Source, int StreamReads) StreamMixSource(Node matmul, MatMulEpilogue epilogue, StreamMixPlan mix, List<Value> args, Value output)
    {
        var inv = CultureInfo.InvariantCulture;
        long width = mix.Width;
        long total = mix.Streams * width;
        var loads = new StringBuilder();
        var body = new StringBuilder();
        var loaded = new Dictionary<string, string>();
        int locals = 0;
        int reads = 0;

        // One load per tensor, kind and column (a float2 of the pair; kind 0 one scalar), shared by both columns' arithmetic.
        string Read(Value v, int kind, string column, long rowWidth, string half)
        {
            int i = args.IndexOf(v);
            string at = kind switch
            {
                0 => $"e{i}[0]",
                1 => $"*(const float2*)(e{i} + {column})",
                _ => $"*(const float2*)(e{i} + (unsigned long long)t * {rowWidth}ull + {column})",
            };
            if (!loaded.TryGetValue(at, out var name))
            {
                name = "r" + loaded.Count;
                loaded[at] = name;
                loads.AppendLine(inv, $"    const {(kind == 0 ? "float" : "float2")} {name} = {at};");
                reads += kind == 2 ? 1 : 0;
            }

            return kind == 0 ? name : $"{name}.{half}";
        }

        string Local(string expression)
        {
            string name = "v" + locals++;
            body.AppendLine(inv, $"    const float {name} = {expression};");
            return name;
        }

        string Column(string half)
        {
            var names = new Dictionary<Value, string>();
            for (int s = 0; s < mix.Streams; s++)
            {
                // The product's group on stream s's product (its column s·H + n of the product's rows).
                string column = $"{s * width}u + c";
                var local = new Dictionary<Value, string> { [matmul.Output] = $"m{(half == "x" ? 0 : 1)}[{s}]" };
                foreach (var node in epilogue.Group)
                {
                    foreach (var input in node.Inputs.Where(i => !local.ContainsKey(i)))
                    {
                        local[input] = EpilogueLiteral(input) ?? Read(input, MatMulEpilogueArgKind(input, matmul.Output.Shape, total), column, total, half);
                    }

                    local[node.Output] = Local(CudaExpression(OpExpr(node, [.. node.Inputs.Select(i => local[i])])));
                }

                names[mix.GateSlices[s].Output] = local[epilogue.Output];
            }

            foreach (var node in mix.Group.Fused!)
            {
                foreach (var input in node.Inputs.Where(i => !names.ContainsKey(i)))
                {
                    if (EpilogueLiteral(input) is { } literal)
                    {
                        names[input] = literal;
                    }
                    else if (input.Producer is { Op.Name: "Slice" } slice && StreamSlice(slice, total, width) is { } s)
                    {
                        names[input] = Read(slice.Inputs[0], 2, $"{s * width}u + c", total, half);
                    }
                    else
                    {
                        names[input] = Read(input, MatMulEpilogueArgKind(input, output.Shape, output.Shape[1]), "c", width, half);
                    }
                }

                names[node.Output] = Local(CudaExpression(OpExpr(node, [.. node.Inputs.Select(i => names[i])])));
            }

            return names[output];
        }

        string x = Column("x");
        string y = Column("y");
        var src = new StringBuilder();
        src.AppendLine("static __device__ __forceinline__ float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }");
        src.AppendLine("static __device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }");
        src.AppendLine("#define asfloat(bits) __uint_as_float(bits)");
        var parameters = string.Concat(Enumerable.Range(0, args.Count).Select(i => $", const float* e{i}"));
        src.AppendLine(inv, $"static __device__ __forceinline__ float2 sl_mix(const float* m0, const float* m1, unsigned int t, unsigned int n{parameters})");
        src.AppendLine("{");
        // The pair's first column (even; a pair past the outputs reads the last one, its values are not stored).
        src.AppendLine(inv, $"    const unsigned int c = n + 1u < {width}u ? n : {width - 2}u;");
        src.Append(loads);
        src.Append(body);
        src.AppendLine(inv, $"    return make_float2({x}, {y});");
        src.AppendLine("}");
        var pointers = string.Concat(Enumerable.Range(0, args.Count).Select(i => $", p.e{i}"));
        src.AppendLine(inv, $"#define H_MIX_EPI2(m0, m1, t, n) sl_mix(m0, m1, t, n{pointers})");
        return (src.ToString(), reads);
    }
}
