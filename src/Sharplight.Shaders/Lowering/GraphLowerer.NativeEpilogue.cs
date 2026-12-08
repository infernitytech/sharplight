using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Ops the generated store epilogue of the hand-written f16 GEMM (<c>H_EPI1</c>) can apply (those of its dual form).</summary>
    private static readonly HashSet<string> s_nativeEpilogueOps =
    [
        "Neg", "Exp", "Log", "Sqrt", "Rsqrt", "Sigmoid", "Silu", "Gelu", "GeluTanh", "Tanh", "Relu", "Square", "Recip",
        "Add", "Sub", "Mul", "Max", "Min", "Scale", "Cast", "Clip",
    ];

    /// <summary>
    /// The row counts at which weight matmul <paramref name="p"/> with the elementwise group <paramref name="epilogue"/> (folded by
    /// <see cref="FoldMatMulEpilogues"/>) runs on the hand-written f16 GEMM with the group in its store (<c>H_EPI1</c>, #1691), or null when
    /// none does: from <see cref="NativeBiasGemmMinRows"/> rows, as a bias row does (below, gemm_cm2's K split with the group in its reduction is
    /// faster: ViT-B/16 fp16 at 197 rows, RTX 4090), where <see cref="NativeEpilogueFaster"/> holds (#1706; per row count, so a symbolic row
    /// count — a dynamic-batch encoder's T·N, #1717 — chooses per binding; the other row counts take gemm_cm2 and the group's own launch).
    /// The matmul suits the library path, reaches those rows and is no member of a multi-output group, the group's
    /// ops have a CUDA form, it reads at most three other f32 tensors (scalars, rows over the outputs, rows of the output's shape), and
    /// its output is dense rows of the matmul's width. A lone bias row stays with <see cref="UseNativeBiasGemm"/>, whose row threshold
    /// was tuned against the split-K reduction (gpt-oss). Without this the group made the matmul leave the hand-written GEMM for
    /// gemm_cm2 (an f16 ViT's bias + GELU / bias + residual projections; before #1691 those were not folded and ran as their own launch).
    /// <c>SHARPLIGHT_NATIVE_GEMM_EPILOGUE=0</c> keeps such matmuls on the generated GEMMs.
    /// </summary>
    private Func<long, bool>? NativeEpilogueRows(MatMulPlan p, MatMulEpilogue? epilogue)
    {
        if (epilogue is null || !DiagnosticSwitches.NativeGemmEpilogue || !NativeGemmF16 || (p.SplitHalf && !p.SplitActivationsOnly)
            || !LibraryGemmUsable(p.W.Type, p.N, p.K, p.RowsPerLead, p.X.Shape[0]) || p.X.Shape[0] * p.RowsPerLead < NativeBiasGemmMinRows
            || _multiGemmOf.ContainsKey(p.Node)
            || epilogue.Group.Any(n => !s_nativeEpilogueOps.Contains(n.Op.Name)) || NativeEpilogueArgs(p.Node, epilogue) is not { } args
            || args.Count > MaxMatMulEpilogueArgs || args.Any(a => MatMulEpilogueArgKind(a, p.Node.Output.Shape, p.Node.Inputs[1].Shape[0]) < 0))
        {
            return null;
        }

        if (epilogue.Group is [{ Op.Name: "Add" } add] && add.Inputs[add.Inputs[0] == p.Node.Output ? 1 : 0] is { Shape.Rank: 1 } row
            && row.Shape[0].Equals(p.Node.Inputs[1].Shape[0]))
        {
            return null;
        }

        var output = epilogue.Output;
        if (_columnSlices.Contains(output) || (_concatSlices.TryGetValue(output, out var slice) && slice.Strides is not null)
            || _sharedConcatBuffers.ContainsKey(output) || (_refs.TryGetValue(output, out var existing) && !existing.IsDense))
        {
            return null;
        }

        int rowArgs = NativeEpilogueRowArgs(p, args);
        long minRows = NativeBiasGemmMinRows;
        var faster = new System.Collections.Concurrent.ConcurrentDictionary<long, bool>();
        Func<long, bool> served = rows => rows >= minRows && faster.GetOrAdd(rows, r => NativeEpilogueFaster(p, rowArgs, r));
        // Static rows: that row count must take it; a symbolic row count: some row count the launch's variants probe (NativeF16Variants:
        // every 64 rows from minRows and the bound).
        long maxRows = p.X.Shape[0] * p.RowsPerLead;
        bool any = served(maxRows);
        for (long r = minRows; !any && p.X.Symbol is not null && r < maxRows; r += 64)
        {
            any = served(r);
        }

        return any ? served : null;
    }

    /// <summary>Arguments of the group that are rows of the output's shape (read once per output, unlike scalars and rows over the outputs).</summary>
    private static int NativeEpilogueRowArgs(MatMulPlan p, List<Value> args)
        => args.Count(a => MatMulEpilogueArgKind(a, p.Node.Output.Shape, p.Node.Inputs[1].Shape[0]) == 2);

    /// <summary>
    /// True when the hand-written f16 GEMM with the group in its store is estimated no slower than gemm_cm2 (128 x 128 tiles, unsplit) and the
    /// group's own launch for a product of <paramref name="rows"/> rows (#1706), in <see cref="NativeF16Estimate"/>'s K steps: gemm_cm2's tiles at
    /// <see cref="Cm2WaveSpeed"/>, the group's launch reading the product and its <paramref name="rowArgs"/> rows and writing its output (4 bytes
    /// each per output) at the stores' bandwidth (<see cref="NativeF16StoreStepsPerByte"/> per SM). The hand-written GEMM's tiles are
    /// not hidden behind each other's stores, so where its waves fill badly and the group is cheap gemm_cm2 wins: ViT-B/16 fp16 at 6,304
    /// rows, [768→768] and [3072→768] with bias + residual 159 / 331 µs vs 71 + 32 / 261 + 32 µs; with the GELU of the 4x wider products the
    /// group's launch costs more than the hand-written GEMM loses (DINOv2-L [1024→4096] at 2,056 rows 147.5 vs 128 + 22.5 µs; RTX 4090,
    /// benchmarks/1706.md). Evaluated per row count (<paramref name="rows"/>; a symbolic row count's bindings each, #1717). Only without tensor
    /// copies (<see cref="NativeF16WaveCost"/>, where it was fitted; otherwise, and with <c>SHARPLIGHT_NATIVE_EPILOGUE_CHOICE=0</c>, true).
    /// </summary>
    private bool NativeEpilogueFaster(MatMulPlan p, int rowArgs, long rows)
    {
        if (!DiagnosticSwitches.NativeEpilogueChoice || !NativeF16WaveCost)
        {
            return true;
        }

        long sms = Math.Max(1, _opt.ComputeUnits);
        double native = NativeF16Estimate(rows, p.N, p.K, false, null, p.K / 64, 4 + 4 * rowArgs).Cost;
        long columnTiles = Grid.Div(p.N, Cm2Tile);
        double cm2 = PartialTileWaves(rows / Cm2Tile * columnTiles, rows % Cm2Tile == 0 ? 0 : columnTiles, s_nativeF16PartialCost[1], sms)
                     * (p.K / 64.0) * Cm2Tile * Cm2Tile / NativeF16BaseTile / Cm2WaveSpeed
                     + (double)rows * p.N * (8 + 4 * rowArgs) * NativeF16StoreStepsPerByte / sms;
        return native <= cm2;
    }

    /// <summary>Tile of gemm_cm2 at the row counts of <see cref="NativeEpilogueFaster"/> (128 x 128).</summary>
    private const long Cm2Tile = 128;

    /// <summary>
    /// Speed per output and K step of gemm_cm2's 128 x 128 tiles relative to the hand-written f16 GEMM's 128 x 256 ones without tensor copies
    /// (<see cref="NativeF16WaveSpeed"/>): RTX 4090, the fp16 ViT-B/16 and DINOv2-L products at 1,576-8,224 rows unsplit, 1.8 µs per K step of
    /// a wave of 128 x 128 tiles against 4.0 µs of 128 x 256 ones (benchmarks/1706.md).
    /// </summary>
    private const double Cm2WaveSpeed = 1.1;

    /// <summary>The tensors (besides the product) the group reads, in the order of its nodes' inputs.</summary>
    private static List<Value>? NativeEpilogueArgs(Node matmul, MatMulEpilogue epilogue)
    {
        var inGroup = epilogue.Group.Select(n => n.Output).ToHashSet();
        var args = epilogue.Group.SelectMany(n => n.Inputs).Where(v => v != matmul.Output && !inGroup.Contains(v)).Distinct().ToList();
        return args.Any(a => a.Type != DataType.F32) ? null : args;
    }

    /// <summary>
    /// The hand-written f16 GEMM of <paramref name="p"/> with <paramref name="epilogue"/> in its store at the row counts <paramref name="servedRows"/>
    /// holds for (<see cref="NativeEpilogueRows"/>): the group's CUDA form <c>sl_epi1(v, t, n, e0, ...)</c> as <c>H_EPI1</c>, the rows' range
    /// scales undone before it. Returns the bindings its variants serve (the launches of the other row counts run where it does not).
    /// </summary>
    private Func<Bindings, bool> EmitNativeEpilogueGemm(MatMulPlan p, TensorRef x, MatMulEpilogue epilogue, string label, Func<long, bool> servedRows)
    {
        var args = NativeEpilogueArgs(p.Node, epilogue)!;
        var refs = args.Select(a => AsDenseF32(Ref(a), "matmul-epilogue")).ToArray();
        var kinds = args.Select(a => MatMulEpilogueArgKind(a, p.Node.Output.Shape, p.Node.Inputs[1].Shape[0])).ToArray();
        var y = Produce(epilogue.Output);
        string source = NativeEpilogueSource(p.Node, epilogue.Group, epilogue.Output, p.N, args, kinds, new Dictionary<Value, string>());
        long? ranges = _rangeScales.TryGetValue(x, out long xrs) ? xrs : null;
        var inv = CultureInfo.InvariantCulture;
        var extra = new Dictionary<string, string> { ["H_EPI_ARGS"] = args.Count.ToString(inv) };
        var variants = new List<KernelVariant>();
        string fused = $"{label} native fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]";
        Node[] nodes = [p.Node, .. epilogue.Group];
        int storeBytes = 4 + 4 * kinds.Count(kind => kind == 2);
        var half = EpilogueHalfCopy(epilogue.Output, y, servedRows);
        if (half is null)
        {
            EmitNativeF16(fused, nodes,
                sk =>
                {
                    var forms = NativeF16Variants(p.N, p.K, p.X.Shape[0], null, b => p.RowCount(b), NativeBiasGemmMinRows, rangeScales: ranges, extra: extra,
                        streamK: sk, epilogueSource: source, storeBytes: storeBytes, servedRows: servedRows);
                    variants.AddRange(forms);
                    return forms;
                },
                [Pointer(x), Pointer(p.W), Pointer(y), .. refs.Select(r => Pointer(r)), TokenArg(p.X)],
                [x, p.W, .. refs], [y]);
            return b => variants.Any(v => v.When(b));
        }

        // #1708: the store also writes the f16 copy the next f16 GEMM reads (H_EPI_F16), and from the row count from which every reader takes
        // it (decided once every launch is lowered) leaves out the f32 rows except the values the range fixup reads (H_EPI_F16 2).
        var flags = _rangeScales.ContainsKey(half) ? RangeFlags(p.X.Shape[0] * p.RowsPerLead) : null;
        long skipFrom = long.MaxValue;
        _deferredCopyChecks.Add(() => skipFrom = ReadersUseCopyFrom(epilogue.Output, NativeBiasGemmMinRows));
        KernelVariant[] Forms(bool? sk, int mode)
        {
            var macros = new Dictionary<string, string>(extra) { ["H_EPI_F16"] = mode.ToString(inv) };
            if (flags is not null)
            {
                macros["H_EPI_F16_RANGE"] = "1";
            }

            var forms = NativeF16Variants(p.N, p.K, p.X.Shape[0], null, b => p.RowCount(b), NativeBiasGemmMinRows, rangeScales: ranges, extra: macros,
                streamK: sk, epilogueSource: source, storeBytes: storeBytes, servedRows: servedRows);
            return Unless(forms, mode == 2 ? b => p.RowCount(b) >= skipFrom : b => p.RowCount(b) < skipFrom);
        }

        EmitNativeF16(fused + " f16 copy", nodes,
            sk =>
            {
                KernelVariant[] forms = [.. Forms(sk, 1), .. Forms(sk, 2)];
                variants.AddRange(forms);
                return forms;
            },
            [Pointer(x), Pointer(p.W), Pointer(y), .. refs.Select(r => Pointer(r)), Pointer(half), .. flags is null ? Array.Empty<KernelArg>() : [Pointer(flags)], TokenArg(p.X)],
            [x, p.W, .. refs], flags is null ? [y, half] : [y, half, flags]);
        Func<Bindings, bool> served = b => variants.Any(v => v.When(b));
        if (flags is not null)
        {
            EmitRangeFixup(fused, nodes, y, half, flags, p.N, b => p.RowCount(b), TokenArg(p.X), served, fromHalf: true);
        }

        return served;
    }

    /// <summary>
    /// The CUDA form of an elementwise group over matmul <paramref name="matmul"/>'s product for the hand-written f16 GEMM's store
    /// (<c>H_EPI1</c>, gemm_f16_native.cu): <c>sl_epi1(m0, t, n, e0, ...)</c> reading <paramref name="args"/> (access kinds
    /// <paramref name="kinds"/>: scalar, row over the <paramref name="n"/> outputs, rows of the output's shape) as <c>e0</c> .. and the
    /// one-element constants of <paramref name="literals"/> as exact literals, and the <c>H_EPI1</c> macro calling it. <paramref name="rowStrides"/>
    /// (per argument, 0: dense) reads rows of the output's shape at that row stride (#2101: a column slice of a wider tensor).
    /// </summary>
    private static string NativeEpilogueSource(Node matmul, IReadOnlyList<Node> group, Value output, long n, IReadOnlyList<Value> args,
        IReadOnlyList<int> kinds, IReadOnlyDictionary<Value, string> literals, IReadOnlyList<long>? rowStrides = null)
    {
        var name = new Dictionary<Value, string>(literals) { [matmul.Output] = "m0" };
        var inv = CultureInfo.InvariantCulture;
        var src = new StringBuilder();
        src.AppendLine("static __device__ __forceinline__ float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }");
        src.AppendLine("static __device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }");
        if (literals.Count > 0)
        {
            src.AppendLine("#define asfloat(bits) __uint_as_float(bits)");
        }

        var parameters = string.Concat(Enumerable.Range(0, args.Count).Select(i => $", const float* e{i}"));
        src.AppendLine(inv, $"static __device__ __forceinline__ float sl_epi1(float m0, unsigned int t, unsigned int n{parameters})");
        src.AppendLine("{");
        src.AppendLine(inv, $"    const unsigned int c = n < {n}u ? n : {n - 1}u;");
        for (int i = 0; i < args.Count; i++)
        {
            string at = kinds[i] switch
            {
                0 => "0",
                1 => "c",
                _ => $"(unsigned long long)t * {(rowStrides is { } strides && strides[i] > 0 ? strides[i] : n)}ull + c",
            };
            src.AppendLine(inv, $"    const float a{i} = e{i}[{at}];");
            name[args[i]] = "a" + i;
        }

        foreach (var node in group)
        {
            var local = "v" + name.Count;
            src.AppendLine(inv, $"    const float {local} = {CudaExpression(OpExpr(node, [.. node.Inputs.Select(i => name[i])]))};");
            name[node.Output] = local;
        }

        src.AppendLine(inv, $"    return {name[output]};");
        src.AppendLine("}");
        var pointers = string.Concat(Enumerable.Range(0, args.Count).Select(i => $", p.e{i}"));
        src.AppendLine(inv, $"#define H_EPI1(v, t, n) sl_epi1(v, t, n{pointers})");
        return src.ToString();
    }

    /// <summary>
    /// The CUDA form (<see cref="NativeEpilogueSource(Node, IReadOnlyList{Node}, Value, long, IReadOnlyList{Value}, IReadOnlyList{int}, IReadOnlyDictionary{Value, string}, IReadOnlyList{long})"/>) of the generated store epilogue <paramref name="code"/> of matmul
    /// <paramref name="matmul"/> with <paramref name="n"/> outputs, its tensor arguments those of <paramref name="code"/> in order (one-element
    /// constants as literals, as <see cref="MatMulEpilogueSource"/> has them; <paramref name="rowStrides"/> as in the other overload), or null when an op
    /// of its group has no CUDA form.
    /// </summary>
    private static string? NativeEpilogueSource(Node matmul, MatMulEpilogueCode code, long n, IReadOnlyList<long>? rowStrides = null)
    {
        if (code.Group.Any(g => !s_nativeEpilogueOps.Contains(g.Op.Name)) || code.Kinds.Any(k => k < 0 || k > 2))
        {
            return null;
        }

        var inGroup = code.Group.Select(g => g.Output).ToHashSet();
        var literals = new Dictionary<Value, string>();
        var args = new List<Value>();
        foreach (var v in code.Group.SelectMany(g => g.Inputs).Where(v => v != matmul.Output && !inGroup.Contains(v)).Distinct())
        {
            if (EpilogueLiteral(v) is { } literal)
            {
                literals[v] = literal;
            }
            else
            {
                args.Add(v);
            }
        }

        return args.Count == code.Args.Length ? NativeEpilogueSource(matmul, code.Group, code.OutputValue, n, args, code.Kinds, literals, rowStrides) : null;
    }

    /// <summary>
    /// The f16 copy of <paramref name="output"/> (the group's dense f32 rows <paramref name="y"/>) that the hand-written f16 GEMM's
    /// <c>H_EPI1</c> store writes at the row counts <paramref name="servedRows"/> holds for (#1708): where every reader of the output is an f16
    /// tensor-core GEMM at every row count (<see cref="PrefillCopyCode(Value, long)"/>; an encoder's down projection reading the up projection's
    /// bias + GELU). Null when it does not apply (<c>SHARPLIGHT_EPILOGUE_HALF_COPY=0</c>).
    /// </summary>
    private TensorRef? EpilogueHalfCopy(Value output, TensorRef y, Func<long, bool> servedRows)
    {
        long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
        if (!DiagnosticSwitches.EpilogueHalfCopy || !DiagnosticSwitches.NormHalfCopy || k % 4 != 0
            || PrefillCopyCode(output, k) is not { Code: ActivationCode.F16, MaxRows: long.MaxValue })
        {
            return null;
        }

        return ProducerHalfCopy(output, y, servedRows);
    }
}
