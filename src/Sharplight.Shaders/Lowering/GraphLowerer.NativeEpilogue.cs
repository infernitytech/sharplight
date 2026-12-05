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
    /// True when weight matmul <paramref name="p"/> with the elementwise group <paramref name="epilogue"/> (folded by
    /// <see cref="FoldMatMulEpilogues"/>) runs on the hand-written f16 GEMM with the group in its store (<c>H_EPI1</c>, #1691) from
    /// <see cref="NativeBiasGemmMinRows"/> rows, as a bias row does (below, gemm_cm2's K split with the group in its reduction is faster:
    /// ViT-B/16 fp16 at 197 rows, RTX 4090): the matmul suits the library path, reaches those rows and is no member of a multi-output group, the group's
    /// ops have a CUDA form, it reads at most three other f32 tensors (scalars, rows over the outputs, rows of the output's shape), and
    /// its output is dense rows of the matmul's width. A lone bias row stays with <see cref="UseNativeBiasGemm"/>, whose row threshold
    /// was tuned against the split-K reduction (gpt-oss). Without this the group made the matmul leave the hand-written GEMM for
    /// gemm_cm2 (an f16 ViT's bias + GELU / bias + residual projections; before #1691 those were not folded and ran as their own launch).
    /// <c>SHARPLIGHT_NATIVE_GEMM_EPILOGUE=0</c> keeps such matmuls on the generated GEMMs.
    /// </summary>
    private bool UseNativeEpilogueGemm(MatMulPlan p, MatMulEpilogue? epilogue)
    {
        if (epilogue is null || !DiagnosticSwitches.NativeGemmEpilogue || !NativeGemmF16 || (p.SplitHalf && !p.SplitActivationsOnly)
            || !LibraryGemmUsable(p.W.Type, p.N, p.K, p.RowsPerLead, p.X.Shape[0]) || p.X.Shape[0] * p.RowsPerLead < NativeBiasGemmMinRows
            || _multiGemmOf.ContainsKey(p.Node)
            || epilogue.Group.Any(n => !s_nativeEpilogueOps.Contains(n.Op.Name)) || NativeEpilogueArgs(p.Node, epilogue) is not { } args
            || args.Count > MaxMatMulEpilogueArgs || args.Any(a => MatMulEpilogueArgKind(a, p.Node.Output.Shape, p.Node.Inputs[1].Shape[0]) < 0))
        {
            return false;
        }

        if (epilogue.Group is [{ Op.Name: "Add" } add] && add.Inputs[add.Inputs[0] == p.Node.Output ? 1 : 0] is { Shape.Rank: 1 } row
            && row.Shape[0].Equals(p.Node.Inputs[1].Shape[0]))
        {
            return false;
        }

        var output = epilogue.Output;
        return !_columnSlices.Contains(output) && !(_concatSlices.TryGetValue(output, out var slice) && slice.Strides is not null)
               && !_sharedConcatBuffers.ContainsKey(output) && (!_refs.TryGetValue(output, out var existing) || existing.IsDense);
    }

    /// <summary>The tensors (besides the product) the group reads, in the order of its nodes' inputs.</summary>
    private static List<Value>? NativeEpilogueArgs(Node matmul, MatMulEpilogue epilogue)
    {
        var inGroup = epilogue.Group.Select(n => n.Output).ToHashSet();
        var args = epilogue.Group.SelectMany(n => n.Inputs).Where(v => v != matmul.Output && !inGroup.Contains(v)).Distinct().ToList();
        return args.Any(a => a.Type != DataType.F32) ? null : args;
    }

    /// <summary>
    /// The hand-written f16 GEMM of <paramref name="p"/> with <paramref name="epilogue"/> in its store (<see cref="UseNativeEpilogueGemm"/>):
    /// the group's CUDA form <c>sl_epi1(v, t, n, e0, ...)</c> as <c>H_EPI1</c>, the rows' range scales undone before it.
    /// </summary>
    private void EmitNativeEpilogueGemm(MatMulPlan p, TensorRef x, MatMulEpilogue epilogue, string label)
    {
        var args = NativeEpilogueArgs(p.Node, epilogue)!;
        var refs = args.Select(a => AsDenseF32(Ref(a), "matmul-epilogue")).ToArray();
        var kinds = args.Select(a => MatMulEpilogueArgKind(a, p.Node.Output.Shape, p.Node.Inputs[1].Shape[0])).ToArray();
        var y = Produce(epilogue.Output);
        var name = new Dictionary<Value, string> { [p.Node.Output] = "m0" };
        var inv = CultureInfo.InvariantCulture;
        var src = new StringBuilder();
        src.AppendLine("static __device__ __forceinline__ float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }");
        src.AppendLine("static __device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }");
        var parameters = string.Concat(Enumerable.Range(0, args.Count).Select(i => $", const float* e{i}"));
        src.AppendLine(inv, $"static __device__ __forceinline__ float sl_epi1(float m0, unsigned int t, unsigned int n{parameters})");
        src.AppendLine("{");
        src.AppendLine(inv, $"    const unsigned int c = n < {p.N}u ? n : {p.N - 1}u;");
        for (int i = 0; i < args.Count; i++)
        {
            string at = kinds[i] switch
            {
                0 => "0",
                1 => "c",
                _ => $"(unsigned long long)t * {p.N}ull + c",
            };
            src.AppendLine(inv, $"    const float a{i} = e{i}[{at}];");
            name[args[i]] = "a" + i;
        }

        foreach (var node in epilogue.Group)
        {
            var local = "v" + name.Count;
            src.AppendLine(inv, $"    const float {local} = {CudaExpression(OpExpr(node, [.. node.Inputs.Select(i => name[i])]))};");
            name[node.Output] = local;
        }

        src.AppendLine(inv, $"    return {name[epilogue.Output]};");
        src.AppendLine("}");
        var pointers = string.Concat(Enumerable.Range(0, args.Count).Select(i => $", p.e{i}"));
        src.AppendLine(inv, $"#define H_EPI1(v, t, n) sl_epi1(v, t, n{pointers})");
        long? ranges = _rangeScales.TryGetValue(x, out long xrs) ? xrs : null;
        var extra = new Dictionary<string, string> { ["H_EPI_ARGS"] = args.Count.ToString(inv) };
        string source = src.ToString();
        EmitNativeF16($"{label} native fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]", [p.Node, .. epilogue.Group],
            sk => NativeF16Variants(p.N, p.K, p.X.Shape[0], null, b => p.RowCount(b), NativeBiasGemmMinRows, rangeScales: ranges, extra: extra, streamK: sk,
                epilogueSource: source),
            [Pointer(x), Pointer(p.W), Pointer(y), .. refs.Select(r => Pointer(r)), TokenArg(p.X)],
            [x, p.W, .. refs], [y]);
    }
}
