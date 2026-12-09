using System.Globalization;
using System.Text;
using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The CUDA C++ store epilogue of the dense int8 MMA GEMM (<c>gemm_mmq_native.cu</c> <c>MQN_EPI1</c> over <c>MQN_EPI_FIELDS</c>, #1692):
    /// the source before the kernel file, the tensors it reads (after the GEMM's own parameters), the tensor it writes instead of the product,
    /// the fused group and its label. With <paramref name="Members"/> (#1710, <see cref="NativeMmqSlicedEpilogueSource"/>): the outputs of
    /// the column members (<paramref name="Output"/> the first), each written through its own group (<c>MQN_YSPLIT</c>), and the member
    /// units the GEMM serves. <paramref name="Scalars"/>: the epilogue's one-element constants (<see cref="EpilogueScalars"/>, #1740),
    /// launch arguments after the GEMM's own scalars. <paramref name="MemberCopies"/>: the f16 K / V copies of the members the store writes
    /// too (<c>MQN_YSPLIT_H</c>, #2429; <see cref="SlicedMemberKvHalfCopy"/>), in member order.
    /// </summary>
    private sealed record NativeMmqEpilogueCode(string Source, TensorRef[] Args, KernelArg[] Scalars, TensorRef Output, List<Node> Group, string Label,
        TensorRef[]? Members = null, LoweringUnit[]? MemberUnits = null, KvHalfCopy?[]? MemberCopies = null)
    {
        /// <summary>The members' outputs, or the group's output.</summary>
        public TensorRef[] Outputs => Members ?? [Output];

        /// <summary>The f16 copies of the members that attention reads as an f16 K / V cache, in member order.</summary>
        public KvHalfCopy[] HalfCopies => [.. (MemberCopies ?? []).OfType<KvHalfCopy>()];

        /// <summary>The tensors the store writes, in the order of its pointer arguments: <see cref="Outputs"/>, then the f16 copies (<c>yh_0</c> .. <c>yh_2</c>).</summary>
        public TensorRef[] Writes => [.. Outputs, .. HalfCopies.Select(c => c.Copy)];

        /// <summary>The members with an f16 copy as a bit mask (<c>MQN_YSPLIT_H</c>).</summary>
        public int HalfMask => (MemberCopies ?? []).Select((c, m) => c is null ? 0 : 1 << m).Sum();

        /// <summary>
        /// True once every member copy's readers took it (<see cref="KvHalfCopy.HalfOnly"/>, settled after the segment is lowered): the store
        /// then skips the f32 rows of those members (<c>MQN_YSPLIT_HO</c>).
        /// </summary>
        public bool HalfOnly => HalfCopies is { Length: > 0 } copies && copies.All(c => c.HalfOnly);
    }

    /// <summary>The device helpers of the generated store epilogues (<see cref="NativeMmqEpilogueSource"/>).</summary>
    private const string NativeMmqEpilogueHelpers =
        "static __device__ __forceinline__ float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }\n"
        + "static __device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }\n"
        + "static __device__ __forceinline__ float div_ieee(float a, float b) { return __fdiv_rn(a, b); }\n"
        + "static __device__ __forceinline__ float round_even(float x) { return rintf(x); }\n"
        + "static __device__ __forceinline__ float asfloat(unsigned int u) { return __uint_as_float(u); }\n"
        // a / b for a constant b with its rounded reciprocal rb: q = a · rb corrected once by the remainder (div_ieee's form, math_ext.slang),
        // instead of the full division's instruction sequence (a store epilogue runs while the tensor cores wait).
        + "static __device__ __forceinline__ float div_rc(float a, float b, float rb) { float q = a * rb; return fmaf(fmaf(-q, b, a), rb, q); }\n";

    /// <summary>
    /// The CUDA statement computing <paramref name="node"/> of a store epilogue from the locals in <paramref name="name"/>: a division by
    /// a one-element constant as <c>div_rc</c> with its rounded reciprocal (both scalar parameters of <paramref name="scalars"/>, #1740),
    /// any other operation as the elementwise launch's expression.
    /// </summary>
    private static string NativeMmqEpilogueExpression(Node node, Dictionary<Value, string> name, EpilogueScalars scalars)
        => node.Op.Name == "Div" && EpilogueLiteral(node.Inputs[1]) is not null
            ? $"div_rc({name[node.Inputs[0]]}, {scalars.Of(node.Inputs[1])}, {scalars.ReciprocalOf(node.Inputs[1])})"
            : CudaExpression(OpExpr(node, [.. node.Inputs.Select(i => name[i])]));

    /// <summary>Elementwise operations the dense int8 MMA GEMM's store epilogue expresses (<see cref="NativeMmqEpilogueSource"/>).</summary>
    private static readonly HashSet<string> s_nativeMmqEpilogueOps = [.. s_cudaEpilogueOps, "Div", "Round"];

    /// <summary>
    /// The store epilogue of <paramref name="epilogue"/> over the product of plan <paramref name="p"/> for the dense int8 MMA GEMM, or null
    /// when it does not apply: an operation without a CUDA form here, an operand that is neither a scalar, a vector along the output columns
    /// nor a tensor of the product's shape (<see cref="MatMulEpilogueArgKind"/>), a product that is not dense rows of
    /// N, a member of a q / k / v group or of split columns, or <c>SHARPLIGHT_NATIVE_MMQ_EPILOGUE=0</c>. The expressions are those of the
    /// elementwise launch (<see cref="OpExpr"/>) in their CUDA form: <c>div_ieee</c> as <c>__fdiv_rn</c>, <c>round_even</c> as <c>rintf</c>
    /// (both exact, as the Slang forms), single-precision literals and <c>__expf</c> (<see cref="CudaExpression"/>). One-element constants
    /// are float kernel arguments (<see cref="EpilogueScalars"/>, <c>MQN_EPI_SCALARS</c>), so GEMMs whose epilogues differ only in their
    /// scales share one compiled kernel (#1740).
    /// </summary>
    private NativeMmqEpilogueCode? NativeMmqEpilogueSource(MatMulPlan p, MatMulEpilogue epilogue)
    {
        var matmul = p.Node;
        if (!DiagnosticSwitches.NativeMmqEpilogue || !p.Y.IsDense || p.Macros["Y_STRIDE"] != p.N.ToString(CultureInfo.InvariantCulture)
            || _multiGemmOf.ContainsKey(matmul) || _columnSlices.Contains(matmul.Output) || _columnSlices.Contains(epilogue.Output)
            || epilogue.Group.Any(node => !s_nativeMmqEpilogueOps.Contains(node.Op.Name)) || !epilogue.Output.Shape.Equals(matmul.Output.Shape))
        {
            return null;
        }

        if (_slicedHead is { SlicedEpilogues: { } members, MatMulHead: { } head } && head == matmul
            && NativeMmqSlicedEpilogueSource(p, epilogue, members) is { } sliced)
        {
            return sliced;
        }

        var output = Produce(epilogue.Output);
        if (!output.IsDense || output.Type != Tensors.DataType.F32)
        {
            return null;
        }

        var name = new Dictionary<Value, string> { [matmul.Output] = "m0" };
        var inGroup = epilogue.Group.Select(n => n.Output).ToHashSet();
        var args = new List<TensorRef>();
        var reads = new List<string>();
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

            string arg = "a" + args.Count;
            name[v] = arg;
            reads.Add(kind switch
            {
                0 => $"p.e{args.Count}[0]",
                1 => $"p.e{args.Count}[n]",
                _ => $"p.e{args.Count}[(unsigned long long)(t) * {p.N}ull + (n)]",
            });
            args.Add(AsDenseF32(Ref(v), "matmul-epilogue"));
        }

        var body = new StringBuilder();
        foreach (var node in epilogue.Group)
        {
            var local = "v" + name.Count;
            body.AppendLine(CultureInfo.InvariantCulture, $"    float {local} = {NativeMmqEpilogueExpression(node, name, scalars)};");
            name[node.Output] = local;
        }

        var src = new StringBuilder();
        src.Append(NativeMmqEpilogueHelpers);
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MQN_EPI_FIELDS {string.Concat(args.Select((_, i) => $"const float* e{i}; "))}");
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MQN_EPI_SCALARS {scalars.Fields}");
        src.AppendLine(CultureInfo.InvariantCulture, $"static __device__ __forceinline__ float sl_mqn_epi(float m0{string.Concat(args.Select((_, i) => $", float a{i}"))}{scalars.Parameters})");
        src.AppendLine("{");
        src.Append(body);
        src.AppendLine(CultureInfo.InvariantCulture, $"    return {name[epilogue.Output]};");
        src.AppendLine("}");
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MQN_EPI1(m, n, t) sl_mqn_epi(m{string.Concat(reads.Select(r => ", " + r))}{scalars.Reads})");
        string label = $" fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]";
        return new NativeMmqEpilogueCode(src.ToString(), [.. args], scalars.Args, output, epilogue.Group, label);
    }
}
