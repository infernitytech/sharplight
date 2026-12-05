using System.Globalization;
using System.Text;
using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The generated store epilogue of the Slang int8 GEMM (<c>mmq.slang</c> <c>gemm_mmq</c> with <c>MM_EPI</c>, #1704): the source
    /// (<c>mm_epi</c> before the kernel file), the tensors it reads with their access kinds (<see cref="MatMulEpilogueArgKind"/>), its
    /// one-element constants as float launch arguments (<see cref="EpilogueScalars"/>), the tensor it writes instead of the product, the fused
    /// group and its label.
    /// </summary>
    private sealed record MmqEpilogueCode(string Source, TensorRef[] Args, int[] Kinds, KernelArg[] Scalars, TensorRef Output, List<Node> Group, string Label);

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
    /// it does not apply: CUDA compiles (the hand-written GEMM has its own, <see cref="NativeMmqEpilogueSource"/>), an operand that is neither
    /// a scalar, a vector along the output columns nor a tensor of the product's shape, more than <see cref="MaxMatMulEpilogueArgs"/> tensors,
    /// a product that is not dense rows of N, a member of a q / k / v group or of split columns, or <c>SHARPLIGHT_MMQ_EPILOGUE=0</c>. The
    /// expressions are those of the elementwise launch (<see cref="OpExpr"/>); one-element constants are float launch arguments, so the
    /// layers of an encoder share one kernel per shape.
    /// </summary>
    private MmqEpilogueCode? MmqEpilogueSource(MatMulPlan p, MatMulEpilogue epilogue)
    {
        var matmul = p.Node;
        if (!DiagnosticSwitches.MmqEpilogue || _compiler.CompilesCuda(_opt.Target) || !p.Y.IsDense
            || p.Macros["Y_STRIDE"] != p.N.ToString(CultureInfo.InvariantCulture) || _multiGemmOf.ContainsKey(matmul) || _columnSlices.Contains(matmul.Output)
            || _columnSlices.Contains(epilogue.Output) || !epilogue.Output.Shape.Equals(matmul.Output.Shape)
            || MatMulEpilogueTensorCount(matmul, epilogue) > MaxMatMulEpilogueArgs)
        {
            return null;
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
        if (!output.IsDense || output.Type != Tensors.DataType.F32)
        {
            return null;
        }

        var src = new StringBuilder();
        src.AppendLine("#include \"math_ext.slang\"");
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MM_EPI_SCALARS {scalars.Fields}");
        src.AppendLine(CultureInfo.InvariantCulture, $"#define MM_EPI_SCALARS_READ {scalars.Reads}");
        src.AppendLine(CultureInfo.InvariantCulture, $"float mm_epi(float m0, float a0, float a1, float a2{scalars.Parameters}) {{");
        foreach (var node in epilogue.Group)
        {
            var local = "v" + name.Count;
            src.AppendLine(CultureInfo.InvariantCulture, $"  float {local} = {OpExpr(node, [.. node.Inputs.Select(i => name[i])])};");
            name[node.Output] = local;
        }

        src.AppendLine(CultureInfo.InvariantCulture, $"  return {name[epilogue.Output]};");
        src.AppendLine("}");
        src.AppendLine("#include \"mmq.slang\"");
        string label = $" fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]";
        return new MmqEpilogueCode(src.ToString(), [.. args], [.. kinds], scalars.Args, output, epilogue.Group, label);
    }

    /// <summary><c>gemm_mmq</c> compiled with the store epilogue <paramref name="code"/> (<c>MM_EPI</c>) and <paramref name="macros"/>.</summary>
    private CompiledKernel MmqEpilogueKernel(MmqEpilogueCode code, Dictionary<string, string> macros)
    {
        var m = new Dictionary<string, string>(macros)
        {
            ["MM_EPI"] = "1",
            ["MM_EPI_ARGS"] = code.Args.Length.ToString(CultureInfo.InvariantCulture),
        };
        for (int i = 0; i < code.Kinds.Length; i++)
        {
            m["MM_EPI_K" + i] = code.Kinds[i].ToString(CultureInfo.InvariantCulture);
        }

        return _compiler.Compile("mmq_epi.slang", code.Source, "gemm_mmq", _opt.Target, m, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
    }
}
