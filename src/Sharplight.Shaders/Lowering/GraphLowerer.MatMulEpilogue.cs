using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The generated code of a matmul store epilogue: the <c>mm_epi(m0, a0, a1, a2)</c> source, the tensors it reads with their
    /// access kinds (see <see cref="MatMulEpilogueArgKind"/>), the tensor it writes and the fused group's label. <c>Sources</c>: per argument, the
    /// strided view it was copied from where <c>Args</c> holds a dense f32 copy (else null), and <c>CopySkips</c> the copy launch's skip condition,
    /// which a store that reads the view itself sets to the batches it serves (#2101: the K-split decode form's <c>H_EPI1</c> with row strides).
    /// </summary>
    private sealed record MatMulEpilogueCode(string Source, TensorRef[] Args, int[] Kinds, TensorRef Output, List<Node> Group, string Label, Value OutputValue,
        TensorRef?[]? Sources = null, StrongBox<Func<Bindings, bool>?>?[]? CopySkips = null);

    /// <summary>
    /// The epilogue code of <paramref name="epilogue"/> applied to matmul <paramref name="matmul"/>'s product, for the kernels of
    /// <paramref name="kernelFile"/> (matmul.slang or mmvq.slang).
    /// </summary>
    private MatMulEpilogueCode MatMulEpilogueSource(Node matmul, MatMulEpilogue epilogue, string kernelFile = "matmul.slang")
    {
        var name = new Dictionary<Value, string> { [matmul.Output] = "m0" };
        var inGroup = epilogue.Group.Select(n => n.Output).ToHashSet();
        var args = new List<TensorRef>();
        var kinds = new List<int>();
        var sources = new List<TensorRef?>();
        var skips = new List<StrongBox<Func<Bindings, bool>?>?>();
        var columns = matmul.Inputs[1].Shape[0];
        foreach (var v in epilogue.Group.SelectMany(n => n.Inputs).Where(v => v != matmul.Output && !inGroup.Contains(v)).Distinct())
        {
            if (EpilogueLiteral(v) is { } literal)
            {
                name[v] = literal;
                continue;
            }

            name[v] = "a" + args.Count;
            kinds.Add(MatMulEpilogueArgKind(v, matmul.Output.Shape, columns));
            var view = Ref(v);
            if (view.Type == Tensors.DataType.F32 && !view.IsDense)
            {
                // The copy runs only for the batches no store reading the view itself serves (set later, see CopySkips).
                var skip = new StrongBox<Func<Bindings, bool>?>();
                var outer = _launchCondition;
                _launchCondition = b => (outer?.Invoke(b) ?? true) && !(skip.Value?.Invoke(b) ?? false);
                args.Add(AsDenseF32(view, "matmul-epilogue"));
                _launchCondition = outer;
                sources.Add(view);
                skips.Add(skip);
            }
            else
            {
                args.Add(AsDenseF32(view, "matmul-epilogue"));
                sources.Add(null);
                skips.Add(null);
            }
        }

        var src = new StringBuilder();
        src.AppendLine("#include \"math_ext.slang\"");
        src.AppendLine("float mm_epi(float m0, float a0, float a1, float a2) {");
        foreach (var node in epilogue.Group)
        {
            var local = "v" + name.Count;
            src.AppendLine($"  float {local} = {OpExpr(node, [.. node.Inputs.Select(i => name[i])])};");
            name[node.Output] = local;
        }

        src.AppendLine($"  return {name[epilogue.Output]};");
        src.AppendLine("}");
        src.AppendLine($"#include \"{kernelFile}\"");
        string label = $" fused[{string.Join(",", epilogue.Group.Select(g => g.Op.Name))}]";
        return new MatMulEpilogueCode(src.ToString(), [.. args], [.. kinds], Produce(epilogue.Output), epilogue.Group, label, epilogue.Output, [.. sources], [.. skips]);
    }

    /// <summary>
    /// A one-element f32 constant read by a store epilogue as an exact literal (<c>asfloat(bits)</c>) instead of a tensor argument (a
    /// quantization scale), or null for any other value (#1692).
    /// </summary>
    private static string? EpilogueLiteral(Value v)
        => v.Kind == ValueKind.Constant && v.Type == Tensors.DataType.F32 && v.ConstantData is { Length: 4 } data
            ? $"asfloat(0x{BitConverter.ToUInt32(data):x8}u)"
            : null;

    /// <summary>
    /// A kernel compiled with the store epilogue <paramref name="code"/> (MM_EPI, mm_epi.slang): of matmul.slang, or of mmvq.slang for
    /// <paramref name="file"/> <c>mmvq_epi.slang</c> (the source must include the matching kernel file).
    /// </summary>
    private CompiledKernel MatMulEpilogueKernel(MatMulEpilogueCode code, string entry, Dictionary<string, string> macros, string file = "matmul_epi.slang")
    {
        var m = new Dictionary<string, string>(macros)
        {
            ["MM_EPI"] = "1",
            ["KERNEL_" + entry.ToUpperInvariant()] = "1",
            ["MM_EPI_ARGS"] = code.Args.Length.ToString(CultureInfo.InvariantCulture),
        };
        for (int i = 0; i < code.Kinds.Length; i++)
        {
            m["MM_EPI_K" + i] = code.Kinds[i].ToString(CultureInfo.InvariantCulture);
        }

        return _compiler.Compile(file, code.Source, entry, _opt.Target, m, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
    }

    /// <summary>The epilogue's tensor arguments, in the order of the kernel parameters <c>e0</c> .. <c>e2</c>.</summary>
    private static KernelArg[] MatMulEpilogueArgs(MatMulEpilogueCode? code) => code is null ? [] : [.. code.Args.Select(a => Pointer(a))];

    /// <summary>
    /// Lowers matmul <paramref name="matmul"/> with the elementwise group <paramref name="epilogue"/> consuming its product: in
    /// the split-f16 GEMM's or the int-dot matvec's store where those serve the matmul, else as the matmul followed by the group's
    /// own launch.
    /// </summary>
    private void LowerMatMulEpilogue(Node matmul, MatMulEpilogue epilogue) => LowerMatMul(matmul, epilogue);
}
