using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The f16 query plane of <paramref name="queryRope"/>'s rows <paramref name="y"/> for <c>fm</c>'s register form (#2426; Metal's
    /// counterpart of <see cref="PlanQueryHalf"/>), or null: where that form can run (<see cref="Frag8RegisterVariant"/>: tensor operations
    /// on 8x8-fragment devices, head sizes that are multiples of 16 up to 128), the rows are dense f32 [T, HQ, D] rows of the arena read
    /// only by one cached attention (no other node, not a segment output), and <c>SHARPLIGHT_ATTN_FM_Q16</c> is not 0. The rope then has a
    /// second form storing the rows as f16 words of Q · scale (<c>Q16</c> in rope.slang), selected at the steps the attention's lowering
    /// sets (<see cref="AddQueryHalfVariants"/>): those whose launch runs the register form, which loads the words in place of its own
    /// conversion of the f32 rows (<c>FMR_QH</c>), so the attention computes the same bits. Apple M6, Qwen3-1.7B at 2,048 rows: the
    /// rope + norm launch writes 8.4 instead of 16.8 MB per layer and <c>fm</c> reads as much less (docs/benchmarks/2426.md).
    /// </summary>
    private QueryHalfPlane? PlanFrag8QueryHalf(Node queryRope, TensorRef y)
    {
        var value = queryRope.Output;
        if (!DiagnosticSwitches.AttentionFrag8FlashQueryHalf || !DiagnosticSwitches.AttentionFrag8FlashRegisters || !DiagnosticSwitches.AttentionFrag8Flash
            || !SmallFragments || _opt.Target != ShaderTarget.Metal || !_opt.Has(DeviceFeatures.MatrixTensorOps) || !_opt.Has(DeviceFeatures.Float16)
            || _opt.Compile.BatchInvariant || _launchCondition is not null || _segmentOutputs.Contains(value) || RootOf(value) != value
            || y.Type != DataType.F32 || y.Rank != 3 || !y.IsDense || y.Buffer != _arena || y.Shape[2] % 16 != 0 || y.Shape[2] > 128
            || SoleQueryReader(value) is not { } attention)
        {
            return null;
        }

        var plane = new QueryHalfPlane { Rows = y, ScaleBits = ScaleMacroBits(F(attention.Attributes.Get("scale", 1f))) };
        _queryHalfPlanes[attention] = plane;
        return plane;
    }

    /// <summary>
    /// <paramref name="macros"/> of a rope kernel in its <c>Q16</c> form for <paramref name="plane"/> (<see cref="PlanFrag8QueryHalf"/>):
    /// the rows as f16 words of the values times the attention's scale.
    /// </summary>
    private static (string, object)[] RopeQueryHalfMacros((string, object)[] macros, QueryHalfPlane plane)
        => [.. macros, ("Q16", 1), ("Q16_SCALE", F(BitConverter.UInt32BitsToSingle(plane.ScaleBits)))];

    /// <summary><paramref name="macros"/> with <paramref name="added"/>.</summary>
    private static Dictionary<string, string> WithMacros(Dictionary<string, string> macros, params (string Name, int Value)[] added)
    {
        var result = new Dictionary<string, string>(macros);
        foreach (var (name, value) in added)
        {
            result[name] = value.ToString(CultureInfo.InvariantCulture);
        }

        return result;
    }

    /// <summary>
    /// The o projection's plain f16 rows of <paramref name="plan"/>'s attention written by <c>fm</c>'s register form (<c>FMR_OH</c> in
    /// attention.slang, #2426; Metal's prompt-step counterpart of <see cref="PlanDecodeHalfOutput"/>): before, <c>fm</c> stored f32 rows
    /// and the projection's <c>gemm_sg</c> converted them in an <c>x→ranged f16</c> launch of its own (0.16 ms per layer at 2,048 rows on
    /// Qwen3-1.7B, Apple M6). Applies over an f16 value cache read in place (no converted copy): each output value is then a combination
    /// of f16 V values with weights that sum to at most one, so it lies in f16's range and the copy needs no range scales, flags or fixup
    /// (<see cref="ProducerHalfCopy(Value, TensorRef, Func{long, bool}, bool)"/> with <c>bounded</c>). <paramref name="forms"/> holds, by
    /// kernel, the register variants of <paramref name="variants"/> that can store the rows (their <c>FMR_OH</c> forms by mode). The copy
    /// counts as written at every step of at least <see cref="Frag8RegisterRows"/> rows: the steps whose launch selects a register variant
    /// store it (a launch of its own: one more pointer; without the f32 rows from the row count on which every reader takes the copy),
    /// the others convert their f32 rows after the attention (<see cref="EmitDecodeHalfConversion"/>). Smaller steps leave the conversion
    /// to the readers, as before but into plain f16 rows. Returns the f32 launch's variants (none selected at the store's steps) and the
    /// store, or the variants unchanged and null. <c>SHARPLIGHT_ATTN_FM_O_F16=0</c> disables it.
    /// </summary>
    private (List<KernelVariant> Variants, DecodeHalfStore? Store) PlanFrag8HalfOutput(AttentionPlan plan, List<KernelVariant> variants,
        Dictionary<CompiledKernel, Func<int, KernelVariant>> forms)
    {
        var value = plan.Node.Output;
        var o = plan.Output;
        var q = plan.Q;
        long k = plan.HQ * plan.DV;
        if (!DiagnosticSwitches.AttentionFrag8FlashOutputHalf || forms.Count == 0 || plan.V.Type != DataType.F16
            || _launchCondition is not null || _opt.MatMulInputStatistics is not null || k % 8 != 0
            || value.Type != DataType.F32 || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena || o.Rank != 3 || o.Shape[1] * o.Shape[2] != k
            || RootOf(value) != value)
        {
            return (variants, null);
        }

        long[] rowShape = [o.Shape[0], k];
        var y = new TensorRef(o.Buffer, o.ByteOffset, DataType.F32, rowShape, TensorRef.DenseStrides(rowShape), o.Symbol);
        if (ProducerHalfCopy(value, y, r => r >= Frag8RegisterRows, bounded: true) is not { } copy || copy.ByteOffset % 8 != 0)
        {
            return (variants, null);
        }

        // Decided after lowering: whether a reader takes the copy at all (else the f32 launch keeps every step), and the row count from
        // which every reader does (the f32 rows are then skipped).
        bool used = false;
        long skipFrom = long.MaxValue;
        _deferredCopyChecks.Add(() =>
        {
            used = _copyReaders.ContainsKey(value);
            skipFrom = ReadersUseCopyFrom(value, Frag8RegisterRows);
        });
        KernelVariant[] original = [.. variants];
        int Selected(Bindings b)
        {
            for (int i = 0; i < original.Length; i++)
            {
                if (original[i].When(b))
                {
                    return i;
                }
            }

            return -1;
        }

        bool Written(Bindings b) => used && Rows(b, q) >= Frag8RegisterRows;
        bool Stores(Bindings b) => Written(b) && Selected(b) is >= 0 and var i && forms.ContainsKey(original[i].Kernel);
        var stored = new List<KernelVariant>();
        for (int i = 0; i < original.Length; i++)
        {
            if (!forms.TryGetValue(original[i].Kernel, out var form))
            {
                continue;
            }

            int index = i;
            stored.Add(form(1) with { When = b => Stores(b) && Selected(b) == index && Rows(b, q) < skipFrom });
            stored.Add(form(2) with { When = b => Stores(b) && Selected(b) == index && Rows(b, q) >= skipFrom });
        }

        var store = new DecodeHalfStore(copy, y, long.MaxValue, Stores, b => Written(b) && !Stores(b), stored);
        return ([.. original.Select(v => v with { When = b => v.When(b) && !Stores(b) })], store);
    }
}
