using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The o projection's plain f16 rows of <paramref name="plan"/>'s attention written by split-K decoding (#2370, the decode-step
    /// counterpart of #1748's <c>O_H16</c>): before, the projection's K-quant decode GEMM converted the f32 rows with a <c>to_f16_ranged</c>
    /// launch of its own at every decode step (~1.8 µs per layer at 16 rows, RTX 4090, Qwen3-8B Q4_K_M). Applies where every decode form
    /// runs on <c>attn_decode_native.cu</c> without the fused combine, over f16 K / V caches: each output value is then a convex combination
    /// of f16 V values, so it lies in f16's range and the copy needs no range scales, flags or fixup
    /// (<see cref="ProducerHalfCopy(Value, TensorRef, Func{long, bool}, bool)"/> with <c>bounded</c>). The copy counts as written at every step
    /// of up to <see cref="DecodeAttentionPlan.MaxRows"/> rows, and written where a reader takes it (steps whose readers read other forms,
    /// e.g. a K-quant projection's q8_1 matvec rows, skip the store): the decode launch writes it from its direct store (<c>O_H16</c>, one key range)
    /// and <c>decode_combine</c> from its merge (<c>DC_H16</c>, split rows); the steps of that size that run flash attention instead (a
    /// prompt chunk of a multi-sequence step) convert their f32 rows with a plain <c>to_f16</c> launch after the attention (see
    /// <see cref="EmitDecodeHalfConversion"/>). Batch-invariant (per-run) plans, sliced launches and the generic <c>decode</c> kernel keep the
    /// projection's conversion. Null when it does not apply. <c>SHARPLIGHT_ATTN_DECODE_F16_COPY=0</c> disables it.
    /// </summary>
    private DecodeHalfStore? PlanDecodeHalfOutput(AttentionPlan plan, DecodeAttentionPlan? decode, bool decodeFused, bool fewFused, int slices)
    {
        var value = plan.Node.Output;
        var o = plan.Output;
        long k = plan.HQ * plan.DV;
        if (!DiagnosticSwitches.AttentionDecodeHalfCopy || decode is null || decode.PerRun || decode.Kernel != "decode" || slices != 1 || decodeFused || fewFused
            || !NativeDecodeAttention(plan, decode) || (decode.FewRows is { } few && !NativeDecodeAttention(plan, few))
            || plan.K.Type != DataType.F16 || plan.V.Type != DataType.F16 || plan.D != plan.DV
            || _launchCondition is not null || _opt.MatMulInputStatistics is not null || k % 8 != 0
            || value.Type != DataType.F32 || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena || o.Rank != 3 || o.Shape[1] * o.Shape[2] != k
            || RootOf(value) != value)
        {
            return null;
        }

        long maxRows = decode.MaxRows;
        long[] rowShape = [o.Shape[0], k];
        var y = new TensorRef(o.Buffer, o.ByteOffset, DataType.F32, rowShape, TensorRef.DenseStrides(rowShape), o.Symbol);
        if (ProducerHalfCopy(value, y, r => r >= 1 && r <= maxRows, bounded: true) is not { } copy || copy.ByteOffset % 8 != 0)
        {
            return null;
        }

        // Decided after lowering: the step row counts at which a reader takes the copy (nothing writes it at the others, e.g. the
        // int-dot matvecs' q8_1 steps of a K-quant projection).
        var reads = new bool[maxRows + 1];
        _deferredCopyChecks.Add(() =>
        {
            foreach (var reader in _copyReaders.TryGetValue(value, out var readers) ? readers : [])
            {
                for (long r = Math.Max(1, reader.MinRows); r <= Math.Min(maxRows, reader.MaxRows); r++)
                {
                    reads[r] = true;
                }
            }
        });
        var q = plan.Q;
        bool Reads(Bindings b) => Rows(b, q) is var rows && rows >= 1 && rows <= maxRows && reads[rows];
        var forms = new List<KernelVariant>();
        foreach (var form in decode.FewRows is { } f ? [f, decode] : (DecodeAttentionPlan[])[decode])
        {
            var macros = new Dictionary<string, string>(form.Macros) { ["O_H16"] = "1" };
            var when = form.When;
            forms.Add(new KernelVariant(b => Reads(b) && when(b), NativeDecodeKernel(plan, macros),
                b => new Grid((uint)form.Groups, (uint)Rows(b, q), (uint)form.MaxSplits(Rows(b, q)))));
        }

        return new DecodeHalfStore(copy, y, maxRows, b => Reads(b) && decode.When(b), b => Reads(b) && !decode.When(b), forms);
    }

    /// <summary>
    /// The f32 attention output's rows <paramref name="half"/>.Rows converted to the plain f16 copy at the steps of up to
    /// <see cref="DecodeHalfStore.MaxRows"/> rows that do not run the decode forms (<see cref="PlanDecodeHalfOutput"/>), after every launch
    /// that writes them.
    /// </summary>
    private void EmitDecodeHalfConversion(AttentionPlan plan, DecodeHalfStore half)
    {
        var q = plan.Q;
        var y = half.Rows;
        long k = y.Shape[^1];
        var kernel = Lib("data.slang", "to_f16", AlignConversion(Macros(("K", k), ("X_STRIDE", k)), y, k, half.Copy, k));
        var converts = half.Converts;
        Emit($"attention {plan.Node.Output.Name} x→f16", [plan.Node],
            [new KernelVariant(converts, kernel, b => new Grid(Grid.Div(Rows(b, q) * (k / 8), 256)))],
            [Pointer(y), Pointer(half.Copy), TokenArg(q)],
            [y], [half.Copy]);
    }

    /// <summary>
    /// The decode forms' plain f16 copy of the attention output (<see cref="PlanDecodeHalfOutput"/>): the copy, the f32 rows it mirrors, the
    /// largest step it counts as written for, the steps the decode launch writes it (<see cref="Stores"/>), the steps the conversion after the
    /// attention does (<see cref="Converts"/>) and the <c>O_H16</c> forms of the decode launch.
    /// </summary>
    private sealed record DecodeHalfStore(TensorRef Copy, TensorRef Rows, long MaxRows, Func<Bindings, bool> Stores, Func<Bindings, bool> Converts,
        List<KernelVariant> Variants);
}
