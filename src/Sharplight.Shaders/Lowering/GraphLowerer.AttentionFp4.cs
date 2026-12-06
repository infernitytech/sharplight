using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Smallest step from which the prompt attention writes the o projection's FP4 rows (<see cref="PlanAttentionFp4"/>): above the decode tiles.</summary>
    private const long AttentionFp4FirstRows = 65;

    /// <summary>
    /// The o projection's FP4 rows written by <c>attn_prefill_native.cu</c> (<c>FN_F4OUT</c>, #1276): the rows (<see cref="AllocateFp4Copy"/>),
    /// the groups' f32 scales for <c>fp4_rescale</c>, the steps whose attention launch writes them (<see cref="Stores"/>), the
    /// <c>FN_F4OUT</c> forms of the launch's native variants and the smallest step the rows serve.
    /// </summary>
    private sealed class AttentionFp4Store
    {
        /// <summary>The FP4 activation rows of the attention's output (quantize_fp4.cu's layout).</summary>
        public required TensorRef Copy { get; init; }

        /// <summary>The f32 scales of the rows' 16-value groups ([rows, K / 16] f32, as bytes).</summary>
        public required TensorRef Scales { get; init; }

        /// <summary>Steps whose attention runs the <c>FN_F4OUT</c> launch instead of the f32 one.</summary>
        public required Func<Bindings, bool> Stores { get; init; }

        /// <summary>The <c>FN_F4OUT</c> launch's variants: the native variants of the f32 launch in its order, each only where it is the one selected.</summary>
        public required List<KernelVariant> Variants { get; init; }

        /// <summary>Values per row (HQ · DV).</summary>
        public required long K { get; init; }

        /// <summary>The smallest step the producer fills the rows for (smaller steps: the o projection quantizes into them itself).</summary>
        public required long MinRows { get; init; }
    }

    /// <summary>
    /// Plans the o projection's FP4 rows of <paramref name="plan"/>'s attention (<c>FN_F4OUT</c> of <c>attn_prefill_native.cu</c>, then
    /// <c>fp4_rescale.cu</c>; #1276): when every reader of the attention's output is the FP4 GEMM taking its rows of HQ · DV values (through the [T, HQ · DV] reshape;
    /// <see cref="PrefillCopyCode(Value, long, bool)"/>)
    /// and the output is a dense f32 root value of the arena with HQ · DV a multiple of 256, from <see cref="AttentionFp4FirstRows"/> rows
    /// (<c>SHARPLIGHT_ATTN_FP4_MIN_ROWS</c>). Since #1900 the launch codes each group in <c>f4n_qerr</c>'s arithmetic and every other step
    /// of the rows runs <c>quantize_fp4</c>'s <c>Q4N_EXACT</c> form (<see cref="_fp4ExactRoots"/>), so the rows are batch-invariant and the
    /// store also runs for batch-invariant loads. A step writes FP4 rows
    /// instead of f32 rows when its launch selects one of <paramref name="fp4Forms"/>' native variants first, no other launch writes rows of the
    /// output (<paramref name="otherWriters"/>: the mixed step's decode launch) and every reader is known to take the FP4 rows (checked after
    /// lowering, <see cref="ReadersUseCopy"/>). Returns the f32 launch's variants (none selected at those steps) and the store, or the
    /// variants unchanged and null.
    /// </summary>
    private (List<KernelVariant> Variants, AttentionFp4Store? Store) PlanAttentionFp4(AttentionPlan plan, List<KernelVariant> variants,
        Dictionary<CompiledKernel, Func<KernelVariant>> fp4Forms, Func<Bindings, bool>? otherWriters)
    {
        long min = DiagnosticSwitches.AttentionFp4MinRows ?? AttentionFp4FirstRows;
        var value = plan.Node.Output;
        var o = plan.Output;
        long k = plan.HQ * plan.DV;
        if (min <= 0 || fp4Forms.Count == 0 || !variants.Any(v => fp4Forms.ContainsKey(v.Kernel)) || !_opt.Has(DeviceFeatures.BlockScaledFp4)
            || !_compiler.CompilesCuda(_opt.Target) || k % 256 != 0 || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena
            || o.Shape.Aggregate(1L, (a, d) => a * d) % k != 0 || RootOf(value) != value || _fp4Copies.ContainsKey(value)
            || _seg.Outputs.Any(v => RootOf(v) == value)
            || PrefillCopyCode(value, k, throughReshapes: true) is not { Code: ActivationCode.Fp4, ReaderK: var readerK } || readerK != k)
        {
            return (variants, null);
        }

        // Every step codes the o projection's FP4 rows as the store does (quantize_fp4's Q4N_EXACT for y→fp4 and the projection's own
        // quantize), also where this compile's steps never reach the store: a row's codes do not depend on the step (#1900, as #1476).
        _fp4ExactRoots.Add(value);
        var q = plan.Q;
        long rowsMax = q.Symbol is null ? q.Shape[0] : Bound(Dim.Sym(q.Symbol));
        min = Math.Max(min, AttentionFp4FirstRows);
        if (min > rowsMax)
        {
            return (variants, null);
        }

        bool qOnly = false;
        _deferredCopyChecks.Add(() => qOnly = ReadersUseCopy(value, min, rowsMax));
        KernelVariant[] original = [.. variants];
        bool Stores(Bindings b)
        {
            if (!qOnly || Rows(b, q) < min || (otherWriters is not null && otherWriters(b)))
            {
                return false;
            }

            foreach (var v in original)
            {
                if (v.When(b))
                {
                    return fp4Forms.ContainsKey(v.Kernel);
                }
            }

            return false;
        }

        long outRows = o.Shape.Aggregate(1L, (a, d) => a * d) / k;
        var store = new AttentionFp4Store
        {
            Copy = AllocateFp4Copy(value, outRows, k, o.Symbol),
            Scales = Temp(DataType.U8, [outRows, k / 4], o.Symbol),
            Stores = Stores,
            Variants = [.. original.Where(v => fp4Forms.ContainsKey(v.Kernel)).Select(v => fp4Forms[v.Kernel]() with { When = b => v.When(b) && Stores(b) })],
            K = k,
            MinRows = min,
        };
        return ([.. original.Select(v => v with { When = b => v.When(b) && !Stores(b) })], store);
    }

    /// <summary>
    /// Emits the FP4 side of <paramref name="store"/> after the attention's f32 launch: the <c>FN_F4OUT</c> launch (the f32 launch's arguments,
    /// see <see cref="EmitAttentionLaunch"/>), <c>fp4_rescale</c> for its steps, and <c>quantize_fp4</c> of the f32 rows for the other steps
    /// the rows serve; then registers the rows (<see cref="_fp4Copies"/>) for the o projection.
    /// </summary>
    private void EmitAttentionFp4(AttentionPlan plan, AttentionFp4Store store, TensorRef part, bool split, TensorRef? arrivals)
    {
        var q = plan.Q;
        var stores = store.Stores;
        long min = store.MinRows;
        EmitAttentionLaunch(plan, store.Variants, part, 0, split, arrivals, fp4: store);
        Emit($"attention {plan.Node.Output.Name} fp4 rescale", [plan.Node],
            [new KernelVariant(stores, Fp4RescaleKernel(store.K), b => new Grid(Grid.Div(Rows(b, q), Fp4RescaleRows)))],
            [Pointer(store.Scales), Pointer(store.Copy), TokenArg(q)], [store.Scales], [store.Copy]);
        Emit($"attention {plan.Node.Output.Name} y→fp4", [plan.Node],
            [new KernelVariant(b => Rows(b, q) >= min && !stores(b), QuantizeFp4Kernel(store.K, store.K, exact: true), b => new Grid((uint)Rows(b, q)))],
            [Pointer(plan.Output), Pointer(store.Copy), TokenArg(q)], [plan.Output], [store.Copy]);
        _fp4Copies[plan.Node.Output] = (store.Copy, store.K, min);
    }
}
