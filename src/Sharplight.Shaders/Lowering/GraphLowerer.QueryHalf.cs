using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Query rows that a merged <c>rope_qkv</c> launch may store as f16 Q · scale (#1571), by the cached attention reading them
    /// (<see cref="PlanQueryHalf"/>, <see cref="AddQueryHalfVariants"/>).
    /// </summary>
    private readonly Dictionary<Node, QueryHalfPlane> _queryHalfPlanes = [];

    /// <summary>
    /// The query rows <c>rope_qkv</c> writes for one cached attention, stored as f16 words (element e of the [T, HQ, D] rows as the
    /// 16-bit word e of their bytes, the f16 round to nearest of q · scale) at the steps <see cref="Active"/> selects: those whose
    /// attention launch runs <c>attn_prefill_native.cu</c> (its <c>FN_Q16</c> form, which loads them in place of its own
    /// <c>fn_pack(q * FN_SCALE)</c>, so the attention computes the same bits) and nothing else reads the rows.
    /// </summary>
    private sealed class QueryHalfPlane
    {
        /// <summary>The f32 query rows as <c>rope_qkv</c> writes them.</summary>
        public required TensorRef Rows { get; init; }

        /// <summary>The f32 bits of the attention's scale (<c>(float)SCALE</c>, the kernel's <c>FN_SCALE</c>).</summary>
        public required uint ScaleBits { get; init; }

        /// <summary>
        /// The steps whose query rows are f16, set by the attention's lowering; null (no step) when the attention does not take the f16
        /// rows (another kernel serves it, its rows are a copy, its launch is sliced). <c>rope_qkv</c> runs before the attention in the
        /// step, so its variants read this when they are selected, not when they are made.
        /// </summary>
        public Func<Bindings, bool>? Active { get; set; }
    }

    /// <summary>The cached attentions by the value they read as their queries (built on first use).</summary>
    private Dictionary<Value, List<Node>>? _queryReaders;

    /// <summary>The f32 bits the CUDA C++ attention kernels compute their scale macro to: <c>(float)(SCALE)</c> of the double literal.</summary>
    private static uint ScaleMacroBits(string scale)
        => BitConverter.SingleToUInt32Bits((float)double.Parse(scale, NumberStyles.Float, CultureInfo.InvariantCulture));

    /// <summary>
    /// The f16 query plane of <paramref name="queryRope"/>'s rows <paramref name="yq"/> (<c>rope_qkv</c>'s warp form, <paramref name="warp"/>),
    /// or null: CUDA with the hand-written attention kernels, <c>SHARPLIGHT_ROPE_Q16</c> not 0, the rows read only by one cached attention
    /// (no other node, not a segment output), dense f32 [T, HQ, D] rows of an even head size. Registers the plane for the attention's
    /// lowering, which decides the steps (<see cref="AddQueryHalfVariants"/>).
    /// </summary>
    private QueryHalfPlane? PlanQueryHalf(Node queryRope, TensorRef yq, bool warp)
    {
        if (!DiagnosticSwitches.RopeQueryHalf || !warp || DiagnosticSwitches.NativeAttention <= 0 || !_opt.Has(DeviceFeatures.NativeAttention)
            || !_compiler.CompilesCuda(_opt.Target))
        {
            return null;
        }

        var y = queryRope.Output;
        if (_segmentOutputs.Contains(y) || yq.Type != DataType.F32 || yq.Rank != 3 || !yq.IsDense || yq.Shape[2] % 2 != 0)
        {
            return null;
        }

        if (SoleQueryReader(y) is not { } attention)
        {
            return null;
        }

        var plane = new QueryHalfPlane { Rows = yq, ScaleBits = ScaleMacroBits(F(attention.Attributes.Get("scale", 1f))) };
        _queryHalfPlanes[attention] = plane;
        return plane;
    }

    /// <summary>
    /// The cached attention that alone reads <paramref name="y"/> in the segment, as its queries only; null when another node reads the
    /// value or the attention reads it as another input too.
    /// </summary>
    private Node? SoleQueryReader(Value y)
    {
        if (_queryReaders is null)
        {
            _queryReaders = [];
            foreach (var node in _seg.Nodes)
            {
                foreach (var input in node.Inputs)
                {
                    if (!_queryReaders.TryGetValue(input, out var list))
                    {
                        _queryReaders[input] = list = [];
                    }

                    list.Add(node);
                }
            }
        }

        return _queryReaders.TryGetValue(y, out var readers) && readers.Count == 1 && readers[0] is { Op.Name: "CachedAttention" } attention
               && attention.Inputs[0] == y && !attention.Inputs.Skip(1).Contains(y) ? attention : null;
    }

    /// <summary>
    /// The variants of <paramref name="plan"/>'s attention launch (<paramref name="variants"/>) with an <c>FN_Q16</c> twin before each of the
    /// <c>attn_prefill_native.cu</c> variants of <paramref name="native"/> (their twins: <paramref name="twins"/>), when <c>rope_qkv</c> may store
    /// the plan's query rows as f16 (<see cref="PlanQueryHalf"/>): the rows are the plan's queries as they are, and the step's launch selects
    /// one of those variants first while no other launch of the attention reads the queries (<paramref name="otherReaders"/>: the mixed
    /// step's decode launch). Sets the plane's steps to exactly those, so <c>rope_qkv</c> stores f16 rows when and only when they are read so.
    /// </summary>
    private List<KernelVariant> AddQueryHalfVariants(AttentionPlan plan, List<KernelVariant> variants, IReadOnlyList<KernelVariant> native,
        Func<KernelVariant, KernelVariant> twins, Func<Bindings, bool>? otherReaders)
    {
        if (native.Count == 0 || !_queryHalfPlanes.TryGetValue(plan.Node, out var plane))
        {
            return variants;
        }

        var q = plan.Q;
        var rows = plane.Rows;
        if (q.Buffer != rows.Buffer || q.ByteOffset != rows.ByteOffset || q.Type != DataType.F32 || q.Symbol != rows.Symbol
            || !q.Shape.SequenceEqual(rows.Shape) || !q.Strides.SequenceEqual(rows.Strides) || ScaleMacroBits(plan.Macros["SCALE"]) != plane.ScaleBits)
        {
            if (DiagnosticSwitches.RopeQkvDebug)
            {
                Console.Error.WriteLine($"f16 queries of {plan.Node.Output.Name}: the attention reads another view or scale");
            }

            return variants;
        }

        KernelVariant[] original = [.. variants];
        var halves = new KernelVariant?[original.Length];
        for (int i = 0; i < original.Length; i++)
        {
            if (native.Contains(original[i]))
            {
                halves[i] = twins(original[i]);
            }
        }

        // The launch runs only where the lowering's launch condition holds (#1926: a lookahead attention's plain launch serves the passes
        // without lookahead rows; its lookahead launch reads the f32 rows), so the rows are f16 only at those steps.
        var launched = _launchCondition;
        bool Active(Bindings b)
        {
            if ((launched is not null && !launched(b)) || (otherReaders is not null && otherReaders(b)))
            {
                return false;
            }

            for (int i = 0; i < original.Length; i++)
            {
                if (original[i].When(b))
                {
                    return halves[i] is not null;
                }
            }

            return false;
        }

        var result = new List<KernelVariant>(original.Length + native.Count);
        for (int i = 0; i < original.Length; i++)
        {
            if (halves[i] is { } half)
            {
                var when = original[i].When;
                result.Add(half with { When = b => when(b) && Active(b) });
            }

            result.Add(original[i]);
        }

        plane.Active = Active;
        return result;
    }
}
