using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// A causal conv1d whose output feeds a gated delta rule's q and k through views only (<see cref="PlanConvQkPlanes"/>): the
    /// rule, the view nodes from the conv output to q's and k's sources (in order), and whether nothing but the rule reads the q / k
    /// channels, so that the conv may leave out their f32 outputs where the chunked form serves the rows.
    /// </summary>
    private readonly record struct ConvQkTarget(Node Delta, Node[] QViews, Node[] KViews, bool SkipF32);

    /// <summary>Convs that write their delta rule's q / k planes, by conv node (planned in <see cref="FormUnits"/>).</summary>
    private readonly Dictionary<Node, ConvQkTarget> _convQkTargets = [];

    /// <summary>
    /// The q / k operand planes a conv wrote for a delta rule (by rule node): q's and k's views of the conv output as the conv saw
    /// them, the steps for which it wrote them, and whether it left out their f32 rows for the chunked runs.
    /// </summary>
    private readonly Dictionary<Node, (TensorRef Q, TensorRef K, Func<Bindings, bool> Written, bool SkipF32)> _convQkWritten = [];

    /// <summary>
    /// Finds the gated delta rules whose q and k are views (slices and reshapes, before the absorbed L2 norms and head repeats) of
    /// a causal conv1d's output (#1117: Qwen3.5 / Qwen3-Next / GigaChat4 linear attention). Their token-parallel conv then
    /// L2-normalizes q and k and writes the chunked form's f16 planes itself (<c>QK_PLANES</c> in recurrent.slang), so the
    /// <c>delta_chunk_qk</c> launch, which re-read the conv's f32 q / k, goes away.
    /// </summary>
    private void PlanConvQkPlanes(Dictionary<Value, List<Node>> consumers)
    {
        if (!DiagnosticSwitches.ConvQkPlanes || !DiagnosticSwitches.Conv1dParallel)
        {
            return;
        }

        bool SingleUse(Value v) => consumers.TryGetValue(v, out var readers) && readers.Count == 1 && !_segmentOutputs.Contains(v);

        foreach (var delta in _seg.Nodes)
        {
            if (delta.Op.Name != "GatedDeltaRule" || RecurrentRollback.IsRollbackForm(delta) || delta.Inputs[3].Shape.Rank != 2
                || delta.Inputs[4].Shape.Rank != 2 || delta.Attributes.Get("rule", "delta") != "delta")
            {
                continue;
            }

            var qViews = ConvViews(DeltaOperandSource(delta, 0), out var convQ);
            var kViews = ConvViews(DeltaOperandSource(delta, 1), out var convK);
            if (qViews is null || kViews is null || convQ is null || convQ != convK || RecurrentRollback.IsRollbackForm(convQ)
                || _convQkTargets.ContainsKey(convQ) || _segmentOutputs.Contains(convQ.Output))
            {
                continue;
            }

            // The f32 q / k rows may be left out when only these views read them: the conv output's readers are q's, k's and v's
            // first views, and every view of the q / k chains has one reader.
            var vViews = ConvViews(delta.Inputs[2], out var convV);
            bool skip = convV == convQ && vViews is { Length: > 0 } && qViews.Length > 0 && kViews.Length > 0
                        && consumers.TryGetValue(convQ.Output, out var readers)
                        && readers.All(r => r == qViews[0] || r == kViews[0] || r == vViews[0])
                        && qViews.Concat(kViews).All(view => SingleUse(view.Output));
            _convQkTargets[convQ] = new ConvQkTarget(delta, qViews, kViews, skip);
        }
    }

    /// <summary>The value a delta rule reads as q (<paramref name="slot"/> 0) or k (1) once absorbed L2 norms and head repeats are left out (as <see cref="LowerDeltaRule"/>).</summary>
    private Value DeltaOperandSource(Node delta, int slot)
    {
        var input = delta.Inputs[slot];
        bool grouped = _groupedKeyHeads.ContainsKey(delta.Inputs[0]) && _groupedKeyHeads.ContainsKey(delta.Inputs[1]);
        return _absorbedNorms.GetValueOrDefault(input)?.Inputs[0] ?? (grouped ? _groupedKeyHeads[input].Source : null) ?? input;
    }

    /// <summary>
    /// The slice / reshape nodes from a causal conv1d's output to <paramref name="value"/> (in order; empty when it is the output
    /// itself), with the conv in <paramref name="conv"/>; null when <paramref name="value"/> is not such a view.
    /// </summary>
    private static Node[]? ConvViews(Value value, out Node? conv)
    {
        var views = new List<Node>();
        var v = value;
        while (v.Producer is { Op.Name: "Slice" or "Reshape" } view)
        {
            views.Add(view);
            v = view.Inputs[0];
        }

        conv = v.Producer is { Op.Name: "CausalConv1d" } c && c.Outputs.Length == 1 ? c : null;
        views.Reverse();
        return conv is null ? null : [.. views];
    }

    /// <summary>The view <paramref name="views"/> make of the conv output <paramref name="y"/> (as <see cref="LowerNodeOp"/> lowers them), or null.</summary>
    private TensorRef? ReplayViews(TensorRef y, Node[] views)
    {
        var r = y;
        foreach (var view in views)
        {
            if (view.Op.Name == "Slice")
            {
                r = view.Inputs[0].Shape[0].IsSymbolic && view.Attributes.Get<int>("axis") == 0
                    ? r with { Shape = BoundShape(view.Output.Shape), Symbol = view.Output.Shape.Symbol }
                    : ViewSlice(r, view.Attributes);
                continue;
            }

            try
            {
                r = ViewReshape(r, BoundShape(view.Output.Shape), view.Output.Shape.Symbol);
            }
            catch (NotSupportedException)
            {
                return null;
            }
        }

        return r;
    }

    /// <summary>
    /// The macros and plane tensor of a conv that writes its delta rule's q / k planes (<see cref="PlanConvQkPlanes"/>), or null
    /// when the shapes do not allow it: q and k [T, HK, DK] rows of the dense conv output with DK a multiple of 32 (one workgroup
    /// of DK threads per head) and heads starting at multiples of DK, and the rule taking the chunked form.
    /// </summary>
    private (Dictionary<string, string> Macros, TensorRef Planes, ConvQkTarget Target, TensorRef Q, TensorRef K)? ConvQkPlanes(Node conv, TensorRef y)
    {
        if (!_convQkTargets.TryGetValue(conv, out var target) || y.Rank != 2 || !y.IsDense)
        {
            return null;
        }

        var q = ReplayViews(y, target.QViews);
        var k = ReplayViews(y, target.KViews);
        long channels = y.Shape[1];
        bool Fits(TensorRef? r) => r is { Rank: 3 } t && t.Buffer == y.Buffer && t.Strides[0] == channels && t.Strides[1] == t.Shape[2] && t.Strides[2] == 1
                                   && (t.ByteOffset - y.ByteOffset) % 4 == 0 && (t.ByteOffset - y.ByteOffset) / 4 % t.Shape[2] == 0;
        if (!Fits(q) || !Fits(k) || q!.Shape[1] != k!.Shape[1] || q.Shape[2] != k.Shape[2] || q.Shape[0] != k.Shape[0])
        {
            return null;
        }

        long hk = q.Shape[1];
        long dk = q.Shape[2];
        var vShape = target.Delta.Inputs[2].Shape;
        if (dk % 32 != 0 || dk > 1024 || vShape.Rank != 3 || vShape[2].IsSymbolic || ChunkedDeltaPlan(dk, vShape[2].Fixed, values: target.Delta.Inputs[2]) is not { } plan)
        {
            return null;
        }

        var norms = new[] { _absorbedNorms.GetValueOrDefault(target.Delta.Inputs[0]), _absorbedNorms.GetValueOrDefault(target.Delta.Inputs[1]) };
        long scratchRows = q.Shape[0] + DeltaChunkRows;
        var planes = DeltaChunkQkPlanes(plan.Parts, scratchRows, hk, dk);
        int chunkMin = Math.Max(1, DiagnosticSwitches.DeltaChunkMinRows);
        var macros = Macros([("QK_PLANES", true), ("CONV_NT", dk), ("Q_C0", (q.ByteOffset - y.ByteOffset) / 4), ("K_C0", (k.ByteOffset - y.ByteOffset) / 4),
            ("HK", hk), ("DK", dk), ("PARTS", plan.Parts), ("SROWS", scratchRows),
            ("NORM_Q", norms[0] is not null), ("EPS_Q", norms[0]?.Attributes.Get<float>("eps") ?? 0f),
            ("NORM_K", norms[1] is not null), ("EPS_K", norms[1]?.Attributes.Get<float>("eps") ?? 0f),
            ("QK_F32_ROWS", target.SkipF32 ? chunkMin : 0)]);
        return (macros, planes, target, q, k);
    }

    /// <summary>
    /// The q / k planes of the chunked delta rule (<c>qk</c> in chunked.slang, at the start of the shared scratch) for
    /// <paramref name="scratchRows"/> rows of <paramref name="hk"/> heads of <paramref name="dk"/> values in <paramref name="parts"/> parts.
    /// </summary>
    private TensorRef DeltaChunkQkPlanes(int parts, long scratchRows, long hk, long dk)
    {
        long qkBytes = Align256(parts * 2L * scratchRows * hk * dk * 2);
        _deltaChunkScratch ??= NewBuffer(BufferKind.Activations, "delta-chunk", 0);
        _deltaChunkScratch.Bytes = Math.Max(_deltaChunkScratch.Bytes, qkBytes);
        return new TensorRef(_deltaChunkScratch, 0, DataType.F16, [qkBytes / 2], [1], null);
    }

    /// <summary>
    /// The steps for which the conv producing <paramref name="q"/> and <paramref name="k"/> of delta rule <paramref name="delta"/>
    /// wrote the chunked form's q / k planes (null: <c>delta_chunk_qk</c> writes them at every step). Throws when the conv left
    /// out f32 rows the rule's views do not match (a planning error: the token-by-token kernel would read unwritten rows).
    /// </summary>
    private Func<Bindings, bool>? ConvWroteQkPlanes(Node delta, TensorRef q, TensorRef k, bool chunked)
    {
        if (!_convQkWritten.TryGetValue(delta, out var written))
        {
            return null;
        }

        static bool Same(TensorRef a, TensorRef b) => a.Buffer == b.Buffer && a.ByteOffset == b.ByteOffset && a.Strides.SequenceEqual(b.Strides)
                                                      && a.Shape.SequenceEqual(b.Shape);
        if (chunked && Same(written.Q, q) && Same(written.K, k))
        {
            return written.Written;
        }

        if (written.SkipF32)
        {
            throw new InvalidOperationException($"GatedDeltaRule {delta.Output.Name}: its conv left out the f32 q / k rows, but the rule does not read the conv's planes.");
        }

        return null;
    }
}
