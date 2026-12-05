using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

// Dynamically quantized products (#1714): ONNX DynamicQuantizeLinear → MatMulInteger → scale Mul → bias Add, as the importer writes them
// (Div, Round, Add, Clip, Sub, an f32 MatMul of integers, Mul, Add), lowered to one DynamicInt8MatMulOp.
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary><c>SHARPLIGHT_CPU_DYNAMIC_INT8=0</c> keeps dynamically quantized products on the decomposed f32 graph (A/B, #1714).</summary>
    private static readonly bool s_dynamicInt8 = FeatureToggles.ReadBool("SHARPLIGHT_CPU_DYNAMIC_INT8") is not false;

    /// <summary>The matmuls lowered as <see cref="DynamicInt8MatMulOp"/> (<see cref="PlanDynamicInt8Products"/>).</summary>
    private readonly Dictionary<Node, DynamicInt8Plan> _dynamicInt8 = [];

    /// <summary>
    /// A planned dynamic int8 product: the f32 rows <paramref name="X"/> quantized with <paramref name="Scale"/> and
    /// <paramref name="ZeroPoint"/>, the codes' shift <paramref name="Shift"/> (the MatMulInteger's activation zero point; null: none) and
    /// the weight's int8 codes [<paramref name="N"/>, <paramref name="K"/>].
    /// </summary>
    private sealed record DynamicInt8Plan(Value X, Value Scale, Value ZeroPoint, Value? Shift, sbyte[] Codes, long N, long K);

    /// <summary>
    /// Finds the matmuls <c>MatMul(Clip(Add(Round(Div(x, s)), z), 0, 255) [- z'], W)</c> with one-element s, z (integer-valued), z' and a
    /// static f32 weight W [N, K] of integers in [-128, 127] (what the importer makes of DynamicQuantizeLinear → MatMulInteger), on tiers
    /// with exact integer tiles (<see cref="IntGemm.ExactProducts"/>), and absorbs the quantization nodes whose every reader is such a product.
    /// </summary>
    private void PlanDynamicInt8Products()
    {
        if (!s_dynamicInt8 || DiagnosticSwitches.NoFusion || !_features.Contains(DeviceFeatures.IntDot) || !IntGemm.Enabled || !IntGemm.ExactProducts)
        {
            return;
        }

        var inSegment = _segment.Nodes.ToHashSet();
        var weights = new Dictionary<Value, sbyte[]?>();
        var chains = new List<(Node? Sub, Node[] Chain)>();
        foreach (var n in _segment.Nodes)
        {
            if (n.Op.Name != "MatMul" || n.Inputs.Length != 2 || n.Outputs.Length != 1 || n.Writes.Length > 0 || n.Output.Type != DataType.F32)
            {
                continue;
            }

            var w = n.Inputs[1];
            if (!IsStatic(w) || w.Type != DataType.F32 || w.Rank != 2 || !GraphFacts.IsFullyStatic(w.Shape) || w.Shape[1].Fixed % IntDot.BlockSize != 0
                || n.Inputs[0].Rank < 2 || !n.Inputs[0].Shape[-1].Equals(w.Shape[1]))
            {
                continue;
            }

            var codes = n.Inputs[0];
            Node? sub = null;
            Value? shift = null;
            if (codes.Producer is { Op.Name: "Sub" } s && inSegment.Contains(s) && s.Inputs.Length == 2 && IsOneElement(s.Inputs[1])
                && s.Output.Shape.Equals(s.Inputs[0].Shape))
            {
                sub = s;
                shift = s.Inputs[1];
                codes = s.Inputs[0];
            }

            if (DynamicCodes(codes, inSegment) is not { } quantization)
            {
                continue;
            }

            if (!weights.TryGetValue(w, out var weightCodes))
            {
                weights[w] = weightCodes = Int8Codes(w);
            }

            if (weightCodes is null)
            {
                continue;
            }

            _dynamicInt8[n] = new DynamicInt8Plan(quantization.X, quantization.Scale, quantization.ZeroPoint, shift, weightCodes, w.Shape[0].Fixed, w.Shape[1].Fixed);
            chains.Add((sub, quantization.Chain));
        }

        // A Sub / the quantization chain is skipped where every reader of its output is a planned product (or an absorbed Sub).
        foreach (var (sub, _) in chains)
        {
            if (sub is not null && ReadOnlyBy(sub.Output, r => _dynamicInt8.ContainsKey(r)))
            {
                _absorbed.Add(sub);
            }
        }

        foreach (var (_, chain) in chains)
        {
            var clip = chain[^1];
            if (!_absorbed.Contains(clip) && ReadOnlyBy(clip.Output, r => _absorbed.Contains(r) || _dynamicInt8.ContainsKey(r)))
            {
                foreach (var node in chain)
                {
                    _absorbed.Add(node);
                }
            }
        }
    }

    /// <summary>Whether <paramref name="v"/> is no segment output and every reader in this segment satisfies <paramref name="reader"/>.</summary>
    private bool ReadOnlyBy(Value v, Func<Node, bool> reader)
        => !_segment.Outputs.Contains(v) && _consumers.TryGetValue(v, out var list) && list.All(reader);

    /// <summary>
    /// For codes = <c>Clip(Add(Round(Div(x, s)), z), 0, 255)</c> (either Add order) in this segment, with one-element s and z, z integer-valued
    /// and each inner node read only by the next: x, s, z and the nodes Div, Round, Add, Clip; else null.
    /// </summary>
    private (Value X, Value Scale, Value ZeroPoint, Node[] Chain)? DynamicCodes(Value codes, HashSet<Node> inSegment)
    {
        if (codes.Type != DataType.F32 || codes.Producer is not { Op.Name: "Clip" } clip || !inSegment.Contains(clip) || clip.Inputs.Length != 1
            || clip.Attributes.Get("min", float.NaN) != 0f || clip.Attributes.Get("max", float.NaN) != 255f
            || clip.Inputs[0].Producer is not { Op.Name: "Add" } add || add.Inputs.Length != 2)
        {
            return null;
        }

        int r = add.Inputs[0].Producer is { Op.Name: "Round" } ? 0 : 1;
        if (add.Inputs[r].Producer is not { Op.Name: "Round" } round || round.Inputs[0].Producer is not { Op.Name: "Div" } div || div.Inputs.Length != 2)
        {
            return null;
        }

        var zeroPoint = add.Inputs[1 - r];
        var x = div.Inputs[0];
        var scale = div.Inputs[1];
        Node[] chain = [div, round, add, clip];
        if (!IsOneElement(zeroPoint) || !IsIntegerValued(zeroPoint) || !IsOneElement(scale) || x.Type != DataType.F32 || !x.Shape.Equals(codes.Shape)
            || !round.Output.Shape.Equals(codes.Shape) || !div.Output.Shape.Equals(codes.Shape) || !add.Output.Shape.Equals(codes.Shape)
            || chain.Any(c => !inSegment.Contains(c)) || SoleReader(div.Output) != round || SoleReader(round.Output) != add || SoleReader(add.Output) != clip)
        {
            return null;
        }

        return (x, scale, zeroPoint, chain);
    }

    /// <summary>The only reader of <paramref name="v"/> in this segment when it is no segment output, else null.</summary>
    private Node? SoleReader(Value v)
        => !_segment.Outputs.Contains(v) && _consumers.TryGetValue(v, out var list) && list.Count == 1 ? list[0] : null;

    /// <summary>An f32 value of one element with a static shape.</summary>
    private static bool IsOneElement(Value v) => v.Type == DataType.F32 && GraphFacts.IsFullyStatic(v.Shape) && v.Shape.Elements() == 1;

    /// <summary>Whether <paramref name="v"/> holds integers: a <c>Round</c>, a <c>Clip</c> with integer bounds of one, or such a value reshaped.</summary>
    private static bool IsIntegerValued(Value v)
    {
        for (int depth = 0; depth < 8 && v.Producer is { } p; depth++)
        {
            switch (p.Op.Name)
            {
                case "Round":
                    return true;
                case "Reshape" or "Clip" when p.Inputs.Length == 1:
                    if (p.Op.Name == "Clip" && !(IsInteger(p.Attributes.Get("min", 0f)) && IsInteger(p.Attributes.Get("max", 0f))))
                    {
                        return false;
                    }

                    v = p.Inputs[0];
                    continue;
                default:
                    return false;
            }
        }

        return false;

        static bool IsInteger(float f) => float.IsFinite(f) && f == MathF.Round(f);
    }

    /// <summary>The values of a static f32 weight [N, K] as int8 codes when every one is an integer in [-128, 127], else null.</summary>
    private static sbyte[]? Int8Codes(Value w)
    {
        float[] values;
        if (w.Kind == ValueKind.Weight && w.Weight is { InputOrder: null, Codebook: null, ScaleRowBlock: 0 } info && info.Type == DataType.F32)
        {
            values = Models.WeightValues.ReadFloats(info);
        }
        else if (w.Kind == ValueKind.Constant && w.ConstantData is { } data)
        {
            values = MemoryMarshal.Cast<byte, float>(data).ToArray();
        }
        else
        {
            return null;
        }

        var codes = new sbyte[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            float v = values[i];
            if (!(v >= -128f && v <= 127f) || v != MathF.Round(v))
            {
                return null;
            }

            codes[i] = (sbyte)v;
        }

        return codes;
    }

    /// <summary>
    /// Lowers a planned product (<see cref="PlanDynamicInt8Products"/>) with its column scale and bias: the scale <c>Mul</c> it is the sole
    /// reader of, its bias <c>Add</c> and a second scale <c>Mul</c> (then the usual epilogue: residual, activation), or, after <see cref="Graph.Optimization.ProjectionMerge"/>, the
    /// <c>Slice</c>s over its columns, each read by its own scale <c>Mul</c> and optionally a constant bias <c>Add</c>.
    /// </summary>
    private void LowerDynamicInt8(Node n, DynamicInt8Plan plan)
    {
        var x = RowContig(RefF32(plan.X));
        var scale = Ref(plan.Scale);
        var zeroPoint = Ref(plan.ZeroPoint);
        var shift = plan.Shift is null ? null : Ref(plan.Shift);
        var y = NewDense(n.Output);
        _refs[n.Output] = y;
        var scales = new List<DynamicInt8MatMulOp.ColumnSource>();
        var biases = new List<DynamicInt8MatMulOp.ColumnSource>();
        var postScales = new List<DynamicInt8MatMulOp.ColumnSource>();
        OutputEpilogue? epilogue;
        if (SoleConsumer(n.Output) is { Op.Name: "Mul" } mul && ColumnVector(mul, n.Output, plan.N) is { } columnScale)
        {
            // Scale, then optionally the bias and a second scale (DINOv2's layer scale), then the usual epilogue (residual, activation).
            scales.Add(columnScale);
            _absorbed.Add(mul);
            _refs[mul.Output] = y;
            var current = mul.Output;
            if (SoleConsumer(current) is { Op.Name: "Add" } add && ColumnVector(add, current, plan.N) is { } bias)
            {
                biases.Add(bias);
                _absorbed.Add(add);
                _refs[add.Output] = y;
                current = add.Output;
                if (SoleConsumer(current) is { Op.Name: "Mul" } post && ColumnVector(post, current, plan.N) is { } postScale)
                {
                    postScales.Add(postScale);
                    _absorbed.Add(post);
                    _refs[post.Output] = y;
                    current = post.Output;
                }
            }

            epilogue = AbsorbEpilogue(current, y, columnBias: biases.Count == 0);
        }
        else if (SliceScales(n.Output, plan.N) is { } slices)
        {
            epilogue = null;
            foreach (var slice in slices.Slices)
            {
                LowerSlice(slice);
                _absorbed.Add(slice);
            }

            foreach (var (slice, sliceMul, scaleSource, add, biasSource) in slices.Scaled)
            {
                var view = _refs[slice.Output];
                scales.Add(scaleSource);
                _absorbed.Add(sliceMul);
                _refs[sliceMul.Output] = view;
                if (add is not null)
                {
                    biases.Add(biasSource!.Value);
                    _absorbed.Add(add);
                    _refs[add.Output] = view;
                }
            }
        }
        else
        {
            epilogue = AbsorbEpilogue(n.Output, y, columnBias: true);
        }

        var op = new DynamicInt8MatMulOp(x, scale, zeroPoint, shift, plan.Codes, plan.N, plan.K, y, [.. scales], [.. biases], [.. postScales], epilogue);
        var touched = new List<TRef?> { x, scale, zeroPoint, shift, y, epilogue?.ColumnBias, epilogue?.Residual };
        touched.AddRange(scales.Select(s => s.Values));
        touched.AddRange(biases.Select(b => b.Values));
        touched.AddRange(postScales.Select(s => s.Values));
        AddStep(op, Touched([.. touched]));
    }

    /// <summary>
    /// The other operand of <paramref name="mul"/> (which multiplies <paramref name="v"/>, [.., <paramref name="columns"/>]) as a column source
    /// over its <paramref name="columns"/> columns: a dense f32 vector of that many values over the last axis, or one value; else null.
    /// </summary>
    private DynamicInt8MatMulOp.ColumnSource? ColumnVector(Node mul, Value v, long columns, long start = 0)
    {
        if (mul.Inputs.Length != 2 || !mul.Output.Shape.Equals(v.Shape))
        {
            return null;
        }

        var other = mul.Inputs[0] == v ? mul.Inputs[1] : mul.Inputs[0];
        if (other == v || other.Type != DataType.F32 || !GraphFacts.IsFullyStatic(other.Shape) || other.Rank > v.Rank)
        {
            return null;
        }

        long elements = other.Shape.Elements();
        bool broadcast = elements == 1;
        if (!broadcast && (elements != columns || other.Shape[-1].Fixed != columns))
        {
            return null;
        }

        if (!LoweredEarly(other, 4))
        {
            return null;
        }

        var r = Ref(other);
        return r.IsDense ? new DynamicInt8MatMulOp.ColumnSource(r, start, columns, broadcast) : null;
    }

    /// <summary>
    /// Whether <paramref name="v"/> has a buffer by now: it is static, a segment input or already lowered, or it is a small value (a column
    /// vector, at most 64 Ki elements) whose producer in this segment can be lowered now, ahead of its place (its inputs, up to
    /// <paramref name="depth"/> producers back, likewise). The scale vectors <c>Mul(s, w_scale)</c> of the importer may follow the product.
    /// </summary>
    private bool LoweredEarly(Value v, int depth)
    {
        if (_refs.ContainsKey(v) || IsStatic(v) || v.Producer is not { } p || !_segment.Nodes.Contains(p))
        {
            return true;
        }

        if (depth == 0 || _absorbed.Contains(p) || p.Writes.Length > 0 || p.Outputs.Length != 1 || !GraphFacts.IsFullyStatic(v.Shape) || v.Shape.Elements() > 1 << 16)
        {
            return false;
        }

        foreach (var input in p.Inputs)
        {
            if (!LoweredEarly(input, depth - 1))
            {
                return false;
            }
        }

        Lower(p, _device);
        _absorbed.Add(p);
        return _refs.ContainsKey(v);
    }

    /// <summary>
    /// When every reader of <paramref name="v"/> [.., <paramref name="columns"/>] is a <c>Slice</c> of disjoint column ranges (or a Slice
    /// read only by such Slices, as after merging a merged product again) whose sole reader is a scale <c>Mul</c> (<see cref="ColumnVector"/>),
    /// optionally followed by a bias <c>Add</c> as its sole reader: every Slice (parents first) and per scaled Slice its nodes and sources;
    /// else null.
    /// </summary>
    private (List<Node> Slices, List<SliceScale> Scaled)? SliceScales(Value v, long columns)
    {
        var slices = new List<Node>();
        var scaled = new List<SliceScale>();
        return CollectSliceScales(v, 0, new bool[columns], slices, scaled, 3) ? (slices, scaled) : null;
    }

    /// <summary>A scaled column Slice of <see cref="SliceScales"/>: its scale Mul and optional bias Add with their sources.</summary>
    private readonly record struct SliceScale(Node Slice, Node Mul, DynamicInt8MatMulOp.ColumnSource Scale, Node? Add, DynamicInt8MatMulOp.ColumnSource? Bias);

    private bool CollectSliceScales(Value v, long offset, bool[] covered, List<Node> slices, List<SliceScale> scaled, int depth)
    {
        if (_segment.Outputs.Contains(v) || !_consumers.TryGetValue(v, out var readers) || readers.Count == 0)
        {
            return false;
        }

        foreach (var slice in readers)
        {
            if (slice.Op.Name != "Slice" || slice.Inputs.Length != 1 || _absorbed.Contains(slice))
            {
                return false;
            }

            int axis = slice.Attributes.Get<int>("axis");
            long start = offset + slice.Attributes.Get<long>("start");
            long length = slice.Attributes.Get<long>("length");
            if ((axis < 0 ? axis + v.Rank : axis) != v.Rank - 1 || start < offset || length <= 0 || start + length > covered.Length)
            {
                return false;
            }

            slices.Add(slice);
            if (SoleConsumer(slice.Output) is not { Op.Name: "Mul" } mul || ColumnVector(mul, slice.Output, length, start) is not { } scale)
            {
                if (depth > 0 && CollectSliceScales(slice.Output, start, covered, slices, scaled, depth - 1))
                {
                    continue;
                }

                return false;
            }

            for (long j = start; j < start + length; j++)
            {
                if (covered[j])
                {
                    return false;
                }

                covered[j] = true;
            }

            Node? add = null;
            DynamicInt8MatMulOp.ColumnSource? bias = null;
            if (SoleConsumer(mul.Output) is { Op.Name: "Add" } a && a.Inputs.Length == 2 && a.Output.Shape.Equals(mul.Output.Shape)
                && ColumnVector(a, mul.Output, length, start) is { } b)
            {
                add = a;
                bias = b;
            }

            scaled.Add(new SliceScale(slice, mul, scale, add, bias));
        }

        return true;
    }
}
