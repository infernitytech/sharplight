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

    /// <summary><c>SHARPLIGHT_CPU_STATIC_INT8=0</c> keeps static int8 QDQ products on <see cref="MatMulOp"/> with separate quantization passes (A/B, #1794).</summary>
    private static readonly bool s_staticInt8 = FeatureToggles.ReadBool("SHARPLIGHT_CPU_STATIC_INT8") is not false;

    /// <summary>The matmuls lowered as <see cref="DynamicInt8MatMulOp"/> (<see cref="PlanDynamicInt8Products"/>).</summary>
    private readonly Dictionary<Node, DynamicInt8Plan> _dynamicInt8 = [];

    /// <summary>
    /// A planned dynamic int8 product: the f32 rows <paramref name="X"/> quantized with <paramref name="Scale"/> and
    /// <paramref name="ZeroPoint"/>, the codes' shift <paramref name="Shift"/> (the MatMulInteger's activation zero point; null: none) and
    /// the weight's int8 codes [<paramref name="N"/>, <paramref name="K"/>].
    /// </summary>
    /// <remarks>
    /// The Core pass <c>QuantizedProducts</c> (#1716) writes the products as <c>MatMul(Clip(Add(Round(Div(x, s)), z - 128), -128, 127), W₈)
    /// + (128 - z') · Σₖ W</c>; those plans have <paramref name="ZeroPointOffset"/> 128 (ZeroPoint is z - 128) and the correction <c>Add</c>
    /// as <paramref name="Correction"/>, which the op absorbs (it adds the same correction itself). Static int8 QDQ products (#1794,
    /// <c>MatMul(Clip(Round(Div(x, s)), -128, 127), W₈)</c>) have no <paramref name="ZeroPoint"/>, ZeroPointOffset 128 and
    /// <paramref name="FixedShift"/> 128 (no correction term).
    /// </remarks>
    private sealed record DynamicInt8Plan(Value X, Value Scale, Value? ZeroPoint, Value? Shift, sbyte[] Codes, long N, long K,
        float ZeroPointOffset = 0, Node? Correction = null, float FixedShift = 0);

    /// <summary>
    /// Finds the matmuls <c>MatMul(Clip(Add(Round(Div(x, s)), z), 0, 255) [- z'], W)</c> with one-element s, z (integer-valued), z' and a
    /// static f32 weight W [N, K] of integers in [-128, 127] (what the importer makes of DynamicQuantizeLinear → MatMulInteger), on tiers
    /// with exact integer tiles (<see cref="IntGemm.ExactProducts"/>), and absorbs the quantization nodes whose every reader is such a product.
    /// Static int8 QDQ products (<see cref="PlanStaticInt8"/>, #1794) are planned on every integer tile.
    /// </summary>
    private void PlanDynamicInt8Products()
    {
        if (DiagnosticSwitches.NoFusion || !_features.Contains(DeviceFeatures.IntDot) || !IntGemm.Enabled)
        {
            return;
        }

        bool dynamic = s_dynamicInt8 && IntGemm.ExactProducts;
        if (!dynamic && !s_staticInt8)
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
            if (w.Type == DataType.Q8_0)
            {
                if (dynamic)
                {
                    PlanRewrittenDynamicInt8(n, inSegment, weights, chains);
                }

                if (s_staticInt8 && !_dynamicInt8.ContainsKey(n))
                {
                    PlanStaticInt8(n, inSegment, weights, chains);
                }

                continue;
            }

            if (!dynamic || !IsStatic(w) || w.Type != DataType.F32 || w.Rank != 2 || !GraphFacts.IsFullyStatic(w.Shape) || w.Shape[1].Fixed % IntDot.BlockSize != 0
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

        // A Sub / the quantization chain is skipped where every reader of its output is a planned product (or an absorbed Sub); the
        // rewritten form's correction Add is part of its product, and the nodes computing the correction go with it when nothing else reads them.
        foreach (var (sub, _) in chains)
        {
            if (sub is not null && ReadOnlyBy(sub.Output, r => _dynamicInt8.ContainsKey(r)))
            {
                _absorbed.Add(sub);
            }
        }

        foreach (var plan in _dynamicInt8.Values)
        {
            if (plan.Correction is not { } correction)
            {
                continue;
            }

            _absorbed.Add(correction);
            var term = correction.Inputs[1];
            if (term.Producer is { Op.Name: "Mul" } mul && inSegment.Contains(mul) && ReadOnlyBy(mul.Output, r => r == correction))
            {
                _absorbed.Add(mul);
                if (mul.Inputs[0].Producer is { Op.Name: "Sub" } factor && inSegment.Contains(factor) && ReadOnlyBy(factor.Output, r => r == mul))
                {
                    _absorbed.Add(factor);
                }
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

    /// <summary>
    /// Plans a product of the Core pass's rewritten form (<see cref="DynamicInt8Plan"/>): <c>MatMul(c, W₈)</c> with c =
    /// <c>Clip(Add(Round(Div(x, s)), z₁₂₈), -128, 127)</c>, W₈ a Q8_0 weight [N, K] with unit block scales, whose sole reader is
    /// <c>Add(·, (128 - z') · Σₖ W)</c> (a <c>Mul(Sub(128, z'), Σₖ W)</c>) or <c>Add(·, 128 · Σₖ W)</c> (a constant) with exactly the
    /// weight's sums.
    /// </summary>
    private void PlanRewrittenDynamicInt8(Node n, HashSet<Node> inSegment, Dictionary<Value, sbyte[]?> weights, List<(Node? Sub, Node[] Chain)> chains)
    {
        var w = n.Inputs[1];
        if (!IsStatic(w) || w.Rank != 2 || !GraphFacts.IsFullyStatic(w.Shape) || w.Shape[1].Fixed % IntDot.BlockSize != 0
            || n.Inputs[0].Rank < 2 || !n.Inputs[0].Shape[-1].Equals(w.Shape[1])
            || DynamicCodes(n.Inputs[0], inSegment, -128f, 127f) is not { } quantization
            || SoleConsumer(n.Output) is not { Op.Name: "Add", Inputs.Length: 2 } add || add.Inputs[0] != n.Output || !add.Output.Shape.Equals(n.Output.Shape))
        {
            return;
        }

        if (!weights.TryGetValue(w, out var codes))
        {
            weights[w] = codes = UnitScaleQ8Codes(w);
        }

        if (codes is null)
        {
            return;
        }

        long rows = w.Shape[0].Fixed;
        long k = w.Shape[1].Fixed;
        var sums = new float[rows];
        for (long r = 0; r < rows; r++)
        {
            long sum = 0;
            for (long c = 0; c < k; c++)
            {
                sum += codes[r * k + c];
            }

            sums[r] = sum;
        }

        var term = add.Inputs[1];
        Value? shift;
        if (term.Kind == ValueKind.Constant && ConstantFloats(term) is { } constant && constant.Length == rows
            && constant.AsSpan().SequenceEqual(sums.Select(v => 128f * v).ToArray()))
        {
            shift = null;
        }
        else if (term.Producer is { Op.Name: "Mul", Inputs.Length: 2 } mul && inSegment.Contains(mul)
            && ConstantFloats(mul.Inputs[1]) is { } columnSums && columnSums.AsSpan().SequenceEqual(sums)
            && mul.Inputs[0].Producer is { Op.Name: "Sub", Inputs.Length: 2 } factor && inSegment.Contains(factor)
            && ConstantFloats(factor.Inputs[0]) is [128f] && IsOneElement(factor.Inputs[1]))
        {
            shift = factor.Inputs[1];
        }
        else
        {
            return;
        }

        _dynamicInt8[n] = new DynamicInt8Plan(quantization.X, quantization.Scale, quantization.ZeroPoint, shift, codes, rows, k, 128f, add);
        chains.Add((null, quantization.Chain));
    }

    /// <summary>
    /// Plans a static int8 QDQ product (#1794): <c>MatMul(c, W₈)</c> with c = <c>Clip(Round(Div(x, s)), -128, 127)</c> (what Core
    /// <c>QuantizedProducts</c> leaves of an activation QuantizeLinear in front of a product, #1692) and W₈ a static Q8_0 weight [N, K]
    /// with unit block scales. The op computes the codes while packing (activation scale 1), so the f32 codes are never written.
    /// </summary>
    private void PlanStaticInt8(Node n, HashSet<Node> inSegment, Dictionary<Value, sbyte[]?> weights, List<(Node? Sub, Node[] Chain)> chains)
    {
        var w = n.Inputs[1];
        if (!IsStatic(w) || w.Rank != 2 || !GraphFacts.IsFullyStatic(w.Shape) || w.Shape[1].Fixed % IntDot.BlockSize != 0
            || n.Inputs[0].Rank < 2 || !n.Inputs[0].Shape[-1].Equals(w.Shape[1]) || StaticCodes(n.Inputs[0], inSegment) is not { } quantization)
        {
            return;
        }

        if (!weights.TryGetValue(w, out var codes))
        {
            weights[w] = codes = UnitScaleQ8Codes(w);
        }

        if (codes is null)
        {
            return;
        }

        _dynamicInt8[n] = new DynamicInt8Plan(quantization.X, quantization.Scale, null, null, codes, w.Shape[0].Fixed, w.Shape[1].Fixed, 128f, FixedShift: 128f);
        chains.Add((null, quantization.Chain));
    }

    /// <summary>
    /// For codes = <c>Clip(Round(Div(x, s)), -128, 127)</c> in this segment, with a one-element s and each inner node read only by the next:
    /// x, s and the nodes Div, Round, Clip; else null.
    /// </summary>
    private (Value X, Value Scale, Node[] Chain)? StaticCodes(Value codes, HashSet<Node> inSegment)
    {
        if (codes.Type != DataType.F32 || codes.Producer is not { Op.Name: "Clip" } clip || !inSegment.Contains(clip) || clip.Inputs.Length != 1
            || clip.Attributes.Get("min", float.NaN) != -128f || clip.Attributes.Get("max", float.NaN) != 127f
            || clip.Inputs[0].Producer is not { Op.Name: "Round" } round || round.Inputs[0].Producer is not { Op.Name: "Div" } div || div.Inputs.Length != 2)
        {
            return null;
        }

        var x = div.Inputs[0];
        var scale = div.Inputs[1];
        Node[] chain = [div, round, clip];
        if (!IsOneElement(scale) || x.Type != DataType.F32 || !x.Shape.Equals(codes.Shape) || !round.Output.Shape.Equals(codes.Shape)
            || !div.Output.Shape.Equals(codes.Shape) || chain.Any(c => !inSegment.Contains(c)) || SoleReader(div.Output) != round || SoleReader(round.Output) != clip)
        {
            return null;
        }

        return (x, scale, chain);
    }

    /// <summary>The f32 values of a constant, or null.</summary>
    private static float[]? ConstantFloats(Value v)
        => v.Kind == ValueKind.Constant && v.Type == DataType.F32 && v.ConstantData is { } data ? MemoryMarshal.Cast<byte, float>(data).ToArray() : null;

    /// <summary>The int8 codes [N, K] of a static Q8_0 weight whose every block scale is 1, else null.</summary>
    private static sbyte[]? UnitScaleQ8Codes(Value w)
    {
        if (w.Kind != ValueKind.Weight || w.Weight is not { InputOrder: null, Codebook: null, ScaleRowBlock: 0 } info || info.Type != DataType.Q8_0)
        {
            return null;
        }

        using var pooled = info.ReadPooled();
        var bytes = pooled.Span;
        int blockBytes = (int)DataType.Q8_0.ByteSize(DataType.Q8_0.BlockSize);
        long blocks = bytes.Length / blockBytes;
        var codes = new sbyte[blocks * DataType.Q8_0.BlockSize];
        ushort one = BitConverter.HalfToUInt16Bits((Half)1f);
        for (int b = 0; b < blocks; b++)
        {
            int at = b * blockBytes;
            if ((ushort)(bytes[at] | (bytes[at + 1] << 8)) != one)
            {
                return null;
            }

            for (int i = 0; i < DataType.Q8_0.BlockSize; i++)
            {
                codes[b * DataType.Q8_0.BlockSize + i] = (sbyte)bytes[at + 2 + i];
            }
        }

        return codes;
    }

    /// <summary>Whether <paramref name="v"/> is no segment output and every reader in this segment satisfies <paramref name="reader"/>.</summary>
    private bool ReadOnlyBy(Value v, Func<Node, bool> reader)
        => !_segment.Outputs.Contains(v) && _consumers.TryGetValue(v, out var list) && list.All(reader);

    /// <summary>
    /// For codes = <c>Clip(Add(Round(Div(x, s)), z), 0, 255)</c> (either Add order) in this segment, with one-element s and z, z integer-valued
    /// and each inner node read only by the next: x, s, z and the nodes Div, Round, Add, Clip; else null.
    /// </summary>
    private (Value X, Value Scale, Value ZeroPoint, Node[] Chain)? DynamicCodes(Value codes, HashSet<Node> inSegment, float lo = 0f, float hi = 255f)
    {
        if (codes.Type != DataType.F32 || codes.Producer is not { Op.Name: "Clip" } clip || !inSegment.Contains(clip) || clip.Inputs.Length != 1
            || clip.Attributes.Get("min", float.NaN) != lo || clip.Attributes.Get("max", float.NaN) != hi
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
        if (!IsOneElement(zeroPoint) || !QuantizedProducts.IsIntegerValued(zeroPoint) || !IsOneElement(scale) || x.Type != DataType.F32 || !x.Shape.Equals(codes.Shape)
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
        var zeroPoint = plan.ZeroPoint is null ? null : Ref(plan.ZeroPoint);
        var shift = plan.Shift is null ? null : Ref(plan.Shift);
        var y = NewDense(n.Output);
        _refs[n.Output] = y;
        // The rewritten form's correction Add (absorbed: the op adds the correction itself) gives the product the readers below see.
        var product = n.Output;
        if (plan.Correction is { } correction)
        {
            product = correction.Output;
            _refs[product] = y;
        }

        var scales = new List<DynamicInt8MatMulOp.ColumnSource>();
        var biases = new List<DynamicInt8MatMulOp.ColumnSource>();
        var postScales = new List<DynamicInt8MatMulOp.ColumnSource>();
        var requants = new List<DynamicInt8MatMulOp.ColumnSource>();
        float requantLo = -128f;
        float requantHi = 127f;
        OutputEpilogue? epilogue;
        if (SoleConsumer(product) is { Op.Name: "Mul" } mul && ColumnVector(mul, product, plan.N) is { } columnScale)
        {
            // Scale, then optionally a requantization (the output QDQ of a static file), the bias and a second scale (DINOv2's layer
            // scale), then the usual epilogue (residual, activation).
            scales.Add(columnScale);
            _absorbed.Add(mul);
            _refs[mul.Output] = y;
            Value? current = mul.Output;
            if (s_staticInt8 && RequantChain(current, plan.N, 0) is { } requant)
            {
                requants.Add(requant.Scale);
                (requantLo, requantHi) = (requant.Lo, requant.Hi);
                foreach (var node in requant.Nodes)
                {
                    _absorbed.Add(node);
                    _refs[node.Output] = y;
                }

                current = requant.Nodes[^1].Output;
            }
            else if (s_staticInt8 && SliceRequants(current, plan.N) is { } sliced)
            {
                // A merged q / k / v product scaled as a whole, whose column Slices each requantize and add their bias (static QDQ files).
                foreach (var (slice, rq, sliceAdd, sliceBias) in sliced)
                {
                    LowerSlice(slice);
                    _absorbed.Add(slice);
                    var view = _refs[slice.Output];
                    requants.Add(rq.Scale);
                    (requantLo, requantHi) = (rq.Lo, rq.Hi);
                    foreach (var node in rq.Nodes)
                    {
                        _absorbed.Add(node);
                        _refs[node.Output] = view;
                    }

                    if (sliceAdd is not null)
                    {
                        biases.Add(sliceBias!.Value);
                        _absorbed.Add(sliceAdd);
                        _refs[sliceAdd.Output] = view;
                    }
                }

                current = null;
            }

            if (current is not null && SoleConsumer(current) is { Op.Name: "Add" } add && ColumnVector(add, current, plan.N) is { } bias)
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

            epilogue = current is null ? null : AbsorbEpilogue(current, y, columnBias: biases.Count == 0);
        }
        else if ((s_staticInt8 && SliceScales(product, plan.N, requant: true) is { } requantSlices && UniformRequant(requantSlices.Scaled) ? requantSlices : SliceScales(product, plan.N))
            is { } slices)
        {
            epilogue = null;
            foreach (var slice in slices.Slices)
            {
                LowerSlice(slice);
                _absorbed.Add(slice);
            }

            foreach (var (slice, sliceMul, scaleSource, add, biasSource, requant) in slices.Scaled)
            {
                var view = _refs[slice.Output];
                scales.Add(scaleSource);
                _absorbed.Add(sliceMul);
                _refs[sliceMul.Output] = view;
                if (requant is { } rq)
                {
                    requants.Add(rq.Scale);
                    (requantLo, requantHi) = (rq.Lo, rq.Hi);
                    foreach (var node in rq.Nodes)
                    {
                        _absorbed.Add(node);
                        _refs[node.Output] = view;
                    }
                }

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
            epilogue = AbsorbEpilogue(product, y, columnBias: true);
        }

        var op = new DynamicInt8MatMulOp(x, scale, zeroPoint, shift, plan.Codes, plan.N, plan.K, y, [.. scales], [.. biases], [.. postScales], epilogue,
            plan.ZeroPointOffset, plan.FixedShift, [.. requants], requantLo, requantHi);
        var touched = new List<TRef?> { x, scale, zeroPoint, shift, y, epilogue?.ColumnBias, epilogue?.Residual };
        touched.AddRange(scales.Select(s => s.Values));
        touched.AddRange(requants.Select(s => s.Values));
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
    /// <remarks>With <paramref name="requant"/>, a requantization (<see cref="RequantChain"/>) between a Slice's scale and bias is part of it.</remarks>
    private (List<Node> Slices, List<SliceScale> Scaled)? SliceScales(Value v, long columns, bool requant = false)
    {
        var slices = new List<Node>();
        var scaled = new List<SliceScale>();
        return CollectSliceScales(v, 0, new bool[columns], slices, scaled, 3, requant) ? (slices, scaled) : null;
    }

    /// <summary>A scaled column Slice of <see cref="SliceScales"/>: its scale Mul, optional requantization and optional bias Add with their sources.</summary>
    private readonly record struct SliceScale(Node Slice, Node Mul, DynamicInt8MatMulOp.ColumnSource Scale, Node? Add, DynamicInt8MatMulOp.ColumnSource? Bias,
        Requant? Requant = null);

    /// <summary>
    /// A requantization <c>Mul(Clip(Round(Div(v, q)), lo, hi), q)</c> of a product's scaled columns (the output QuantizeLinear →
    /// DequantizeLinear of a static QDQ file): its nodes (Div, Round, Clip, Mul), the column source of q and the clip bounds.
    /// </summary>
    private readonly record struct Requant(Node[] Nodes, DynamicInt8MatMulOp.ColumnSource Scale, float Lo, float Hi);

    /// <summary>
    /// The requantization (<see cref="Requant"/>) reading <paramref name="v"/> [.., <paramref name="columns"/>] (columns from
    /// <paramref name="start"/> of the product), each node the sole reader of the previous one, q one value or a vector over the columns
    /// used by both the Div and the Mul; else null.
    /// </summary>
    private Requant? RequantChain(Value v, long columns, long start)
    {
        if (SoleConsumer(v) is not { Op.Name: "Div", Inputs.Length: 2 } div || div.Inputs[0] != v || _absorbed.Contains(div)
            || SoleConsumer(div.Output) is not { Op.Name: "Round", Inputs.Length: 1 } round || !round.Output.Shape.Equals(v.Shape)
            || SoleConsumer(round.Output) is not { Op.Name: "Clip", Inputs.Length: 1 } clip || !clip.Output.Shape.Equals(v.Shape)
            || SoleConsumer(clip.Output) is not { Op.Name: "Mul", Inputs.Length: 2 } mul || !mul.Output.Shape.Equals(v.Shape))
        {
            return null;
        }

        var q = div.Inputs[1];
        var other = mul.Inputs[0] == clip.Output ? mul.Inputs[1] : mul.Inputs[0];
        float lo = clip.Attributes.Get("min", float.NegativeInfinity);
        float hi = clip.Attributes.Get("max", float.PositiveInfinity);
        if (other != q || !float.IsFinite(lo) || !float.IsFinite(hi) || lo > hi || ColumnVector(div, v, columns, start) is not { } scale)
        {
            return null;
        }

        return new Requant([div, round, clip, mul], scale, lo, hi);
    }

    /// <summary>
    /// When every reader of <paramref name="v"/> [.., <paramref name="columns"/>] (a product scaled as a whole) is a <c>Slice</c> of disjoint
    /// column ranges whose sole reader is a requantization (<see cref="RequantChain"/>, all with the same clip bounds), optionally followed by
    /// a bias <c>Add</c>: per Slice its nodes and sources; else null.
    /// </summary>
    private List<(Node Slice, Requant Requant, Node? Add, DynamicInt8MatMulOp.ColumnSource? Bias)>? SliceRequants(Value v, long columns)
    {
        if (_segment.Outputs.Contains(v) || !_consumers.TryGetValue(v, out var readers) || readers.Count == 0)
        {
            return null;
        }

        var covered = new bool[columns];
        var result = new List<(Node, Requant, Node?, DynamicInt8MatMulOp.ColumnSource?)>();
        foreach (var slice in readers)
        {
            if (slice.Op.Name != "Slice" || slice.Inputs.Length != 1 || _absorbed.Contains(slice))
            {
                return null;
            }

            int axis = slice.Attributes.Get<int>("axis");
            long start = slice.Attributes.Get<long>("start");
            long length = slice.Attributes.Get<long>("length");
            if ((axis < 0 ? axis + v.Rank : axis) != v.Rank - 1 || start < 0 || length <= 0 || start + length > columns
                || RequantChain(slice.Output, length, start) is not { } rq || (result.Count > 0 && (rq.Lo != result[0].Item2.Lo || rq.Hi != result[0].Item2.Hi)))
            {
                return null;
            }

            for (long j = start; j < start + length; j++)
            {
                if (covered[j])
                {
                    return null;
                }

                covered[j] = true;
            }

            var requantized = rq.Nodes[^1].Output;
            Node? add = null;
            DynamicInt8MatMulOp.ColumnSource? bias = null;
            if (SoleConsumer(requantized) is { Op.Name: "Add" } a && a.Inputs.Length == 2 && a.Output.Shape.Equals(requantized.Shape)
                && ColumnVector(a, requantized, length, start) is { } b)
            {
                add = a;
                bias = b;
            }

            result.Add((slice, rq, add, bias));
        }

        return result;
    }

    /// <summary>Whether every Slice has a requantization with the same clip bounds (the op has one pair), or none has one.</summary>
    private static bool UniformRequant(List<SliceScale> scaled)
        => scaled.All(s => s.Requant is null)
            || scaled.All(s => s.Requant is { } r && r.Lo == scaled[0].Requant!.Value.Lo && r.Hi == scaled[0].Requant!.Value.Hi);

    private bool CollectSliceScales(Value v, long offset, bool[] covered, List<Node> slices, List<SliceScale> scaled, int depth, bool requant)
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
                if (depth > 0 && CollectSliceScales(slice.Output, start, covered, slices, scaled, depth - 1, requant))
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

            var scaledOutput = mul.Output;
            Requant? rq = requant ? RequantChain(scaledOutput, length, start) : null;
            if (rq is { } r)
            {
                scaledOutput = r.Nodes[^1].Output;
            }

            Node? add = null;
            DynamicInt8MatMulOp.ColumnSource? bias = null;
            if (SoleConsumer(scaledOutput) is { Op.Name: "Add" } a && a.Inputs.Length == 2 && a.Output.Shape.Equals(scaledOutput.Shape)
                && ColumnVector(a, scaledOutput, length, start) is { } b)
            {
                add = a;
                bias = b;
            }

            scaled.Add(new SliceScale(slice, mul, scale, add, bias, rq));
        }

        return true;
    }
}
