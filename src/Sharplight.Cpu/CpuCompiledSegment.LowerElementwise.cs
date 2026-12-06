using Sharplight.Graph;

namespace Sharplight.Cpu;

// Elementwise, row-wise and select ops.
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary><c>SHARPLIGHT_CPU_FAKE_QUANT=0</c> keeps fake-quantization chains as separate elementwise ops (A/B, #1794).</summary>
    private static readonly bool s_fakeQuant = Runtime.FeatureToggles.ReadBool("SHARPLIGHT_CPU_FAKE_QUANT") is not false;

    private void LowerUnary(Node n, UnaryKind kind)
    {
        if (CpuOpSupport.IsIntegerElementwise(n))
        {
            LowerInteger(n);
            return;
        }

        var (scale, bias) = UnaryParameters(kind, n.Attributes);
        if (TryChannelsLastElementwise(n, [RefF32(n.Inputs[0])], out var cl, out var flatIn, out var flatOut))
        {
            AddStep(new UnaryOp(kind, flatIn[0], flatOut, scale, bias), flatIn[0], flatOut);
            _refs[n.Output] = cl;
            return;
        }

        if (TryPermutedUnary(n, RefF32(n.Inputs[0]), kind, scale, bias))
        {
            return;
        }

        var x = RowContig(RefF32(n.Inputs[0]));
        var y = NewDense(n.Output);
        AddStep(new UnaryOp(kind, x, y, scale, bias), x, y);
        _refs[n.Output] = y;
    }

    /// <summary>The two <see cref="UnaryOp"/> parameters of a unary node of <paramref name="kind"/> (Clip: min and max).</summary>
    private static (float Scale, float Bias) UnaryParameters(UnaryKind kind, Attributes a) => kind switch
    {
        UnaryKind.HardSigmoid => (a.Get("alpha", 0.2f), a.Get("beta", 0.5f)),
        UnaryKind.Elu or UnaryKind.Celu or UnaryKind.ThresholdedRelu => (a.Get("alpha", 1f), 0f),
        UnaryKind.Selu => (a.Get("alpha", 1.67326319217681884765625f), a.Get("gamma", 1.05070102214813232421875f)),
        UnaryKind.LeakyRelu => (a.Get("alpha", 0.01f), 0f),
        UnaryKind.Clip => (a.Get("min", float.NegativeInfinity), a.Get("max", float.PositiveInfinity)),
        _ => (1f, 0f),
    };

    private void LowerClip(Node n) => LowerUnary(n, UnaryKind.Clip);

    private void LowerScale(Node n)
    {
        var a = n.Attributes;
        var x = RowContig(RefF32(n.Inputs[0]));
        var y = NewDense(n.Output);
        AddStep(new UnaryOp(UnaryKind.Scale, x, y, a.Get("scale", 1f), a.Get("bias", 0f)), x, y);
        _refs[n.Output] = y;
    }

    private void LowerBinary(Node n, BinaryKind kind)
    {
        if (CpuOpSupport.IsIntegerElementwise(n))
        {
            LowerInteger(n);
            return;
        }

        if (kind == BinaryKind.Div && TryLowerFakeQuant(n))
        {
            return;
        }

        var x = RefF32(n.Inputs[0]);
        var z = RefF32(n.Inputs[1]);
        if (TryChannelsLastElementwise(n, [x, z], out var cl, out var flatIn, out var flatOut))
        {
            AddStep(new BinaryOp(kind, flatIn[0], flatIn[1], flatOut, n.Attributes.Get("fmod", false)), flatIn[0], flatIn[1], flatOut);
            _refs[n.Output] = cl;
            return;
        }

        var y = NewDense(n.Output);
        AddStep(new BinaryOp(kind, x, z, y, n.Attributes.Get("fmod", false)), x, z, y);
        _refs[n.Output] = y;
    }

    /// <summary>
    /// Lowers <c>Clip(Round(Div(x, s)), lo, hi)</c>, optionally read only by a <c>Mul</c> with a one-element factor, as one
    /// <see cref="FakeQuantOp"/> (#1794): the QuantizeLinear (→ DequantizeLinear) of a static QDQ file where no product absorbs it.
    /// Each node must be the sole reader of the previous one; s one f32 value.
    /// </summary>
    private bool TryLowerFakeQuant(Node div)
    {
        if (!s_fakeQuant || DiagnosticSwitches.NoFusion || div.Inputs.Length != 2 || div.Inputs[0].Type != Tensors.DataType.F32 || !IsOneElement(div.Inputs[1])
            || !div.Output.Shape.Equals(div.Inputs[0].Shape)
            || SoleConsumer(div.Output) is not { Op.Name: "Round", Inputs.Length: 1 } round || _absorbed.Contains(round)
            || SoleConsumer(round.Output) is not { Op.Name: "Clip", Inputs.Length: 1 } clip || _absorbed.Contains(clip) || !clip.Output.Shape.Equals(div.Output.Shape))
        {
            return false;
        }

        float lo = clip.Attributes.Get("min", float.NegativeInfinity);
        float hi = clip.Attributes.Get("max", float.PositiveInfinity);
        if (!(lo <= hi))
        {
            return false;
        }

        Node? mul = null;
        if (SoleConsumer(clip.Output) is { Op.Name: "Mul", Inputs.Length: 2 } m && !_absorbed.Contains(m) && m.Output.Shape.Equals(clip.Output.Shape))
        {
            var factor = m.Inputs[0] == clip.Output ? m.Inputs[1] : m.Inputs[0];
            if (factor != clip.Output && IsOneElement(factor))
            {
                mul = m;
            }
        }

        var scale = Ref(div.Inputs[1]);
        TRef? dequant = mul is null ? null : Ref(mul.Inputs[0] == clip.Output ? mul.Inputs[1] : mul.Inputs[0]);
        var last = mul ?? clip;
        var input = RefF32(div.Inputs[0]);
        TRef x;
        TRef y;
        TRef value;
        if (ChannelsLastEnabled && ChannelsLast.Is(input) && input.Sym == last.Output.Shape.Symbol)
        {
            // Elementwise with one-element parameters: a whole channels-last input runs over its flat buffer and stays channels-last
            // (#1922), so the layout planner's channels-last regions are not cut by a conversion at every QDQ pair.
            value = NewChannelsLast(last.Output);
            x = FlatView(input);
            y = FlatView(value);
        }
        else
        {
            x = RowContig(input);
            y = value = NewDense(last.Output);
        }

        AddStep(new FakeQuantOp(x, scale, dequant, y, lo, hi), Touched(x, scale, dequant, y));
        foreach (var node in (Node[])(mul is null ? [div, round, clip] : [div, round, clip, mul]))
        {
            _refs[node.Output] = value;
            if (node != div)
            {
                _absorbed.Add(node);
            }
        }

        return true;
    }

    /// <summary>Row-wise ops (norms, softmax, row reductions) with optional weight and bias inputs.</summary>
    private void LowerRow(Node n, RowKind kind)
    {
        var a = n.Attributes;
        var ins = n.Inputs;
        if (kind == RowKind.ReduceSum && ins.Length == 1 && RefF32(ins[0]) is { Rank: 3 } view && view.Strides[1] == 1 && view.Dims[2] > 1 && view.Strides[2] != 1)
        {
            // A sum over a non-innermost axis of the data (a permuted view): added as rows, without copying the view.
            var sum = NewDense(n.Output);
            AddStep(new AxisSumOp(view, sum), Touched(view, sum));
            _refs[n.Output] = sum;
            return;
        }

        var x = RowContig(RefF32(ins[0]));
        TRef? weight = ins.Length > 1 ? RefF32(ins[1]) : null;
        TRef? bias = ins.Length > 2 ? RefF32(ins[2]) : null;
        var y = NewDense(n.Output);
        AddStep(new RowOp(kind, x, weight, bias, y, a.Get("eps", 1e-5f), a.Get("scale", 1f), a.Get("log", false)), Touched(x, y, weight, bias));
        _refs[n.Output] = y;
    }

    private void LowerRoundNvfp4(Node n)
    {
        var x = RowContig(RefF32(n.Inputs[0]));
        var y = NewDense(n.Output);
        AddStep(new RoundNvfp4Op(x, y), Touched(x, y));
        _refs[n.Output] = y;
    }

    private void LowerWhere(Node n)
    {
        var ins = n.Inputs;
        var condition = Ref(ins[0]);
        var x = Ref(ins[1]);
        var z = Ref(ins[2]);
        var y = NewDense(n.Output);
        AddStep(new WhereOp(condition, x, z, y), condition, x, z, y);
        _refs[n.Output] = y;
    }
}
