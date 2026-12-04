using System.Runtime.CompilerServices;
using Sharplight.Graph;

namespace Sharplight.Cpu;

// Fusion of elementwise consumers into the op producing their input (conv epilogues).
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary>Unary ops a conv epilogue applies per element (all of them elementwise and parameterized like <see cref="UnaryOp"/>).</summary>
    private static readonly HashSet<UnaryKind> s_epilogueActivations =
    [
        UnaryKind.Relu, UnaryKind.Clip, UnaryKind.LeakyRelu, UnaryKind.Silu, UnaryKind.Sigmoid, UnaryKind.HardSwish,
        UnaryKind.HardSigmoid, UnaryKind.Gelu, UnaryKind.GeluTanh, UnaryKind.Tanh, UnaryKind.Elu, UnaryKind.Mish, UnaryKind.Softplus,
    ];

    /// <summary><c>SHARPLIGHT_CPU_NO_FUSION=1</c> lowers every node on its own (no conv epilogues).</summary>
    /// <summary>Consumers of every value inside this segment.</summary>
    private readonly Dictionary<Value, List<Node>> _consumers = [];

    /// <summary>The value the last <see cref="AbsorbEpilogue"/> call's op finally writes (its last absorbed node's output, or its own output).</summary>
    private Value? _epilogueEnd;

    /// <summary>Nodes computed by the epilogue of an earlier op or as the input activation of a later one; lowering skips them.</summary>
    private readonly HashSet<Node> _absorbed = [];

    /// <summary>Conv1d nodes that read their input through the activation node producing it (planned before lowering, #1439).</summary>
    private readonly Dictionary<Node, Node> _inputActivations = [];

    /// <summary>
    /// Plans the Conv1d input activations (#1439): a Conv1d whose input is the sole use of an epilogue-kind activation (Elu, Relu, ...) of an f32 tensor of the same shape,
    /// and which runs the GEMM path with zero padding (<see cref="Conv1dOp.TakesInputActivation"/>), activates the rows it packs instead (the SEANet Elu before every
    /// convolution). Only where no producer epilogue can take the activation: its input has other readers too (the residual blocks' first Elu reads the block's input,
    /// which the residual Add reads as well), or is a Concat (a streaming convolution's state window).
    /// </summary>
    private void PlanConvInputActivations()
    {
        if (DiagnosticSwitches.NoFusion)
        {
            return;
        }

        HashSet<Node> nodes = [.. _segment.Nodes];
        foreach (var n in _segment.Nodes)
        {
            if (n.Op.Name != "Conv1d" || n.Inputs.Length < 2 || n.Inputs[0].Producer is not { } act || !nodes.Contains(act) || act.Inputs.Length != 1
                || ActivationKind(act.Op.Name) is null || SoleConsumer(n.Inputs[0]) != n)
            {
                continue;
            }

            var source = act.Inputs[0];
            var w = n.Inputs[1];
            var a = n.Attributes;
            bool epilogueCandidate = SoleConsumer(source) == act && source.Producer is not { Op.Name: "Concat" };
            if (epilogueCandidate || source.Type != Tensors.DataType.F32 || n.Inputs[0].Type != Tensors.DataType.F32 || !source.Shape.Equals(act.Output.Shape)
                || w.Shape.Rank != 3 || w.Shape[0].IsSymbolic
                || !Conv1dOp.TakesInputActivation(IsStatic(w), a.Get("groups", 1L), w.Shape[0].Fixed, a.Get("pad_mode", "zeros") == "reflect"))
            {
                continue;
            }

            _inputActivations[n] = act;
            _absorbed.Add(act);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void IndexConsumers()
    {
        foreach (var node in _segment.Nodes)
        {
            foreach (var input in node.Inputs.Distinct())
            {
                if (!_consumers.TryGetValue(input, out var list))
                {
                    _consumers[input] = list = [];
                }

                list.Add(node);
            }
        }
    }

    /// <summary>The only consumer of <paramref name="v"/> when it has exactly one (by one input) and is not a segment output.</summary>
    private Node? SoleConsumer(Value v)
    {
        if (DiagnosticSwitches.NoFusion || _segment.Outputs.Contains(v) || !_consumers.TryGetValue(v, out var list) || list.Count != 1)
        {
            return null;
        }

        var consumer = list[0];
        return consumer.Inputs.Count(i => i == v) == 1 ? consumer : null;
    }

    /// <summary>
    /// Absorbs the elementwise tail of an op producing <paramref name="y"/> (value <paramref name="output"/>): with
    /// <paramref name="columnBias"/>, an Add of a constant vector over the last axis; then an Add of a same-shaped, already
    /// computed dense tensor; then one unary activation, each the sole consumer of the previous value. The absorbed nodes'
    /// outputs alias <paramref name="y"/>. With <paramref name="shortcut"/> (channels-last convs, #310), an Add after the
    /// activation (or one whose addend has other strides than <paramref name="y"/>) of a channels-last view with uniform pixels
    /// becomes <see cref="OutputEpilogue.Shortcut"/>. With <paramref name="stridedShortcut"/> (channels-last depthwise convs, #330)
    /// that addend may have any rank-4 strides (e.g. an NCHW attention output). Returns null when nothing can be fused.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private OutputEpilogue? AbsorbEpilogue(Value output, TRef y, bool columnBias = false, bool shortcut = false, bool stridedShortcut = false)
    {
        TRef? biasVector = null;
        long columns = output.Shape.Rank > 0 && !output.Shape[-1].IsSymbolic ? output.Shape[-1].Fixed : 0;
        var current = output;
        var absorbed = new List<Node>();
        if (columnBias && columns > 0 && SoleConsumer(current) is { Op.Name: "Add" } biasAdd)
        {
            var other = biasAdd.Inputs[0] == current ? biasAdd.Inputs[1] : biasAdd.Inputs[0];
            if (IsStatic(other) && other.Type == Tensors.DataType.F32 && other.Shape.Rank <= output.Shape.Rank
                && other.Shape.Dims.All(d => !d.IsSymbolic) && other.Shape.Dims.Aggregate(1L, (acc, d) => acc * d.Fixed) == columns
                && other.Shape[-1].Fixed == columns && biasAdd.Output.Shape.Equals(output.Shape) && Ref(other) is { IsDense: true } b)
            {
                biasVector = b;
                absorbed.Add(biasAdd);
                current = biasAdd.Output;
            }
        }

        TRef? residual = null;
        if (SoleConsumer(current) is { Op.Name: "Add" } add)
        {
            var other = add.Inputs[0] == current ? add.Inputs[1] : add.Inputs[0];
            if (_refs.TryGetValue(other, out var r) && r.Type == Tensors.DataType.F32 && (r.IsDense && y.IsDense || r.Strides.AsSpan().SequenceEqual(y.Strides)) && r.Sym == y.Sym
                && r.Dims.AsSpan().SequenceEqual(y.Dims) && add.Output.Shape.Equals(output.Shape))
            {
                residual = r;
                absorbed.Add(add);
                current = add.Output;
            }
        }

        UnaryKind? activation = null;
        float scale = 1;
        float bias = 0;
        if (SoleConsumer(current) is { } act && !_absorbed.Contains(act) && ActivationKind(act.Op.Name) is { } kind && act.Output.Shape.Equals(output.Shape))
        {
            activation = kind;
            (scale, bias) = UnaryParameters(kind, act.Attributes);
            absorbed.Add(act);
        }
        else if (SiluPattern(current) is { } silu)
        {
            activation = UnaryKind.Silu;
            absorbed.Add(silu.Sigmoid);
            absorbed.Add(silu.Mul);
        }

        TRef? shortcutRef = null;
        if (absorbed.Count > 0)
        {
            current = absorbed[^1].Output;
        }

        if ((shortcut || stridedShortcut) && SoleConsumer(current) is { Op.Name: "Add" } post)
        {
            var other = post.Inputs[0] == current ? post.Inputs[1] : post.Inputs[0];
            if (_refs.TryGetValue(other, out var r) && r.Type == Tensors.DataType.F32 && r.Rank == 4
                && (stridedShortcut || ChannelsLast.UniformPixels(r)) && r.Sym == y.Sym && r.Dims.AsSpan().SequenceEqual(y.Dims)
                && post.Output.Shape.Equals(output.Shape))
            {
                shortcutRef = r;
                absorbed.Add(post);
            }
        }

        if (shortcutRef is null && activation is null && residual is { } res && (stridedShortcut || (shortcut && ChannelsLast.UniformPixels(res)))
            && _concatSlots.ContainsKey(absorbed[^1].Output))
        {
            // Without an activation the residual Add is the same sum read as a shortcut, which leaves the output free to be
            // written into its concat (PSA's ffn residual, #330); a residual pins the output to a buffer of its own.
            shortcutRef = res;
            residual = null;
        }

        _epilogueEnd = absorbed.Count == 0 ? output : absorbed[^1].Output;
        if (absorbed.Count == 0)
        {
            return null;
        }

        foreach (var node in absorbed)
        {
            _absorbed.Add(node);
            _refs[node.Output] = y;
        }

        return new OutputEpilogue
        {
            ColumnBias = biasVector, Columns = Math.Max(1, columns), Residual = residual, Activation = activation, Scale = scale, Bias = bias,
            Shortcut = shortcutRef, ShortcutPixelStride = shortcutRef is null || stridedShortcut ? 0 : ChannelsLast.PixelStride(shortcutRef),
        };
    }

    /// <summary>
    /// SiLU written out as <c>Mul(v, Sigmoid(v))</c> (common in exported YOLO / EfficientNet graphs): v has exactly these two
    /// consumers and the sigmoid only feeds the product.
    /// </summary>
    private (Node Sigmoid, Node Mul)? SiluPattern(Value v)
    {
        if (DiagnosticSwitches.NoFusion || _segment.Outputs.Contains(v) || !_consumers.TryGetValue(v, out var list) || list.Count != 2)
        {
            return null;
        }

        var sigmoid = list.FirstOrDefault(c => c.Op.Name == "Sigmoid");
        var mul = list.FirstOrDefault(c => c.Op.Name == "Mul");
        if (sigmoid is null || mul is null || SoleConsumer(sigmoid.Output) != mul || !mul.Output.Shape.Equals(v.Shape))
        {
            return null;
        }

        bool operands = mul.Inputs[0] == v && mul.Inputs[1] == sigmoid.Output || mul.Inputs[1] == v && mul.Inputs[0] == sigmoid.Output;
        return operands ? (sigmoid, mul) : null;
    }

    private static UnaryKind? ActivationKind(string op)
        => op == "Clip" ? UnaryKind.Clip : s_unaryKinds.TryGetValue(op, out var k) && s_epilogueActivations.Contains(k) ? k : null;
}
