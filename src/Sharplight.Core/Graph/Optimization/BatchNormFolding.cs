using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Folds inference-time batch normalization (and any other per-channel affine map) into the convolution or linear product before it:
/// <list type="bullet">
/// <item><c>Conv(x, W, b) · s</c> becomes <c>Conv(x, W·s, b·s)</c> (also <c>DeformConv</c>) and <c>Conv(x, W, b) + t</c> becomes <c>Conv(x, W, b + t)</c>, with s and t
/// constant or weight vectors along the output channels ([O, 1, 1], [1, O, 1, 1] or one element); also through a reshape that keeps the batch
/// and channel axes (1-D convolutions run as 2-D ones);</item>
/// <item><c>MatMul(x, W) · s</c> becomes <c>MatMul(x, W·s)</c> with s along the output features (the last axis);</item>
/// <item><c>(z + c) · s</c> becomes <c>z · s + c · s</c> and <c>(z + c₁) + c₂</c> becomes <c>z + (c₁ + c₂)</c> for channel vectors c, when z is
/// such a product, so a linear layer's bias does not stop a following normalization from folding.</item>
/// </list>
/// A batch normalization <c>(y − μ) · γ / √(σ² + ε) + β</c> reaches the graph as such a multiplication and addition (importers emit it as
/// <c>y · s + t</c> with <c>s = γ / √(σ² + ε)</c>, <c>t = β − μ · s</c>), so this one pass replaces the per-importer folds. The product's weight
/// must be an f32 / f16 / bf16 weight or constant (quantized weights stay as they are); the folded weight is an f32 weight computed on first
/// read (<see cref="WeightInfo.Derived"/>), the folded bias a constant when every source is one. The result matches the separate operations
/// within f32 rounding; the replaced nodes are left to <see cref="DeadNodeElimination"/>.
/// </summary>
internal sealed class BatchNormFolding : IGraphPass
{
    /// <inheritdoc/>
    public string Name => GraphPasses.BatchNormFolding;

    /// <inheritdoc/>
    public bool RepeatUntilStable => true;

    /// <inheritdoc/>
    /// <remarks>Decoders keep their products as stored: folding a scale into an LLM's (often f16 / bf16, huge) projection would copy it as f32.</remarks>
    public bool RequiresStatelessModel => true;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var uses = new ValueUses(graph);
        var rewriter = new GraphRewriter(graph);
        var absorbed = new HashSet<Node>();
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name is not ("Mul" or "Add") || n.Inputs.Length != 2 || n.Outputs.Length != 1 || n.Writes.Length > 0
                || n.Output.Type != DataType.F32 || n.Inputs[0] == n.Inputs[1])
            {
                continue;
            }

            for (int side = 0; side < 2; side++)
            {
                if (n.Inputs[side].Shape.Equals(n.Output.Shape) && Fold(n, side, uses, rewriter, absorbed))
                {
                    break;
                }
            }
        }

        return rewriter.Build();
    }

    /// <summary>Folds the operand <c>1 − <paramref name="side"/></c> of <paramref name="n"/> into the producer of operand <paramref name="side"/>.</summary>
    private static bool Fold(Node n, int side, ValueUses uses, GraphRewriter rewriter, HashSet<Node> absorbed)
    {
        var y = n.Inputs[side];
        var operand = n.Inputs[1 - side];
        bool multiply = n.Op.Name == "Mul";
        if (!uses.OnlyReadBy(y, n) || rewriter.ProducerOf(y) is not { } producer || absorbed.Contains(producer))
        {
            return false;
        }

        var producerOp = rewriter.OpOf(producer).Op;
        Node? reshape = null;
        Node linear = producer;
        if (producerOp.Name == "Reshape")
        {
            var inner = rewriter.InputsOf(producer)[0];
            if (inner.Rank != 4 || y.Rank < 2 || inner.Shape[0] != y.Shape[0] || inner.Shape[1] != y.Shape[1]
                || !uses.OnlyReadBy(inner, producer) || rewriter.ProducerOf(inner) is not { } innerProducer || rewriter.OpOf(innerProducer).Op.Name is not ("Conv" or "DeformConv")
                || absorbed.Contains(innerProducer))
            {
                return false;
            }

            reshape = producer;
            linear = innerProducer;
        }

        var (op, attributes) = rewriter.OpOf(linear);
        var inputs = rewriter.InputsOf(linear);
        switch (op.Name)
        {
            case "Conv" or "DeformConv":
                return FoldIntoProduct(n, y, operand, multiply, linear, op, attributes, inputs, channelAxis: 1, reshape, rewriter, absorbed);
            case "MatMul" when multiply && reshape is null:
                return FoldIntoProduct(n, y, operand, multiply, linear, op, attributes, inputs, channelAxis: y.Rank - 1, null, rewriter, absorbed);
            case "Add" when reshape is null:
                return Reassociate(n, y, operand, multiply, linear, inputs, uses, rewriter, absorbed);
            default:
                return false;
        }
    }

    private static bool FoldIntoProduct(Node n, Value y, Value operand, bool multiply, Node linear, OpSchema op, Attributes attributes,
        System.Collections.Immutable.ImmutableArray<Value> inputs, int channelAxis, Node? reshape, GraphRewriter rewriter, HashSet<Node> absorbed)
    {
        var w = inputs[1];
        long channels = w.Rank > 0 && !w.Shape[0].IsSymbolic ? w.Shape[0].Fixed : -1;
        if (channels <= 0 || ChannelVector.Of(operand, channelAxis, y.Rank, channels) is not { } vector || ProductWeight(w) is not { } weight)
        {
            return false;
        }

        // Conv: x, w[, b]; DeformConv: x, w, offset, b[, mask].
        int biasIndex = op.Name == "DeformConv" ? 3 : 2;
        ChannelVector? bias = null;
        if (inputs.Length > biasIndex && (bias = ChannelVector.Of(inputs[biasIndex], 0, 1, channels)) is null)
        {
            return false;
        }

        if (!multiply && op.Name == "MatMul")
        {
            return false;
        }

        Value newWeight = w;
        if (multiply)
        {
            long perChannel = w.Shape.Elements() / channels;
            newWeight = ChannelVector.Create(rewriter, $"{ChannelVector.Key(w)}*{ChannelVector.Key(operand)}", w.Shape, w.Weight, () =>
            {
                var values = weight();
                var scale = vector.Read();
                for (long o = 0; o < channels; o++)
                {
                    for (long i = 0; i < perChannel; i++)
                    {
                        values[(o * perChannel) + i] *= scale[o];
                    }
                }

                return values;
            });
        }

        List<Value> operands = [.. inputs];
        operands[1] = newWeight;
        if (bias is not null || !multiply)
        {
            string name = bias is null ? $"bias&{ChannelVector.Key(operand)}" : $"{ChannelVector.Key(bias.Value)}{(multiply ? "*" : "&")}{ChannelVector.Key(operand)}";
            var owner = bias?.Value.Weight ?? (vector.IsWeight ? operand.Weight : null);
            var newBias = ChannelVector.Create(rewriter, name, new Shape(channels), owner, () =>
            {
                var values = vector.Read();
                var own = bias?.Read();
                for (long o = 0; o < channels; o++)
                {
                    values[o] = multiply ? own![o] * values[o] : (own?[o] ?? 0f) + values[o];
                }

                return values;
            });
            if (operands.Count > biasIndex)
            {
                operands[biasIndex] = newBias;
            }
            else
            {
                operands.Add(newBias);
            }
        }

        if (reshape is null)
        {
            if (!rewriter.TryRewrite(n, op, attributes, operands))
            {
                return false;
            }
        }
        else
        {
            var e = new NodeEmitter(rewriter, n);
            var folded = e.Insert(op, attributes, [.. operands]);
            if (!e.Finish(StandardOps.Reshape, rewriter.OpOf(reshape).Attributes, folded))
            {
                return false;
            }

            absorbed.Add(reshape);
        }

        absorbed.Add(linear);
        return true;
    }

    /// <summary>
    /// <c>(z + c) · s → z · s + c · s</c> and <c>(z + c₁) + c₂ → z + (c₁ + c₂)</c>, when z is computed by a <c>Conv</c> or <c>MatMul</c> and c, s
    /// are channel vectors along the same axis.
    /// </summary>
    private static bool Reassociate(Node n, Value y, Value operand, bool multiply, Node add, System.Collections.Immutable.ImmutableArray<Value> addInputs,
        ValueUses uses, GraphRewriter rewriter, HashSet<Node> absorbed)
    {
        for (int side = 0; side < 2; side++)
        {
            var z = addInputs[side];
            var c = addInputs[1 - side];
            if (!z.Shape.Equals(y.Shape) || rewriter.ProducerOf(z) is not { } zp || rewriter.OpOf(zp).Op.Name is not ("Conv" or "MatMul") || absorbed.Contains(zp)
                || ProductWeight(rewriter.InputsOf(zp)[1]) is null)
            {
                continue;
            }

            int axis = rewriter.OpOf(zp).Op.Name == "Conv" ? 1 : y.Rank - 1;
            long channels = y.Shape[axis].IsSymbolic ? -1 : y.Shape[axis].Fixed;
            if (channels <= 0 || ChannelVector.Of(c, axis, y.Rank, channels) is not { } first || ChannelVector.Of(operand, axis, y.Rank, channels) is not { } second)
            {
                continue;
            }

            var shape = c.Shape.Elements() == channels ? c.Shape : operand.Shape;
            var owner = first.IsWeight ? c.Weight : second.IsWeight ? operand.Weight : null;
            var combined = ChannelVector.Create(rewriter, $"{ChannelVector.Key(c)}{(multiply ? "*" : "&")}{ChannelVector.Key(operand)}", shape, owner, () =>
            {
                var a = first.Read();
                var b = second.Read();
                for (long o = 0; o < channels; o++)
                {
                    a[o] = multiply ? a[o] * b[o] : a[o] + b[o];
                }

                return a;
            });
            if (!uses.OnlyReadBy(y, n))
            {
                return false;
            }

            var e = new NodeEmitter(rewriter, n);
            var scaled = multiply ? e.Insert(n.Op, Attributes.Empty, z, operand) : z;
            if (!e.Finish(OpRegistry.Get("Add"), Attributes.Empty, scaled, combined))
            {
                return false;
            }

            absorbed.Add(add);
            return true;
        }

        return false;
    }

    /// <summary>Reads the product weight's values (a float weight or constant), or <see langword="null"/> when it cannot be folded.</summary>
    private static Func<float[]>? ProductWeight(Value w)
    {
        if (w.Kind == ValueKind.Weight && w.Weight is { InputOrder: null, Codebook: null } info && WeightValues.IsFloat(info.Type))
        {
            return () => WeightValues.ReadFloats(info);
        }

        if (w.Kind == ValueKind.Constant && HostTensor.Of(w) is { } t && HostTensor.IsFloatLike(t.Type))
        {
            return () =>
            {
                var values = new float[t.Elements];
                for (long i = 0; i < values.Length; i++)
                {
                    values[i] = t.ReadFloat(i);
                }

                return values;
            };
        }

        return null;
    }
}
