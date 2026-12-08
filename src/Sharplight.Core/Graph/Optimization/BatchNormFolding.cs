using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Folds inference-time batch normalization (and any other per-channel affine map) into the convolution or linear product before it:
/// <list type="bullet">
/// <item><c>Conv(x, W, b) · s</c> becomes <c>Conv(x, W·s, b·s)</c> (also <c>DeformConv</c>, <c>ConvTranspose</c> with W [C, O/groups, kh, kw]
/// scaled along its second axis, and the time-major <c>Conv1d</c> [T, O] / <c>SequenceConv2d</c> [T, O, W]) and <c>Conv(x, W, b) + t</c> becomes
/// <c>Conv(x, W, b + t)</c>, with s and t constant or weight vectors along the output channels ([O, 1, 1], [1, O, 1, 1], [O] or one element);
/// also through a reshape that keeps the batch and channel axes (1-D convolutions run as 2-D ones) and for a weight read through a
/// <c>Permute</c> (the folded weight is stored permuted);</item>
/// <item><c>MatMul(x, W) · s</c> becomes <c>MatMul(x, W·s)</c> with s along the output features (the last axis), for f32 weights
/// (an f16 / bf16 weight keeps its type and the scale stays separate, see <see cref="KeepsHalfWeight"/>);</item>
/// <item><c>(z + c) · s</c> becomes <c>z · s + c · s</c> and <c>(z + c₁) + c₂</c> becomes <c>z + (c₁ + c₂)</c> for channel vectors c, when z is
/// such a product, so a linear layer's bias does not stop a following normalization from folding.</item>
/// </list>
/// A batch normalization <c>(y − μ) · γ / √(σ² + ε) + β</c> reaches the graph as such a multiplication and addition (importers emit it as
/// <c>y · s + t</c> with <c>s = γ / √(σ² + ε)</c>, <c>t = β − μ · s</c>), so this one pass replaces the per-importer folds. The product's weight
/// must be an f32 / f16 / bf16 weight or constant (quantized weights stay as they are); the folded weight is an f32 weight computed on first
/// read (<see cref="WeightInfo.Derived"/>), the folded bias a constant when every source is one. The result matches the separate operations
/// within f32 rounding; the replaced nodes are left to <see cref="DeadNodeElimination"/>. A multiplication or addition whose result is rounded
/// (read by <c>Round</c>: a requantization) stays separate, so integer products keep their exact accumulation.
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
                || n.Output.Type != DataType.F32 || n.Inputs[0] == n.Inputs[1] || IsRounded(n.Output, uses))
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

    /// <summary>
    /// Whether <paramref name="v"/> is rounded to integers (read by a <c>Round</c>): a requantization (ONNX QLinearConv / QLinearMatMul:
    /// <c>round(Conv(x − x_zp, W − w_zp) · m)</c>) needs the product's exact integer accumulation followed by one f32 multiplication. Folded
    /// into the weight, the multiplier changes the product by f32 roundings, which moves values across rounding ties (#1646: ssd-12-int8's
    /// first QLinearConv was 1 LSB off the ONNX spec in 69 of 23 M outputs, the detections 0.97 off).
    /// </summary>
    private static bool IsRounded(Value v, ValueUses uses)
    {
        foreach (var reader in uses.Readers(v))
        {
            if (reader.Op.Name == "Round")
            {
                return true;
            }
        }

        return false;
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
        if (op.Name == "Add" && reshape is null)
        {
            return Reassociate(n, y, operand, multiply, linear, inputs, uses, rewriter, absorbed);
        }

        if (ProductOf(op.Name, y.Rank) is not { } product || (reshape is not null && op.Name is not ("Conv" or "DeformConv")) || (product.BiasIndex < 0 && !multiply)
            || (multiply && KeepsHalfWeight(op.Name, inputs[1], rewriter)))
        {
            return false;
        }

        return FoldIntoProduct(n, y, operand, multiply, linear, op, attributes, inputs, product, reshape, rewriter, absorbed);
    }

    /// <summary>
    /// The output-channel layout of a product <paramref name="op"/> with a rank-<paramref name="rank"/> output, or <see langword="null"/> when it
    /// is no product this pass folds into: <c>Conv</c> / <c>DeformConv</c> / <c>ConvTranspose</c> over [N, O, ...], the time-major <c>Conv1d</c>
    /// [T, O] and <c>SequenceConv2d</c> [T, O, W], <c>MatMul</c> [..., O].
    /// </summary>
    private static FoldedProduct? ProductOf(string op, int rank) => op switch
    {
        "Conv" or "Conv1d" or "SequenceConv2d" => new FoldedProduct(1, 2, Transposed: false),
        "DeformConv" => new FoldedProduct(1, 3, Transposed: false),
        "ConvTranspose" => new FoldedProduct(1, 2, Transposed: true),
        "MatMul" => new FoldedProduct(rank - 1, -1, Transposed: false),
        _ => null,
    };

    private static bool FoldIntoProduct(Node n, Value y, Value operand, bool multiply, Node linear, OpSchema op, Attributes attributes,
        System.Collections.Immutable.ImmutableArray<Value> inputs, FoldedProduct product, Node? reshape, GraphRewriter rewriter, HashSet<Node> absorbed)
    {
        long channels = y.Shape[product.Axis].IsSymbolic ? -1 : y.Shape[product.Axis].Fixed;
        if (channels <= 0 || ChannelVector.Of(operand, product.Axis, y.Rank, channels) is not { } vector
            || ProductWeight(inputs[1], rewriter) is not { } weight || ChannelOf(weight.Shape, channels, product.Transposed) is not { } channelOf)
        {
            return false;
        }

        ChannelVector? bias = null;
        if (product.BiasIndex >= 0 && inputs.Length > product.BiasIndex && (bias = ChannelVector.Of(inputs[product.BiasIndex], 0, 1, channels)) is null)
        {
            return false;
        }

        List<Value> operands = [.. inputs];
        if (multiply)
        {
            operands[1] = ChannelVector.Create(rewriter, $"{weight.Key}*{ChannelVector.Key(operand)}", weight.Shape, weight.Owner, () =>
            {
                var values = weight.Read();
                var scale = vector.Read();
                for (long i = 0; i < values.Length; i++)
                {
                    values[i] *= scale[channelOf(i)];
                }

                return values;
            });
        }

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
            if (operands.Count > product.BiasIndex)
            {
                operands[product.BiasIndex] = newBias;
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
    /// The output channel of each element of a product weight of <paramref name="shape"/>: the first axis ([O, ...]), or for a transposed
    /// convolution ([C, O/groups, ...]) the second axis within the group of the input channel; <see langword="null"/> when the shape does not
    /// hold <paramref name="channels"/> output channels.
    /// </summary>
    private static Func<long, long>? ChannelOf(Shape shape, long channels, bool transposed)
    {
        if (!GraphFacts.IsFullyStatic(shape) || shape.Rank < (transposed ? 2 : 1))
        {
            return null;
        }

        long elements = shape.Elements();
        if (!transposed)
        {
            if (shape[0].Fixed != channels)
            {
                return null;
            }

            long perChannel = elements / channels;
            return i => i / perChannel;
        }

        long inputs = shape[0].Fixed;
        long perGroup = shape[1].Fixed;
        if (perGroup <= 0 || channels % perGroup != 0 || inputs % (channels / perGroup) != 0)
        {
            return null;
        }

        long inputsPerGroup = inputs / (channels / perGroup);
        long kernel = elements / (inputs * perGroup);
        return i => ((i / (perGroup * kernel)) / inputsPerGroup * perGroup) + (i / kernel % perGroup);
    }

    /// <summary>
    /// <c>(z + c) · s → z · s + c · s</c> and <c>(z + c₁) + c₂ → z + (c₁ + c₂)</c>, when z is computed by a product (<see cref="ProductOf"/>) and
    /// c, s are channel vectors along its channel axis.
    /// </summary>
    private static bool Reassociate(Node n, Value y, Value operand, bool multiply, Node add, System.Collections.Immutable.ImmutableArray<Value> addInputs,
        ValueUses uses, GraphRewriter rewriter, HashSet<Node> absorbed)
    {
        for (int side = 0; side < 2; side++)
        {
            var z = addInputs[side];
            var c = addInputs[1 - side];
            if (!z.Shape.Equals(y.Shape) || rewriter.ProducerOf(z) is not { } zp || ProductOf(rewriter.OpOf(zp).Op.Name, y.Rank) is not { } product
                || absorbed.Contains(zp) || ProductWeight(rewriter.InputsOf(zp)[1], rewriter) is null
                || (multiply && KeepsHalfWeight(rewriter.OpOf(zp).Op.Name, rewriter.InputsOf(zp)[1], rewriter)))
            {
                continue;
            }

            int axis = product.Axis;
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

    /// <summary>
    /// Whether a scale stays out of <c>MatMul</c> weight <paramref name="w"/> because the weight is f16 / bf16 (also read through a
    /// <c>Permute</c>): the folded weight would be an f32 copy, which every GPU provider multiplies on its slower f32 GEMM (#1758: DINOv2-L
    /// fp16's LayerScale after the attention output and fc2 turned those f16 products into f32 split-K GEMMs on Metal, 641 µs against
    /// ~215 µs for fc1 of the same size at 257 rows), and holds twice the bytes. The scale (and the bias it would carry) stays a
    /// per-column multiplication, which the GEMMs fuse into their store. Convolutions still fold (their f16 forms are rarer and a
    /// normalization after them is usually folded by the exporter).
    /// </summary>
    private static bool KeepsHalfWeight(string op, Value w, GraphRewriter rewriter)
    {
        if (op != "MatMul")
        {
            return false;
        }

        if (w.Kind != ValueKind.Weight && w.Kind != ValueKind.Constant && rewriter.ProducerOf(w) is { } producer && rewriter.OpOf(producer) is { Op.Name: "Permute" })
        {
            w = rewriter.InputsOf(producer)[0];
        }

        return (w.Kind is ValueKind.Weight or ValueKind.Constant) && (w.Type == DataType.F16 || w.Type == DataType.BF16);
    }

    /// <summary>
    /// The product weight <paramref name="w"/> as the folded weight's source (a float weight or constant, or a <c>Permute</c> of a float weight,
    /// read permuted), or <see langword="null"/> when it cannot be folded.
    /// </summary>
    private static FoldedProductWeight? ProductWeight(Value w, GraphRewriter rewriter)
    {
        if (Floats(w) is { } read)
        {
            return new FoldedProductWeight(w.Shape, ChannelVector.Key(w), w.Kind == ValueKind.Weight ? w.Weight : null, read);
        }

        if (rewriter.ProducerOf(w) is not { } producer || rewriter.OpOf(producer) is not { Op.Name: "Permute" } permute
            || rewriter.InputsOf(producer)[0] is not { Kind: ValueKind.Weight } source || Floats(source) is not { } readSource
            || !GraphFacts.IsFullyStatic(source.Shape))
        {
            return null;
        }

        var perm = permute.Attributes.Get<int[]>("perm");
        var from = source.Shape;
        return new FoldedProductWeight(w.Shape, $"{ChannelVector.Key(source)}^{string.Join('.', perm)}", source.Weight, () => Permute(readSource(), from, perm));
    }

    /// <summary>Reads a float weight's or constant's values, or <see langword="null"/> for any other value (quantized weights included).</summary>
    private static Func<float[]>? Floats(Value w)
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

    /// <summary>The row-major <paramref name="values"/> of <paramref name="shape"/> with their axes in the order <paramref name="perm"/>.</summary>
    private static float[] Permute(float[] values, Shape shape, int[] perm)
    {
        int rank = shape.Rank;
        var dims = new long[rank];
        var strides = new long[rank];
        long stride = 1;
        for (int a = rank - 1; a >= 0; a--)
        {
            dims[a] = shape[a].Fixed;
            strides[a] = stride;
            stride *= dims[a];
        }

        var result = new float[values.Length];
        var index = new long[rank];
        for (long o = 0; o < result.Length; o++)
        {
            long from = 0;
            for (int a = 0; a < rank; a++)
            {
                from += index[a] * strides[perm[a]];
            }

            result[o] = values[from];
            for (int a = rank - 1; a >= 0; a--)
            {
                if (++index[a] < dims[perm[a]])
                {
                    break;
                }

                index[a] = 0;
            }
        }

        return result;
    }
}
