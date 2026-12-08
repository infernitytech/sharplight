using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Static int8 products (QDQ files, #1692): <c>MatMul(Clip(Round(·), lo, hi) · s, W)</c> with integer bounds inside [-128, 127], a
/// one-element constant s and a dense f32 weight W [N, K] whose every row is int8 codes times one scale per row (what a per-channel
/// <c>DequantizeLinear</c> of int8 weights folds to) becomes <c>MatMul(Clip(Round(·), lo, hi), W₈) · (s · sₙ)</c>: W₈ is the codes as a
/// <see cref="DataType.Q8_0"/> weight with every block scale 1 and sₙ the row scales, so the product multiplies integers by integers and
/// the scales are one f32 vector after it. Backends serve such products with their int8 GEMMs (integer activation rows quantize exactly, see
/// the lowering's integer q8 rows); every other backend computes the same values as before up to the f32 rounding of the scales' product.
/// </summary>
/// <remarks>
/// <para>
/// The activations' quantize / dequantize pair is what ONNX QDQ files (onnxruntime <c>quantize_static</c>, NVIDIA's TensorRT toolchains)
/// write in front of every quantized weight product; the importer emits them as <c>Div</c>, <c>Round</c>, <c>Clip</c> and <c>Mul</c> and
/// folds the weight's <c>DequantizeLinear</c> into an f32 constant, so this pass recovers the codes from the values: a row whose largest
/// magnitude is m has the scale m / c for the largest code c (127 for symmetric quantization; smaller c are tried when the row is not a
/// multiple of m / 127) and must be integer multiples of it to within 1e-3 of a code. A row of zeros has scale 0. Rows of real-valued weights
/// fail at their first values, so products whose activations are fake-quantized but whose weights are not keep their form. A weight whose
/// source is a <see cref="ScaledCodesWeightSource"/> (the importer's lazy dequantization, #1743) gives the same scales and codes from its codes,
/// without its f32 values being computed.
/// </para>
/// <para>
/// Runs after <see cref="ProjectionMerge"/>, so merged Q / K / V projections (one quantized x) take one int8 product. Static zero points
/// other than 0 (asymmetric uint8 activations), runtime scales and grouped convolutions keep the float form; dynamically quantized products
/// (DynamicQuantizeLinear → MatMulInteger, runtime scale and zero point) become int8 products of the shifted codes plus a zero-point
/// correction per column (<see cref="RewriteDynamic"/>, #1716). Patch convolutions become int8 products
/// (#1703); every other convolution a convolution of the codes marked <see cref="StandardOps.Int8CodesAttribute"/> (#1709). Max pools of
/// fake-quantized activations pool the codes and scale after (<see cref="RewriteMaxPool"/>, #1735). A quantize of a dequantize (through an
/// optional ReLU) with the same scale becomes one clip of the first quantize's rounding (<see cref="RewriteRequantize"/>, #1903), or the
/// codes themselves when they reach the dequantize through a max pool (#1929, <see cref="PooledCodesEnabled"/>).
/// </para>
/// </remarks>
internal sealed partial class QuantizedProducts : IGraphPass
{
    /// <summary>Largest distance of a weight value from a code (in codes) that still counts as that code.</summary>
    private const double CodeTolerance = 1e-3;

    /// <summary>
    /// Patch rows (C·kh·kw codes) are padded with zero codes to a multiple of this: two Q8_0 blocks, the K granularity of the GPUs' int8
    /// GEMMs over repacked Q8_0 weights (DINOv2's 3·14·14 = 588 → 640).
    /// </summary>
    private const int PatchRowMultiple = 64;

    /// <inheritdoc/>
    public string Name => GraphPasses.QuantizedProducts;

    /// <inheritdoc/>
    /// <remarks>True: a rewritten patch convolution leaves views that the next round's view passes cancel (its products are int8 by then, so
    /// the pass itself finds nothing more).</remarks>
    public bool RepeatUntilStable => true;

    /// <inheritdoc/>
    public bool RequiresStatelessModel => false;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var rewriter = new GraphRewriter(graph);
        var weights = new Dictionary<Value, (WeightInfo Codes, float[] Scales)?>();
        var integerWeights = new Dictionary<Value, (WeightInfo Codes, float[] ColumnSums)?>();
        var dynamicCodes = new Dictionary<Value, Value>();
        var deferred = DuplicateShifts(graph);
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name == "MatMul" && !deferred.Contains(n.Inputs[0]) && RewriteDynamic(n, rewriter, integerWeights, dynamicCodes))
            {
                continue;
            }

            if (n.Op.Name == "Clip")
            {
                RewriteRequantize(n, rewriter);
                continue;
            }

            if (n.Op.Name == "Pool")
            {
                RewriteMaxPool(n, rewriter);
                continue;
            }

            if (n.Op.Name == "Conv")
            {
                if (!RewritePatchConv(n, rewriter, weights))
                {
                    RewriteConv(n, rewriter);
                }

                continue;
            }

            if (n.Op.Name != "MatMul" || n.Inputs.Length != 2 || n.Outputs.Length != 1 || n.Writes.Length > 0
                || IntegerActivations(n.Inputs[0]) is not var (codes, scale)
                || n.Inputs[1] is not { Type: var type } w || type != DataType.F32 || w.Rank != 2 || !GraphFacts.IsFullyStatic(w.Shape)
                || w.Shape[1].Fixed % DataType.Q8_0.BlockSize != 0)
            {
                continue;
            }

            if (!weights.TryGetValue(w, out var quantized))
            {
                weights[w] = quantized = Quantize(w, w.Shape[1].Fixed);
            }

            if (quantized is not { } q)
            {
                continue;
            }

            var e = new NodeEmitter(rewriter, n);
            var product = e.Insert(n.Op, n.Attributes.With(StandardOps.F32ActivationsAttribute, false), codes, rewriter.NewWeight(q.Codes));
            if (!e.Finish(OpRegistry.Get("Mul"), Attributes.Empty, product, ScaleVector(rewriter, q, scale)))
            {
                throw new InvalidOperationException($"Quantized products: the scaled product of {n.Output} does not give its shape.");
            }
        }

        return rewriter.Build();
    }

    /// <summary>
    /// A patch convolution (#1703) of fake-quantized activations and int8-valued weights: <c>Conv(Clip(Round(·)) · s, W)</c> with one group,
    /// no padding or dilation, strides equal to a kernel [kh, kw] larger than one pixel and a map that the kernel tiles exactly (the patch
    /// embedding of vision transformers). 1x1 convolutions are left alone: in channels-first CNNs their rows would cost two transposes
    /// per conv. Each output pixel is the product of one patch of the codes with the weight rows
    /// [O, C·kh·kw], so the conv becomes the codes' patches as rows (reshape, permute, reshape; zero codes pad the row length to a multiple of
    /// <see cref="PatchRowMultiple"/>), the int8 product of <see cref="Run"/>, the scale vector and bias, and the permutation back to [N, O, HO, WO], which
    /// a following flatten + transpose to tokens cancels (<see cref="ViewChainSimplification"/>, <see cref="TransposeSinking"/>,
    /// <see cref="IdentityElimination"/>).
    /// Other convolutions keep the float form.
    /// </summary>
    /// <returns>True when the convolution was rewritten.</returns>
    private static bool RewritePatchConv(Node n, GraphRewriter rewriter, Dictionary<Value, (WeightInfo Codes, float[] Scales)?> weights)
    {
        if (n.Inputs.Length is not (2 or 3) || n.Outputs.Length != 1 || n.Writes.Length > 0
            || n.Inputs[0] is not { Rank: 4 } x || n.Inputs[1] is not { Rank: 4 } w || w.Type != DataType.F32 || !GraphFacts.IsFullyStatic(w.Shape)
            || x.Shape.Dims.Skip(1).Any(d => d.IsSymbolic) || n.Attributes.Get("groups", 1L) != 1
            || (n.Inputs.Length == 3 && (n.Inputs[2].Rank != 1 || n.Inputs[2].Type != DataType.F32)))
        {
            return false;
        }

        long o = w.Shape[0].Fixed;
        long c = w.Shape[1].Fixed;
        long kh = w.Shape[2].Fixed;
        long kw = w.Shape[3].Fixed;
        long h = x.Shape[2].Fixed;
        long wd = x.Shape[3].Fixed;
        long[] strides = n.Attributes.Get("strides", new long[] { 1, 1 });
        long[] pads = n.Attributes.Get("pads", new long[4]);
        long[] dilations = n.Attributes.Get("dilations", new long[] { 1, 1 });
        if (kh * kw == 1 || strides.Length != 2 || strides[0] != kh || strides[1] != kw || pads.Any(p => p != 0) || dilations.Any(d => d != 1)
            || x.Shape[1].Fixed != c || h % kh != 0 || wd % kw != 0 || IntegerActivations(x) is not var (codes, scale))
        {
            return false;
        }

        long k = c * kh * kw;
        long padded = (k + PatchRowMultiple - 1) / PatchRowMultiple * PatchRowMultiple;
        if (!weights.TryGetValue(w, out var quantized))
        {
            weights[w] = quantized = Quantize(w, padded);
        }

        if (quantized is not { } q || q.Codes.Shape[1].Fixed != padded)
        {
            return false;
        }

        long ho = h / kh;
        long wo = wd / kw;
        var batch = x.Shape[0];
        var e = new NodeEmitter(rewriter, n);
        var rows = e.ReshapeOuter(e.Permute(e.ReshapeOuter(codes, batch, c, ho, kh, wo, kw), [0, 2, 4, 1, 3, 5]), batch, ho * wo, k);
        if (padded != k)
        {
            rows = e.Insert(StandardOps.Pad, Attributes.From(("pads", (long[])[0, 0, 0, 0, 0, padded - k]), ("mode", "constant"), ("value", 0f)), rows);
        }

        var product = e.Insert(StandardOps.MatMul, Attributes.From((StandardOps.F32ActivationsAttribute, false)), rows, rewriter.NewWeight(q.Codes));
        var y = e.Insert(OpRegistry.Get("Mul"), Attributes.Empty, product, ScaleVector(rewriter, q, scale));
        if (n.Inputs.Length == 3)
        {
            y = e.Insert(OpRegistry.Get("Add"), Attributes.Empty, y, n.Inputs[2]);
        }

        var channelsFirst = e.Permute(y, [0, 2, 1]);
        if (!e.Finish(StandardOps.Reshape, NodeEmitter.ReshapeAttributes(channelsFirst, batch, o, ho, wo), channelsFirst))
        {
            throw new InvalidOperationException($"Quantized products: the patch product of {n.Output} does not give its shape.");
        }

        return true;
    }

    /// <summary>
    /// Any other convolution of fake-quantized activations and int8-valued weights (#1709): <c>Conv(Clip(Round(·)) · s, W)</c> with one
    /// group, any kernel, stride, padding or dilation, W [O, C, kh, kw] int8 codes times one scale sₙ per output channel. It becomes
    /// <c>Conv(Clip(Round(·)), W')</c> with W' = the codes times s · sₙ (f32) and <see cref="StandardOps.Int8CodesAttribute"/>: the same
    /// values up to the f32 rounding of the scales' product, with the integer codes as the conv's input, so backends with an int8
    /// convolution read the codes as int8 and the weight rows as int8 codes times one scale (<see cref="ConvCodes"/>); every other
    /// backend runs the same f32 convolution without the dequantizing multiply in front of it.
    /// </summary>
    private static void RewriteConv(Node n, GraphRewriter rewriter)
    {
        if (n.Inputs.Length is not (2 or 3) || n.Outputs.Length != 1 || n.Writes.Length > 0 || n.Attributes.Get(StandardOps.Int8CodesAttribute, false)
            || n.Inputs[0] is not { Rank: 4 } x || n.Inputs[1] is not { Rank: 4 } w || w.Type != DataType.F32 || !GraphFacts.IsFullyStatic(w.Shape)
            || x.Shape.Dims.Skip(1).Any(d => d.IsSymbolic) || n.Attributes.Get("groups", 1L) != 1 || x.Shape[1].Fixed != w.Shape[1].Fixed
            || (n.Inputs.Length == 3 && (n.Inputs[2].Rank != 1 || n.Inputs[2].Type != DataType.F32))
            || IntegerActivations(x) is not var (codes, scale) || Rows(w) is not var (readCodes, scales))
        {
            return;
        }

        long rows = w.Shape[0].Fixed;
        long k = w.Shape.Dims.Skip(1).Aggregate(1L, (a, d) => a * d.Fixed);
        var factors = new float[rows];
        for (long r = 0; r < rows; r++)
        {
            factors[r] = scale * scales[r];
        }

        string name = (w.Weight?.Name ?? w.Name) + ".int8codes";
        var scaled = WeightInfo.Derived(name, DataType.F32, w.Shape, () => ScaledCodes(readCodes(), factors, k));
        Value[] inputs = n.Inputs.Length == 3 ? [codes, rewriter.NewWeight(scaled), n.Inputs[2]] : [codes, rewriter.NewWeight(scaled)];
        if (!new NodeEmitter(rewriter, n).Finish(n.Op, n.Attributes.With(StandardOps.Int8CodesAttribute, true), inputs))
        {
            throw new InvalidOperationException($"Quantized products: the int8 convolution of {n.Output} does not give its shape.");
        }
    }

    /// <summary>The weight values code · factor of each row, as f32 bytes.</summary>
    private static byte[] ScaledCodes(sbyte[] codes, float[] factors, long k)
    {
        var result = new byte[codes.LongLength * sizeof(float)];
        Parallel.For(0, factors.Length, r =>
        {
            var row = MemoryMarshal.Cast<byte, float>(result.AsSpan(checked((int)(r * k * sizeof(float))), checked((int)(k * sizeof(float)))));
            var rowCodes = codes.AsSpan(checked((int)(r * k)), (int)k);
            double factor = factors[r];
            for (int i = 0; i < row.Length; i++)
            {
                row[i] = (float)(rowCodes[i] * factor);
            }
        });
        return result;
    }

    /// <summary>
    /// The int8 codes and row scales of the weight of a convolution with <see cref="StandardOps.Int8CodesAttribute"/> (#1709), for the
    /// backends' int8 convolutions: [O, C·kh·kw] codes in the weight's order (sbyte) and the f32 scale of each row, or <see langword="null"/>
    /// when the weight is not a static f32 weight / constant whose rows are int8 codes times one scale.
    /// </summary>
    internal static (sbyte[] Codes, float[] Scales)? ConvCodes(Value w)
    {
        if (!GraphFacts.IsFullyStatic(w.Shape) || w.Type != DataType.F32 || w.Rank < 2 || Rows(w) is not var (readCodes, scales))
        {
            return null;
        }

        // A copy: the codes of a coded weight may be a shared array (and a byte[] viewed as sbyte[]).
        return (readCodes().AsSpan().ToArray(), scales);
    }

    /// <summary>The f32 vector s · sₙ of one int8 product: the activations' scale times each weight row's scale.</summary>
    private static Value ScaleVector(GraphRewriter rewriter, (WeightInfo Codes, float[] Scales) q, float scale)
    {
        var factors = new float[q.Scales.Length];
        for (int i = 0; i < factors.Length; i++)
        {
            factors[i] = scale * q.Scales[i];
        }

        return rewriter.NewConstant($"{q.Codes.Name}.scales", DataType.F32, new Shape(factors.Length), MemoryMarshal.AsBytes(factors.AsSpan()).ToArray());
    }

    /// <summary>
    /// For x = <c>Clip(Round(·), lo, hi) · s</c> (either operand order of the <c>Mul</c>, or a <c>Scale</c> without bias) with integer
    /// bounds inside [-128, 127] and a one-element f32 constant s: the clipped integers and s; else <see langword="null"/>.
    /// </summary>
    internal static (Value Codes, float Scale)? IntegerActivations(Value x)
    {
        if (x.Producer is not { } p || p.Inputs.Length == 0)
        {
            return null;
        }

        Value codes;
        double scale;
        if (p.Op.Name == "Mul" && PatternValues.ScalarOperand(p, out int other) is { } s && p.Inputs[other].Shape.Equals(x.Shape))
        {
            codes = p.Inputs[other];
            scale = s;
        }
        else if (PatternValues.IsPureScale(p, out double pure))
        {
            codes = p.Inputs[0];
            scale = pure;
        }
        else
        {
            return null;
        }

        return IsInt8(codes) && scale > 0 && double.IsFinite(scale) ? (codes, (float)scale) : null;
    }

    /// <summary>
    /// Whether <paramref name="v"/> holds integers inside [-128, 127]: <c>Clip(Round(·))</c> with integer bounds in that range (the int8
    /// codes of a quantization), possibly reshaped, permuted, padded with zeros or max-pooled (<see cref="IsCoveringMaxPool"/>, #1929; with
    /// <see cref="PooledCodesEnabled"/>).
    /// </summary>
    internal static bool IsInt8(Value v) => CodesOf(v) is not null;

    /// <summary>
    /// For int8 codes <paramref name="v"/> (<see cref="IsInt8"/>): the <c>Clip</c> that rounds and clamps them and whether a zero padding lies
    /// between it and <paramref name="v"/> (so 0 is among the values even outside the clip's bounds); else <see langword="null"/>.
    /// </summary>
    private static (Node Clip, bool Padded)? CodesOf(Value v)
    {
        // Layout ops keep the values: the patch rows of a convolution (#1703) are a reshape / permutation of the codes, padded with zeros. A max
        // pool whose windows all cover the input picks one of its input's values (ResNet's stem: the codes of the conv pooled, #1735 / #1929).
        bool padded = false;
        for (int depth = 0; depth < 8 && v.Producer is { Op.Name: "Reshape" or "Permute" or "Contiguous" or "Pad" or "Pool" } p && p.Inputs.Length == 1; depth++)
        {
            if (p.Op.Name == "Pad" && (p.Attributes.Get("mode", "constant") != "constant" || p.Attributes.Get("value", 0f) != 0))
            {
                return null;
            }

            if (p.Op.Name == "Pool" && (!PooledCodesEnabled || !IsCoveringMaxPool(p)))
            {
                return null;
            }

            padded |= p.Op.Name == "Pad";
            v = p.Inputs[0];
        }

        if (v.Type != DataType.F32 || PatternValues.Producer(v, "Clip") is not { } clip || clip.Inputs.Length != 1
            || !IsRoundedCodes(clip.Inputs[0]) || !clip.Attributes.Has("min") || !clip.Attributes.Has("max"))
        {
            return null;
        }

        float lo = clip.Attributes.Get("min", float.NegativeInfinity);
        float hi = clip.Attributes.Get("max", float.PositiveInfinity);
        return lo >= -128 && hi <= 127 && lo == MathF.Round(lo) && hi == MathF.Round(hi) ? (clip, padded) : null;
    }

    /// <summary>
    /// Whether <paramref name="v"/> is a <c>Round</c>, or a <c>Round</c> plus a one-element integer-valued zero point (the codes of a dynamic
    /// quantization, <see cref="RewriteDynamic"/>).
    /// </summary>
    private static bool IsRoundedCodes(Value v)
    {
        if (PatternValues.Producer(v, "Round") is not null)
        {
            return true;
        }

        if (PatternValues.Producer(v, "Add") is not { Inputs.Length: 2 } add || !add.Output.Shape.Equals(v.Shape))
        {
            return false;
        }

        int r = PatternValues.Producer(add.Inputs[0], "Round") is not null ? 0 : 1;
        return PatternValues.Producer(add.Inputs[r], "Round") is not null && add.Inputs[r].Shape.Equals(v.Shape)
               && IsOneElement(add.Inputs[1 - r]) && IsIntegerValued(add.Inputs[1 - r]);
    }

    /// <summary>
    /// The int8 codes of an f32 weight or constant [N, ...] (rows of K values: the product of the other dimensions) as a
    /// <see cref="DataType.Q8_0"/> weight [N, <paramref name="padded"/>] with unit block scales (codes past K are 0), and the scale of each
    /// row; <see langword="null"/> when a row is not integer multiples of one scale (see the remarks of the class).
    /// </summary>
    private static (WeightInfo Codes, float[] Scales)? Quantize(Value w, long padded)
    {
        if (Rows(w) is not var (readCodes, scales))
        {
            return null;
        }

        long rows = w.Shape[0].Fixed;
        long k = w.Shape.Dims.Skip(1).Aggregate(1L, (a, d) => a * d.Fixed);
        string name = (w.Weight?.Name ?? w.Name) + ".q8";
        var shape = new Shape(rows, padded);
        var codes = WeightInfo.DerivedUnitScaleCodes(name, shape, () => Encode(readCodes(), rows, k, padded));
        return (codes, scales);
    }

    /// <summary>
    /// A reader of the int8 codes round(value / row scale) of an f32 weight or constant [N, ...] (rows of K values: the product of the other
    /// dimensions, row-major) and the scale of each row; <see langword="null"/> when a row is not integer multiples of one scale (see the
    /// remarks of the class). A weight whose source is <see cref="ScaledCodesWeightSource"/> (#1743: a dequantization of int8 codes) gives the
    /// same codes and scales from its codes, without computing its values.
    /// </summary>
    private static (Func<sbyte[]> ReadCodes, float[] Scales)? Rows(Value w)
    {
        long rows = w.Shape[0].Fixed;
        long k = w.Shape.Dims.Skip(1).Aggregate(1L, (a, d) => a * d.Fixed);
        if (w.Kind == ValueKind.Weight && w.Weight is { InputOrder: null, Codebook: null, ScaleRowBlock: 0, Source: ScaledCodesWeightSource source } coded
            && coded.Type == DataType.F32 && source.Rows == rows && source.RowLength == k)
        {
            return CodedRows(source);
        }

        Func<float[]>? read = w.Kind switch
        {
            ValueKind.Weight when w.Weight is { InputOrder: null, Codebook: null, ScaleRowBlock: 0 } info && info.Type == DataType.F32 => () => WeightValues.ReadFloats(info),
            ValueKind.Constant when HostTensor.Of(w) is { } t && t.Type == DataType.F32 => () => MemoryMarshal.Cast<byte, float>(t.Data).ToArray(),
            _ => null,
        };
        if (read is null)
        {
            return null;
        }

        var values = read();
        var scales = new float[rows];
        bool all = true;
        Parallel.For(0L, rows, (r, state) =>
        {
            if (RowScale(values.AsSpan(checked((int)(r * k)), (int)k)) is { } s)
            {
                scales[r] = s;
            }
            else
            {
                all = false;
                state.Stop();
            }
        });
        if (!all)
        {
            return null;
        }

        return (() => Codes(read(), scales, k), scales);
    }

    /// <summary>
    /// <see cref="Rows"/> of a weight of int8 codes times row scales: the scale of a row is the one <see cref="RowScale"/> finds in its
    /// values (code · source scale, rounded to f32), computed over the distinct codes of the row, and its codes are round(value / scale) of
    /// those values (a table per row), so the result is the same as from the values.
    /// </summary>
    private static (Func<sbyte[]> ReadCodes, float[] Scales)? CodedRows(ScaledCodesWeightSource source)
    {
        long rows = source.Rows;
        long k = source.RowLength;
        var codes = source.ReadCodes();
        var scales = new float[rows];
        var tables = new sbyte[]?[rows];
        bool all = true;
        Parallel.For(0L, rows, (r, state) =>
        {
            Span<bool> present = stackalloc bool[256];
            foreach (sbyte c in codes.AsSpan(checked((int)(r * k)), (int)k))
            {
                present[c + 128] = true;
            }

            double sourceScale = source.Scales[r];
            Span<float> distinct = stackalloc float[256];
            int count = 0;
            for (int c = 0; c < 256; c++)
            {
                if (present[c])
                {
                    distinct[count++] = (float)((c - 128) * sourceScale);
                }
            }

            if (RowScale(distinct[..count]) is not { } scale)
            {
                all = false;
                state.Stop();
                return;
            }

            scales[r] = scale;
            sbyte[]? table = null;
            for (int c = 0; c < 256; c++)
            {
                if (present[c] && Code((float)((c - 128) * sourceScale), scale) is var code && code != c - 128)
                {
                    table ??= Enumerable.Range(-128, 256).Select(i => (sbyte)i).ToArray();
                    table[c] = code;
                }
            }

            tables[r] = table;
        });
        if (!all)
        {
            return null;
        }

        // The codes stay in the source; re-read them when the product's weight is produced.
        return (() =>
        {
            var result = tables.Any(t => t is not null) ? source.ReadCodes().AsSpan().ToArray() : source.ReadCodes();
            Parallel.For(0L, rows, r =>
            {
                if (tables[r] is { } table)
                {
                    foreach (ref sbyte c in result.AsSpan(checked((int)(r * k)), (int)k))
                    {
                        c = table[c + 128];
                    }
                }
            });
            return result;
        }, scales);
    }

    /// <summary>The codes round(value / row scale) of rows of <paramref name="k"/> values.</summary>
    private static sbyte[] Codes(float[] values, float[] scales, long k)
    {
        var codes = new sbyte[values.LongLength];
        Parallel.For(0, scales.Length, r =>
        {
            var row = values.AsSpan(checked((int)(r * k)), (int)k);
            var rowCodes = codes.AsSpan(checked((int)(r * k)), (int)k);
            for (int i = 0; i < row.Length; i++)
            {
                rowCodes[i] = Code(row[i], scales[r]);
            }
        });
        return codes;
    }

    /// <summary>The code round(<paramref name="value"/> / <paramref name="scale"/>) clamped to [-128, 127]; 0 for a zero scale.</summary>
    private static sbyte Code(float value, float scale)
        => scale == 0 ? (sbyte)0 : (sbyte)Math.Clamp((int)Math.Round(value / (double)scale), -128, 127);

    /// <summary>The scale of one weight row whose values are int8 codes times it, or <see langword="null"/> when there is none.</summary>
    private static float? RowScale(ReadOnlySpan<float> row)
    {
        float max = 0;
        foreach (float v in row)
        {
            if (!float.IsFinite(v))
            {
                return null;
            }

            max = Math.Max(max, Math.Abs(v));
        }

        if (max == 0)
        {
            return 0;
        }

        for (int code = 127; code >= 1; code--)
        {
            double scale = (double)max / code;
            if (IsMultiple(row, scale))
            {
                return (float)scale;
            }
        }

        return null;
    }

    /// <summary>Whether every value of <paramref name="row"/> is within <see cref="CodeTolerance"/> of an integer multiple of <paramref name="scale"/>.</summary>
    private static bool IsMultiple(ReadOnlySpan<float> row, double scale)
    {
        foreach (float v in row)
        {
            double c = v / scale;
            if (Math.Abs(c - Math.Round(c)) > CodeTolerance)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Q8_0 blocks ({ f16 d = 1; i8 q[32] }) of the codes, rows of <paramref name="k"/> codes padded with zero codes to <paramref name="padded"/>.</summary>
    private static byte[] Encode(sbyte[] codes, long rows, long k, long padded)
    {
        int blockBytes = (int)DataType.Q8_0.ByteSize(DataType.Q8_0.BlockSize);
        int blocksPerRow = (int)(padded / DataType.Q8_0.BlockSize);
        var bytes = new byte[rows * blocksPerRow * blockBytes];
        ushort one = BitConverter.HalfToUInt16Bits((Half)1f);
        Parallel.For(0L, rows, r =>
        {
            var rowCodes = MemoryMarshal.AsBytes(codes.AsSpan(checked((int)(r * k)), (int)k));
            for (int b = 0; b < blocksPerRow; b++)
            {
                var block = bytes.AsSpan(checked((int)((r * blocksPerRow + b) * blockBytes)), blockBytes);
                block[0] = (byte)one;
                block[1] = (byte)(one >> 8);
                int first = b * DataType.Q8_0.BlockSize;
                if (first < k)
                {
                    rowCodes.Slice(first, Math.Min((int)k - first, DataType.Q8_0.BlockSize)).CopyTo(block[2..]);
                }
            }
        });

        return bytes;
    }
}
