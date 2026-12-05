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
/// fail at their first values, so products whose activations are fake-quantized but whose weights are not keep their form.
/// </para>
/// <para>
/// Runs after <see cref="ProjectionMerge"/>, so merged Q / K / V projections (one quantized x) take one int8 product. Zero points other than
/// 0 (asymmetric uint8 activations), runtime scales and convolutions keep the float form.
/// </para>
/// </remarks>
internal sealed class QuantizedProducts : IGraphPass
{
    /// <summary>Largest distance of a weight value from a code (in codes) that still counts as that code.</summary>
    private const double CodeTolerance = 1e-3;

    /// <inheritdoc/>
    public string Name => GraphPasses.QuantizedProducts;

    /// <inheritdoc/>
    public bool RepeatUntilStable => false;

    /// <inheritdoc/>
    public bool RequiresStatelessModel => false;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var rewriter = new GraphRewriter(graph);
        var weights = new Dictionary<Value, (WeightInfo Codes, float[] Scales)?>();
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name != "MatMul" || n.Inputs.Length != 2 || n.Outputs.Length != 1 || n.Writes.Length > 0
                || IntegerActivations(n.Inputs[0]) is not var (codes, scale)
                || n.Inputs[1] is not { Type: var type } w || type != DataType.F32 || w.Rank != 2 || !GraphFacts.IsFullyStatic(w.Shape)
                || w.Shape[1].Fixed % DataType.Q8_0.BlockSize != 0)
            {
                continue;
            }

            if (!weights.TryGetValue(w, out var quantized))
            {
                weights[w] = quantized = Quantize(w);
            }

            if (quantized is not { } q)
            {
                continue;
            }

            var e = new NodeEmitter(rewriter, n);
            var product = e.Insert(n.Op, n.Attributes.With(StandardOps.F32ActivationsAttribute, false), codes, rewriter.NewWeight(q.Codes));
            var factors = new float[q.Scales.Length];
            for (int i = 0; i < factors.Length; i++)
            {
                factors[i] = scale * q.Scales[i];
            }

            var vector = rewriter.NewConstant($"{q.Codes.Name}.scales", DataType.F32, new Shape(factors.Length), MemoryMarshal.AsBytes(factors.AsSpan()).ToArray());
            if (!e.Finish(OpRegistry.Get("Mul"), Attributes.Empty, product, vector))
            {
                throw new InvalidOperationException($"Quantized products: the scaled product of {n.Output} does not give its shape.");
            }
        }

        return rewriter.Build();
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
    /// codes of a quantization).
    /// </summary>
    internal static bool IsInt8(Value v)
    {
        if (v.Type != DataType.F32 || PatternValues.Producer(v, "Clip") is not { } clip || clip.Inputs.Length != 1
            || PatternValues.Producer(clip.Inputs[0], "Round") is null
            || !clip.Attributes.Has("min") || !clip.Attributes.Has("max"))
        {
            return false;
        }

        float lo = clip.Attributes.Get("min", float.NegativeInfinity);
        float hi = clip.Attributes.Get("max", float.PositiveInfinity);
        return lo >= -128 && hi <= 127 && lo == MathF.Round(lo) && hi == MathF.Round(hi);
    }

    /// <summary>
    /// The int8 codes of an f32 weight or constant [N, K] as a <see cref="DataType.Q8_0"/> weight with unit block scales, and the scale
    /// of each row; <see langword="null"/> when a row is not integer multiples of one scale (see the remarks of the class).
    /// </summary>
    private static (WeightInfo Codes, float[] Scales)? Quantize(Value w)
    {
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

        long rows = w.Shape[0].Fixed;
        long k = w.Shape[1].Fixed;
        var values = read();
        var scales = new float[rows];
        for (long r = 0; r < rows; r++)
        {
            if (RowScale(values.AsSpan((int)(r * k), (int)k)) is not { } s)
            {
                return null;
            }

            scales[r] = s;
        }

        string name = (w.Weight?.Name ?? w.Name) + ".q8";
        var shape = new Shape(rows, k);
        var codes = WeightInfo.Derived(name, DataType.Q8_0, shape, () => Encode(read(), scales, rows, k));
        return (codes, scales);
    }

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

    /// <summary>Q8_0 blocks ({ f16 d = 1; i8 q[32] }) of the codes round(value / row scale).</summary>
    private static byte[] Encode(float[] values, float[] scales, long rows, long k)
    {
        int blockBytes = (int)DataType.Q8_0.ByteSize(DataType.Q8_0.BlockSize);
        int blocksPerRow = (int)(k / DataType.Q8_0.BlockSize);
        var bytes = new byte[rows * blocksPerRow * blockBytes];
        ushort one = BitConverter.HalfToUInt16Bits((Half)1f);
        for (long r = 0; r < rows; r++)
        {
            double scale = scales[r];
            for (int b = 0; b < blocksPerRow; b++)
            {
                long at = (r * blocksPerRow + b) * blockBytes;
                bytes[at] = (byte)one;
                bytes[at + 1] = (byte)(one >> 8);
                for (int i = 0; i < DataType.Q8_0.BlockSize; i++)
                {
                    float v = values[r * k + b * DataType.Q8_0.BlockSize + i];
                    int code = scale == 0 ? 0 : (int)Math.Round(v / scale);
                    bytes[at + 2 + i] = (byte)(sbyte)Math.Clamp(code, -128, 127);
                }
            }
        }

        return bytes;
    }
}
