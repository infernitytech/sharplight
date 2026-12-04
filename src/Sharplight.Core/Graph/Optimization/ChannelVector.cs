using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// A per-channel f32 operand of an elementwise node, as <see cref="BatchNormFolding"/> folds it: a float constant or a float weight whose
/// values vary along one axis (<see cref="Count"/> values, or one value for all channels), read lazily.
/// </summary>
internal sealed class ChannelVector
{
    private readonly Func<float[]> _read;

    private ChannelVector(Value value, long count, Func<float[]> read, bool isWeight)
    {
        Value = value;
        Count = count;
        _read = read;
        IsWeight = isWeight;
    }

    /// <summary>The operand.</summary>
    public Value Value { get; }

    /// <summary>The number of channels.</summary>
    public long Count { get; }

    /// <summary>Whether the operand is a weight (its values are read from the weight source when needed), else a constant.</summary>
    public bool IsWeight { get; }

    /// <summary>The operand's values, one per channel (a one-element operand repeated).</summary>
    public float[] Read() => _read();

    /// <summary>
    /// <paramref name="v"/> as a channel vector of <paramref name="count"/> channels along <paramref name="axis"/> of a rank-<paramref name="rank"/>
    /// tensor it is broadcast against (every other axis 1, the rank not above <paramref name="rank"/>), or a one-element operand; else
    /// <see langword="null"/>.
    /// </summary>
    public static ChannelVector? Of(Value v, int axis, int rank, long count)
    {
        if (v.Rank > rank || !GraphFacts.IsFullyStatic(v.Shape))
        {
            return null;
        }

        long elements = v.Shape.Elements();
        if (elements != count && elements != 1)
        {
            return null;
        }

        for (int j = 0; j < v.Rank; j++)
        {
            int aligned = rank - v.Rank + j;
            long d = v.Shape[j].Fixed;
            if (d != 1 && (aligned != axis || d != count))
            {
                return null;
            }
        }

        if (v.Kind == ValueKind.Constant && HostTensor.Of(v) is { } t && HostTensor.IsFloatLike(t.Type))
        {
            var values = new float[count];
            for (long i = 0; i < count; i++)
            {
                values[i] = t.ReadFloat(elements == 1 ? 0 : i);
            }

            return new ChannelVector(v, count, () => (float[])values.Clone(), isWeight: false);
        }

        if (v.Kind == ValueKind.Weight && v.Weight is { InputOrder: null, Codebook: null } w && WeightValues.IsFloat(w.Type))
        {
            return new ChannelVector(v, count, () =>
            {
                var values = WeightValues.ReadFloats(w);
                return elements == 1 ? [.. Enumerable.Repeat(values[0], (int)count)] : values;
            }, isWeight: true);
        }

        return null;
    }

    /// <summary>
    /// A new operand holding <paramref name="compute"/>'s values with <paramref name="shape"/>: a constant computed now when no source is a weight,
    /// else a lazily computed f32 weight named <paramref name="name"/>.
    /// </summary>
    public static Value Create(GraphRewriter rewriter, string name, Shape shape, bool lazy, Func<float[]> compute)
    {
        if (!lazy)
        {
            return rewriter.NewConstant(name, DataType.F32, shape, WeightValues.ToBytes(compute()));
        }

        return rewriter.NewWeight(WeightInfo.Derived(name, DataType.F32, shape, () => WeightValues.ToBytes(compute())));
    }
}
