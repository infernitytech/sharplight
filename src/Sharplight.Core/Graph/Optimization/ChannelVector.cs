using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// A per-channel f32 operand of an elementwise node, as <see cref="BatchNormFolding"/> folds it: a float constant or a float weight whose
/// values vary along one axis (<see cref="Count"/> values, or one value for all channels), read lazily.
/// </summary>
internal sealed class ChannelVector
{
    /// <summary>The weights derived from each source weight, by name.</summary>
    private static readonly ConditionalWeakTable<WeightInfo, ConcurrentDictionary<string, WeightInfo>> s_derived = new();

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
    /// A name for <paramref name="v"/> inside the name of a weight derived from it: a weight's name (unique in a definition), or a constant's name
    /// with a hash of its bytes (constant names need not be unique). Never contains <c>+</c>, which names merged projections in packages.
    /// </summary>
    public static string Key(Value v)
    {
        if (v.Kind == ValueKind.Weight && v.Weight is { } w)
        {
            return w.Name;
        }

        var hash = new HashCode();
        hash.AddBytes(v.ConstantData ?? []);
        return $"{v.Name.Replace('+', '_')}#{(uint)hash.ToHashCode():x8}";
    }

    /// <summary>
    /// A new operand holding <paramref name="compute"/>'s values with <paramref name="shape"/>: a constant computed now when
    /// <paramref name="owner"/> is null (no source is a weight), else a lazily computed f32 weight named <paramref name="name"/>. The weight is
    /// created once per owner and name, so the graphs of one definition that fold the same weights share it (a package stores each name once).
    /// </summary>
    public static Value Create(GraphRewriter rewriter, string name, Shape shape, WeightInfo? owner, Func<float[]> compute)
    {
        if (owner is null)
        {
            return rewriter.NewConstant(name, DataType.F32, shape, WeightValues.ToBytes(compute()));
        }

        var derived = s_derived.GetOrCreateValue(owner).GetOrAdd(name, n => WeightInfo.Derived(n, DataType.F32, shape, () => WeightValues.ToBytes(compute())));
        return rewriter.NewWeight(derived);
    }
}
