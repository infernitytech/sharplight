using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// Folds weight-normalized layers (<c>weight_g</c> / <c>weight_v</c>, or the parametrization's <c>original0</c> / <c>original1</c>, as
/// <c>torch.nn.utils.weight_norm</c> stores them) into plain weights. The one implementation every importer uses (#1528).
/// </summary>
internal static class WeightNormFolding
{
    // The two spellings of a weight-normalized layer's tensors: torch.nn.utils.weight_norm and its parametrization.
    private static readonly (string Gain, string Direction)[] s_suffixes =
    [
        (".weight_g", ".weight_v"),
        (".parametrizations.weight.original0", ".parametrizations.weight.original1"),
    ];

    /// <summary>
    /// Whether <paramref name="name"/> is the gain of a weight-normalized layer (<c>&lt;module&gt;.weight_g</c> or
    /// <c>&lt;module&gt;.parametrizations.weight.original0</c>).
    /// </summary>
    /// <param name="name">The tensor name.</param>
    /// <param name="module">The layer's name (<c>&lt;module&gt;</c>).</param>
    /// <param name="direction">The name of its direction tensor (same spelling).</param>
    public static bool IsGain(string name, out string module, out string direction)
    {
        ArgumentNullException.ThrowIfNull(name);
        foreach (var (gain, dir) in s_suffixes)
        {
            if (name.EndsWith(gain, StringComparison.Ordinal))
            {
                module = name[..^gain.Length];
                direction = module + dir;
                return true;
            }
        }

        module = "";
        direction = "";
        return false;
    }

    /// <summary>Whether <paramref name="name"/> is the direction of a weight-normalized layer (<c>.weight_v</c> or <c>.parametrizations.weight.original1</c>).</summary>
    /// <param name="name">The tensor name.</param>
    public static bool IsDirection(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        foreach (var (_, dir) in s_suffixes)
        {
            if (name.EndsWith(dir, StringComparison.Ordinal))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The tensors of a checkpoint with weight-normalized layers paired up, in the dictionary's order: every gain (either spelling, see
    /// <see cref="IsGain"/>) yields one entry named <c>&lt;module&gt;.weight</c> carrying the gain and its direction, the direction tensors are
    /// skipped, every other tensor yields as is. The caller folds pairs with <see cref="Fold"/> (or <see cref="FoldLastAxis"/>).
    /// </summary>
    /// <typeparam name="T">The checkpoint's tensor type.</typeparam>
    /// <param name="tensors">The tensors by name.</param>
    /// <exception cref="InvalidDataException">A gain has no direction tensor.</exception>
    public static IEnumerable<WeightNormPair<T>> Pairs<T>(IReadOnlyDictionary<string, T> tensors)
        where T : class
    {
        ArgumentNullException.ThrowIfNull(tensors);
        foreach (var (name, tensor) in tensors)
        {
            if (IsDirection(name))
            {
                continue;
            }

            if (IsGain(name, out string module, out string direction))
            {
                var v = tensors.TryGetValue(direction, out var d) ? d : throw new InvalidDataException($"The weight-normalized layer '{module}' has no '{direction}'.");
                yield return new WeightNormPair<T>(module + ".weight", tensor, v);
                continue;
            }

            yield return new WeightNormPair<T>(name, tensor, null);
        }
    }

    /// <summary>
    /// Adds every tensor of <paramref name="tensors"/> to <paramref name="weights"/> under <paramref name="prefix"/>, weight-normalized layers folded
    /// (<see cref="Pairs{T}"/>, <see cref="Fold"/>) into <c>&lt;prefix&gt;&lt;module&gt;.weight</c>; tensors <paramref name="toWeight"/> returns
    /// <see langword="null"/> for (unsupported types) are left out.
    /// </summary>
    /// <typeparam name="T">The checkpoint's tensor type.</typeparam>
    /// <param name="tensors">The tensors by name.</param>
    /// <param name="prefix">The canonical prefix.</param>
    /// <param name="toWeight">A weight view of a tensor, or <see langword="null"/> to skip it.</param>
    /// <param name="weights">Receives the weights.</param>
    public static void AddFolded<T>(IReadOnlyDictionary<string, T> tensors, string prefix, Func<T, WeightInfo?> toWeight, IDictionary<string, WeightInfo> weights)
        where T : class
    {
        ArgumentNullException.ThrowIfNull(toWeight);
        ArgumentNullException.ThrowIfNull(weights);
        foreach (var pair in Pairs(tensors))
        {
            if (toWeight(pair.Tensor) is not { } weight)
            {
                continue;
            }

            string name = prefix + pair.Name;
            weights[name] = pair.Direction is { } direction
                ? Fold(weight, toWeight(direction) ?? throw new InvalidDataException($"The direction of '{pair.Name}' has an unsupported type."), name)
                : weight.As(name);
        }
    }

    /// <summary>
    /// The effective weight <c>g · v / ‖v‖</c> with the norm taken per row of the first dimension of <paramref name="direction"/>, computed on first read as F32.
    /// </summary>
    /// <param name="gain">The gain <c>g</c>, one value per row of <paramref name="direction"/>.</param>
    /// <param name="direction">The direction <c>v</c>.</param>
    /// <param name="name">The canonical name of the folded weight.</param>
    public static WeightInfo Fold(WeightInfo gain, WeightInfo direction, string name)
        => WeightInfo.Derived(name, DataType.F32, direction.Shape, () =>
        {
            var g = WeightValues.ReadFloats(gain);
            var v = WeightValues.ReadFloats(direction);
            long rows = direction.Shape[0].Fixed;
            long per = v.Length / rows;
            for (long r = 0; r < rows; r++)
            {
                double norm = 0;
                for (long i = 0; i < per; i++)
                {
                    norm += (double)v[(r * per) + i] * v[(r * per) + i];
                }

                float scale = (float)(g[r] / Math.Sqrt(norm));
                for (long i = 0; i < per; i++)
                {
                    v[(r * per) + i] *= scale;
                }
            }

            return WeightValues.ToBytes(v);
        });

    /// <summary>
    /// The effective weight <c>g · v / ‖v‖</c> of a rank-3 weight normalized along its last axis (<c>weight_norm(dim=2)</c>, wav2vec2's
    /// positional convolution): the norm is taken per kernel position over the other two axes. Computed on first read as F32.
    /// </summary>
    /// <param name="gain">The gain <c>g</c>, one value per kernel position.</param>
    /// <param name="direction">The direction <c>v</c> [O, C, K].</param>
    /// <param name="name">The canonical name of the folded weight.</param>
    public static WeightInfo FoldLastAxis(WeightInfo gain, WeightInfo direction, string name)
        => WeightInfo.Derived(name, DataType.F32, direction.Shape, () =>
        {
            var g = WeightValues.ReadFloats(gain);
            var v = WeightValues.ReadFloats(direction);
            long last = direction.Shape[2].Fixed;
            var norms = new double[last];
            for (long i = 0; i < v.LongLength; i++)
            {
                norms[i % last] += (double)v[i] * v[i];
            }

            for (long i = 0; i < v.LongLength; i++)
            {
                long k = i % last;
                v[i] = (float)(v[i] * g[k] / Math.Sqrt(norms[k]));
            }

            return WeightValues.ToBytes(v);
        });

    /// <summary>The element-wise sum of two same-shaped weights (the two bias vectors of an LSTM layer), computed on first read as F32.</summary>
    /// <param name="a">The first weight.</param>
    /// <param name="b">The second weight.</param>
    /// <param name="name">The canonical name of the sum.</param>
    public static WeightInfo Sum(WeightInfo a, WeightInfo b, string name)
        => WeightInfo.Derived(name, DataType.F32, a.Shape, () =>
        {
            var x = WeightValues.ReadFloats(a);
            var y = WeightValues.ReadFloats(b);
            for (int i = 0; i < x.Length; i++)
            {
                x[i] += y[i];
            }

            return WeightValues.ToBytes(x);
        });
}
