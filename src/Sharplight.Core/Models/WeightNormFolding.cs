using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// Folds weight-normalized layers (<c>weight_g</c> / <c>weight_v</c>, or the parametrization's <c>original0</c> / <c>original1</c>, as
/// <c>torch.nn.utils.weight_norm</c> stores them) into plain weights. The one implementation every importer uses (#1528).
/// </summary>
internal static class WeightNormFolding
{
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
