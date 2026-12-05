using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Graph-side inference batch norms over raw PyTorch running statistics (#1552, #1568): a weight lookup wrapped by <see cref="With"/> also
/// answers <c>{norm}norm.scale</c> / <c>.shift</c> ([C], a norm over the last axis of [rows, C]) and <c>{norm}norm2d.scale</c> / <c>.shift</c>
/// ([C, 1], a norm over axis 1 of [frames, C, frequency]) for every norm prefix <c>{norm}</c> (ending with a dot) that has
/// <c>running_mean</c> / <c>running_var</c>, computed lazily with <see cref="BatchNormValues.Weights"/> (a norm without <c>weight</c> /
/// <c>bias</c> uses 1 / 0). <see cref="BatchNorm"/> / <see cref="BatchNorm2d"/> emit <c>x · scale + shift</c>, which the graph optimizer folds
/// into a convolution directly before it (<c>Graph.Optimization.BatchNormFolding</c>).
/// </summary>
internal static class BatchNormWeights
{
    /// <summary>The name of the derived weights of a norm over the last axis of [rows, C] below the norm's prefix.</summary>
    public const string NormSuffix = "norm";

    /// <summary>The name of the derived weights of a norm over axis 1 of [frames, C, frequency] below the norm's prefix.</summary>
    public const string Norm2dSuffix = "norm2d";

    /// <summary>The model's weights plus every batch norm's derived scale and shift, computed when first looked up.</summary>
    /// <param name="weights">Looks up the model's weights.</param>
    /// <param name="eps">The norms' epsilon.</param>
    public static Func<string, WeightInfo?> With(Func<string, WeightInfo?> weights, float eps)
    {
        var derived = new System.Collections.Concurrent.ConcurrentDictionary<string, WeightInfo?>(StringComparer.Ordinal);
        return name => weights(name) ?? derived.GetOrAdd(name, n => Derive(weights, n, eps));
    }

    /// <summary>
    /// Inference batch norm <c>x · {norm}norm.scale + {norm}norm.shift</c> over the last axis of [rows, C], or <paramref name="x"/> when the
    /// norm has no running statistics (an export that folded it into the convolution before it).
    /// </summary>
    /// <param name="b">The graph builder (over a lookup wrapped by <see cref="With"/>).</param>
    /// <param name="x">The input [rows, C].</param>
    /// <param name="norm">The norm's prefix, ending with a dot.</param>
    public static Value BatchNorm(GraphBuilder b, Value x, string norm) => ScaleShift(b, x, norm + NormSuffix);

    /// <summary>Inference batch norm over axis 1 of [frames, C, frequency] (<see cref="BatchNorm"/> with [C, 1] weights).</summary>
    /// <param name="b">The graph builder (over a lookup wrapped by <see cref="With"/>).</param>
    /// <param name="x">The input [frames, C, frequency].</param>
    /// <param name="norm">The norm's prefix, ending with a dot.</param>
    public static Value BatchNorm2d(GraphBuilder b, Value x, string norm) => ScaleShift(b, x, norm + Norm2dSuffix);

    private static Value ScaleShift(GraphBuilder b, Value x, string norm)
        => b.TryWeight(norm + ".scale") is { } scale ? b.Add(b.Mul(x, scale), b.Weight(norm + ".shift")) : x;

    private static WeightInfo? Derive(Func<string, WeightInfo?> weights, string name, float eps)
    {
        foreach (var suffix in (string[])[NormSuffix, Norm2dSuffix])
        {
            foreach (var part in (string[])[".scale", ".shift"])
            {
                if (!name.EndsWith(suffix + part, StringComparison.Ordinal))
                {
                    continue;
                }

                string n = name[..^(suffix + part).Length];
                if (weights(n + "running_mean") is not { } mean || weights(n + "running_var") is not { } variance)
                {
                    return null;
                }

                long channels = mean.Shape.Elements();
                var shape = suffix == NormSuffix ? new Shape(channels) : new Shape(channels, 1);
                var (scale, shift) = BatchNormValues.Weights(weights(n + "weight"), weights(n + "bias"), mean, variance, eps, n + suffix, shape);
                return part == ".scale" ? scale : shift;
            }
        }

        return null;
    }
}
