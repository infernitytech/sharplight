using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Maps a convolution followed by a torch <c>BatchNorm2d</c> (tensors <c>weight</c>, <c>bias</c>, <c>running_mean</c>, <c>running_var</c>) to the
/// canonical form the Core graph builders read (<see cref="ConvNormalization"/>): the convolution's own weight and bias and the normalization
/// as <c>{canonical}.norm.scale</c> / <c>.shift</c> (<see cref="BatchNormValues"/>). The graph optimizer folds the normalization into the
/// convolution at load (#1527).
/// </summary>
internal static class HfConvBatchNorm
{
    /// <summary>Adds the convolution <paramref name="canonical"/> with its batch normalization to <paramref name="collector"/>.</summary>
    /// <param name="collector">The weights of the model.</param>
    /// <param name="canonical">The canonical name of the convolution (without <c>.weight</c>).</param>
    /// <param name="conv">The convolution weight [O, I, KH, KW].</param>
    /// <param name="convBias">The convolution's own bias [O], or <see langword="null"/> for a bias-free convolution.</param>
    /// <param name="norm">The normalization's tensor of a torch parameter name (<c>weight</c>, <c>bias</c>, <c>running_mean</c>, <c>running_var</c>).</param>
    /// <param name="epsilon">The variance epsilon.</param>
    public static void Add(HfWeightCollector collector, string canonical, WeightInfo conv, WeightInfo? convBias, Func<string, WeightInfo> norm, float epsilon)
    {
        collector.Add(WeightValues.ToF32(conv, canonical + ".weight"));
        if (convBias is not null)
        {
            collector.Add(WeightValues.ToF32(convBias, canonical + ".bias"));
        }

        var (scale, shift) = BatchNormValues.Weights(norm("weight"), norm("bias"), norm("running_mean"), norm("running_var"), epsilon,
            canonical + ConvNormalization.Suffix, new Shape(conv.Shape[0].Fixed, 1, 1));
        collector.Add(scale);
        collector.Add(shift);
    }
}
