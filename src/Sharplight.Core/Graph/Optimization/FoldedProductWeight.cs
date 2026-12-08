using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>The weight of a product as <see cref="BatchNormFolding"/> reads it to scale it per output channel.</summary>
/// <param name="Shape">The shape the product sees.</param>
/// <param name="Key">The name of the source inside the folded weight's name (<see cref="ChannelVector.Key"/>, plus the permutation of a permuted weight).</param>
/// <param name="Owner">The source weight, or <see langword="null"/> for a constant.</param>
/// <param name="Read">Reads the values in the layout of <paramref name="Shape"/>.</param>
internal sealed record FoldedProductWeight(Shape Shape, string Key, WeightInfo? Owner, Func<float[]> Read);
