namespace Sharplight.Graph.Optimization;

/// <summary>The output-channel layout of a product <see cref="BatchNormFolding"/> folds a per-channel scale or shift into.</summary>
/// <param name="Axis">The output's channel axis.</param>
/// <param name="BiasIndex">The bias input, or −1 for a product without one (<c>MatMul</c>).</param>
/// <param name="Transposed">Whether the weight is a transposed convolution's [C, O/groups, ...]; else the output channel is the weight's first axis.</param>
internal readonly record struct FoldedProduct(int Axis, int BiasIndex, bool Transposed);
