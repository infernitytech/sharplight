using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>What <see cref="PackageTools.Quantize"/> did with one weight.</summary>
/// <param name="Name">The weight.</param>
/// <param name="From">Its storage type in the input package.</param>
/// <param name="To">Its storage type in the result (<paramref name="From"/> when kept).</param>
/// <param name="Reason">Why it was kept or which rule chose the type (e.g. <c>"product weight"</c>, <c>"not a matrix weight"</c>).</param>
public sealed record WeightQuantizeDecision(string Name, DataType From, DataType To, string Reason)
{
    /// <summary>Whether the weight changes type.</summary>
    public bool Converted => From != To;
}
