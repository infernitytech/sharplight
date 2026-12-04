namespace Sharplight.Models;

/// <summary>
/// One entry of <see cref="WeightNormFolding.Pairs{T}"/>: a plain tensor (<see cref="Direction"/> is <see langword="null"/>), or a weight-normalized
/// layer whose gain is <see cref="Tensor"/> and whose direction is <see cref="Direction"/>.
/// </summary>
/// <typeparam name="T">The checkpoint's tensor type.</typeparam>
/// <param name="Name">The tensor's name, or for a weight-normalized pair the folded weight's name (<c>&lt;module&gt;.weight</c>).</param>
/// <param name="Tensor">The tensor, or the gain <c>g</c> of a pair.</param>
/// <param name="Direction">The direction <c>v</c> of a pair, or <see langword="null"/>.</param>
internal readonly record struct WeightNormPair<T>(string Name, T Tensor, T? Direction)
    where T : class
{
    /// <summary>Whether this is a weight-normalized pair to fold.</summary>
    public bool IsFolded => Direction is not null;
}
