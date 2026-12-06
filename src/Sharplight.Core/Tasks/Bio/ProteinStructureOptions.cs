namespace Sharplight.Bio;

/// <summary>Options of <see cref="IProteinStructurePredictor.PredictStructureAsync"/>.</summary>
public sealed class ProteinStructureOptions
{
    /// <summary>
    /// Trunk recycles after the first pass (each feeds the previous pass's states and predicted distances back in), or <see langword="null"/> for
    /// the model's <see cref="IProteinStructurePredictor.DefaultRecycles"/> (ESMFold: 3, four trunk passes, as transformers' <c>infer</c>). 0 runs one
    /// pass: faster, usually less accurate.
    /// </summary>
    public int? Recycles { get; init; }
}
