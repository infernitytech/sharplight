namespace Sharplight.Bio;

/// <summary>Options of <see cref="IBioSequenceModel.ScoreVariantsAsync"/>.</summary>
public sealed class BioVariantScoringOptions
{
    /// <summary>
    /// The scoring method, or <see langword="null"/> (the default) for the model's own: <see cref="BioVariantScoring.MaskedMarginal"/> for masked
    /// language models, <see cref="BioVariantScoring.LogLikelihoodRatio"/> for causal ones.
    /// </summary>
    public BioVariantScoring? Method { get; set; }
}
