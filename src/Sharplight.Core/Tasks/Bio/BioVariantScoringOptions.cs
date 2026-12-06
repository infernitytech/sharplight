namespace Sharplight.Bio;

/// <summary>Options of <see cref="IBioSequenceModel.ScoreVariantsAsync"/>.</summary>
public sealed class BioVariantScoringOptions
{
    /// <summary>The scoring method. Default <see cref="BioVariantScoring.MaskedMarginal"/>.</summary>
    public BioVariantScoring Method { get; set; } = BioVariantScoring.MaskedMarginal;
}
