namespace Sharplight.Bio;

/// <summary>How <see cref="IBioSequenceModel.ScoreVariantsAsync"/> reads the residue probabilities (Meier et al. 2021, ESM-1v).</summary>
public enum BioVariantScoring
{
    /// <summary>One pass per substituted position with that position masked: log p(mutant) − log p(wild type) at the mask. The most accurate; one pass per distinct position.</summary>
    MaskedMarginal,

    /// <summary>One pass over the unmasked wild-type sequence; the ratio is read at each substituted position. Fastest.</summary>
    WildTypeMarginal,
}
