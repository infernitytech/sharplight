namespace Sharplight.Bio;

/// <summary>
/// How <see cref="IBioSequenceModel.ScoreVariantsAsync"/> reads the residue probabilities: masked or wild-type marginals for masked language models
/// (Meier et al. 2021, ESM-1v), the log-likelihood ratio of whole sequences for causal ones (Evo).
/// </summary>
public enum BioVariantScoring
{
    /// <summary>One pass per substituted position with that position masked: log p(mutant) − log p(wild type) at the mask. The most accurate; one pass per distinct position.</summary>
    MaskedMarginal,

    /// <summary>One pass over the unmasked wild-type sequence; the ratio is read at each substituted position. Fastest.</summary>
    WildTypeMarginal,

    /// <summary>
    /// Causal models (<see cref="IBioSequenceModel.IsCausal"/>): the log-likelihood of the mutant sequence minus that of the wild type (sums over
    /// the tokens, <see cref="IBioSequenceModel.ScoreSequencesAsync"/>); one pass per variant plus one for the wild type.
    /// </summary>
    LogLikelihoodRatio,
}
