namespace Sharplight.Bio;

/// <summary>The log-likelihood of one sequence under a causal model (<see cref="IBioSequenceModel.ScoreSequencesAsync"/>).</summary>
/// <param name="LogLikelihood">Σ log p(token | the tokens before it) over the scored tokens (natural log).</param>
/// <param name="ScoredTokens">The tokens scored: all but the first.</param>
public sealed record BioSequenceLikelihood(double LogLikelihood, int ScoredTokens)
{
    /// <summary>The mean log-probability per scored token (0 when no token is scored).</summary>
    public double MeanLogLikelihood => ScoredTokens == 0 ? 0 : LogLikelihood / ScoredTokens;
}
