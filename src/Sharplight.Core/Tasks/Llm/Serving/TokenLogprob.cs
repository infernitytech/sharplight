namespace Sharplight.Llm.Serving;

/// <summary>Log-probability of a token and of the most likely alternatives.</summary>
/// <param name="Id">Vocabulary id of the sampled token (as <see cref="GeneratedToken.Id"/>).</param>
/// <param name="Text">The sampled token's text (as <see cref="GeneratedToken.Text"/>).</param>
/// <param name="Logprob">Natural-log probability of the sampled token under the model (before sampling filters).</param>
/// <param name="TopAlternatives">The most likely tokens at this position, best first (empty unless requested).</param>
public sealed record TokenLogprob(int Id, string Text, float Logprob, IReadOnlyList<TokenAlternative> TopAlternatives);
