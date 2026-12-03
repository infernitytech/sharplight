namespace Sharplight.Llm.Serving;

/// <summary>One of the most likely tokens at a position.</summary>
/// <param name="Id">Vocabulary id.</param>
/// <param name="Text">The token's text.</param>
/// <param name="Logprob">Natural-log probability.</param>
public readonly record struct TokenAlternative(int Id, string Text, float Logprob);
