namespace Sharplight.Llm.Serving.Chat;

/// <summary>The outcome of <see cref="ModelService.WarmUpAsync"/>.</summary>
/// <param name="PromptTokens">Tokens of the prefix that were prefilled (or found cached).</param>
/// <param name="CachedTokens">Of those, the tokens that were in the prefix cache already.</param>
/// <param name="Timings">Where the time went; <see cref="GenerationTimings.Prefill"/> is the prefill of the uncached part.</param>
public readonly record struct ChatWarmUpResult(int PromptTokens, int CachedTokens, GenerationTimings Timings);
