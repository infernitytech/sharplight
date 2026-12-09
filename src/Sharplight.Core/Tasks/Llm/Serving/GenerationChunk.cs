namespace Sharplight.Llm.Serving;

/// <summary>
/// One streamed piece of a generation. Content chunks carry <see cref="Text"/>; the last chunk has <see cref="Finish"/> and
/// <see cref="Usage"/> set (and <see cref="Failure"/> when it ended in an error).
/// </summary>
/// <param name="Text">New text; empty for chunks that carry only log-probabilities or the finish information.</param>
/// <param name="Logprobs">Log-probabilities of the tokens behind this chunk, when requested.</param>
/// <param name="Finish">Set on the last chunk only.</param>
/// <param name="Usage">Set on the last chunk only.</param>
/// <param name="Failure">
/// Why the generation failed when <paramref name="Finish"/> is <see cref="FinishReason.Error"/> (its message is the error text), e.g. a
/// <see cref="Runtime.DeviceLostException"/>: the device must be reopened before the model serves again. A <see cref="TimeoutException"/> when a
/// running request exceeded its <see cref="GenerationRequestBase.Timeout"/>. Null otherwise.
/// </param>
/// <param name="StopSequence">The stop string that ended the generation (it is not part of the text), if that was the reason.</param>
/// <param name="Timings">Set on the last chunk only: where the request's time went.</param>
public sealed record GenerationChunk(
    string Text,
    IReadOnlyList<TokenLogprob>? Logprobs = null,
    FinishReason? Finish = null,
    GenerationUsage? Usage = null,
    Exception? Failure = null,
    string? StopSequence = null,
    GenerationTimings? Timings = null)
{
    /// <summary>
    /// Generated tokens this chunk accounts for: the tokens committed since the previous chunk (a token whose text the decoder or the
    /// stop-string filter still holds is counted with the chunk that carries its text; the last chunk carries the rest), so the counts of a
    /// request's chunks add up to <see cref="GenerationUsage.CompletionTokens"/>. 0 from an engine that does not report them.
    /// </summary>
    public int TokenCount { get; init; }
}
