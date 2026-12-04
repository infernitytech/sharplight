namespace Sharplight.Llm.Serving;

/// <summary>
/// Receives the final hidden states of a request's generated tokens (<see cref="GenerationRequest.HiddenStates"/>, #1058): a stage that reads them after the
/// language model, such as MiniCPM-o's speech token generator. The engine calls it on its scheduler thread, so implementations only copy and return.
/// </summary>
internal interface IHiddenStateSink
{
    /// <summary>
    /// Whether the sink also wants the prompt rows (#1029: Qwen2.5-Omni's talker reads the whole turn). The request then computes its whole prompt
    /// (<see cref="GenerationRequest.BypassPrefixCache"/> must be set, or cached prompt rows are never delivered) and positions count from the start of the
    /// prompt instead of the first generated token.
    /// </summary>
    public bool IncludesPrompt => false;

    /// <summary>
    /// Whether the request's next step may wait now (#1424): a voice that speaks while the text is generated and is working on its first audio, which the
    /// language model's steps on the same device would slow down. The engine skips its steps while every running request holds (another request in the step,
    /// or a queued one, ends the wait), polling this property about every millisecond; the sink bounds the hold itself. Called on the scheduler thread.
    /// </summary>
    public bool HoldsGeneration => false;

    /// <summary>
    /// The rows one step fed for the request at and after the prompt (from its start with <see cref="IncludesPrompt"/>): <paramref name="tokens"/> at positions
    /// <paramref name="position"/>, ... (the generated tokens in context order, 0 = the first generated token; with <see cref="IncludesPrompt"/>, 0 = the first
    /// prompt token) and their hidden states [tokens, width] row-major. A position can come again (a replay after preemption, or the
    /// token that replaced a rejected draft): the later rows win.
    /// </summary>
    /// <param name="position">The position of the first row among the generated tokens (with <see cref="IncludesPrompt"/>: in the whole context).</param>
    /// <param name="tokens">The fed tokens.</param>
    /// <param name="hidden">Their hidden states (valid during the call only).</param>
    public void Rows(int position, ReadOnlySpan<int> tokens, ReadOnlySpan<float> hidden);

    /// <summary>
    /// The request finished. Its fed generated tokens are those at positions below <paramref name="fed"/>: the generated tokens without the last one sampled
    /// (a stop token, or the token sampled when the length or a stop string ended it), which is never fed. Rows at or after that position (rejected drafts) are stale.
    /// </summary>
    /// <param name="reason">Why it finished.</param>
    /// <param name="fed">How many generated tokens were fed.</param>
    /// <param name="failure">The failure of an <see cref="FinishReason.Error"/>, or <see langword="null"/>.</param>
    public void Complete(FinishReason reason, int fed, Exception? failure);
}
