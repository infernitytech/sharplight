namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// A chat model's own voice (#1058, <see cref="ModelServiceOptions.SpeechOutput"/>): MiniCPM-o 4.5 speaks its answers from the language model's hidden states (its
/// TTS model and token2wav, loaded beside the text model). Attach an answer from <see cref="BeginAnswerAsync"/> to a <see cref="ChatRequest.Speech"/> and read
/// the audio from it while or after the text is generated.
/// </summary>
public interface IChatSpeechOutput
{
    /// <summary>The voice used when a request names none.</summary>
    public string DefaultVoice { get; }

    /// <summary>The voices the model speaks with (MiniCPM-o: token2wav's prompt caches, <c>default</c> first); loads the speech models on first use.</summary>
    /// <param name="cancellationToken">Cancels a load.</param>
    public ValueTask<IReadOnlyList<string>> GetVoicesAsync(CancellationToken cancellationToken = default);

    /// <summary>Starts a spoken answer (loads the speech models on first use); one per request, <see cref="ChatRequest.N"/> must be 1.</summary>
    /// <param name="voice">The voice, or <see langword="null"/> for <see cref="DefaultVoice"/>.</param>
    /// <param name="cancellationToken">Cancels a load.</param>
    /// <exception cref="ArgumentException">The model has no voice <paramref name="voice"/>.</exception>
    public ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, CancellationToken cancellationToken = default);
}
