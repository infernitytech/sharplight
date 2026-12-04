namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// A chat model's own voice that samples its speech codes and takes that sampling per answer (Qwen2.5-Omni's talker): <see cref="ChatSpeechConversation"/> passes
/// <see cref="Speech.SpeechConversationOptions.AudioSampling"/> through it.
/// </summary>
internal interface ISampledChatSpeechOutput : IChatSpeechOutput
{
    /// <summary>Starts a spoken answer with the conversation's audio sampling.</summary>
    /// <param name="voice">The voice, or <see langword="null"/> for <see cref="IChatSpeechOutput.DefaultVoice"/>.</param>
    /// <param name="requested">
    /// The conversation's <see cref="Speech.SpeechConversationOptions.AudioSampling"/>: left at its defaults (only a seed, or nothing), the voice's own sampling with
    /// that seed.
    /// </param>
    /// <param name="cancellationToken">Cancels a load.</param>
    /// <exception cref="ArgumentException">The model has no voice <paramref name="voice"/>.</exception>
    public ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice, SamplingOptions requested, CancellationToken cancellationToken);
}
