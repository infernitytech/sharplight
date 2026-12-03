using Sharplight.Audio;
using Sharplight.Speech;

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

    /// <summary>
    /// The <see cref="VoiceProfile.Architecture"/> of the voices <see cref="CreateVoiceAsync"/> makes and the saved voices the model speaks with (MiniCPM-o 4.5:
    /// <c>minicpmo-token2wav</c>), or <see langword="null"/> when the model takes no voices from recordings.
    /// </summary>
    public string? VoiceArchitecture => null;

    /// <summary>
    /// Takes a voice from a recording and adds it to <see cref="GetVoicesAsync"/> (loads the speech models on first use). With a voice library (MiniCPM-o: the
    /// host's <see cref="VoiceLibrary"/>) the voice is saved there too, so it outlives the model and is found again by name after a reload.
    /// </summary>
    /// <param name="name">The voice's name (not a built-in voice's).</param>
    /// <param name="recording">The recording: the speaker alone (MiniCPM-o: at most 30 s).</param>
    /// <param name="cancellationToken">Stops between the stages.</param>
    /// <exception cref="NotSupportedException">The model takes no voices from recordings (its speech models were imported without the encoders cloning needs).</exception>
    public Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, CancellationToken cancellationToken = default)
        => throw new NotSupportedException("This chat model's voice takes no voices from recordings.");
}
