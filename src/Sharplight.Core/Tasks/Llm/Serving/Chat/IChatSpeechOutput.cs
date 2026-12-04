using Sharplight.Audio;
using Sharplight.Speech;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// A chat model's own voice (#1058, <see cref="ModelServiceOptions.SpeechOutput"/>): MiniCPM-o 4.5 speaks its answers from the language model's hidden states (its
/// TTS model and token2wav, loaded beside the text model). Attach an answer from <see cref="BeginAnswerAsync"/> to a <see cref="ChatRequest.Speech"/> and read
/// the audio from it while or after the text is generated. A multi-tenant host passes each request's voice library (<see cref="VoiceLibrary"/>, #1222) to every call:
/// the saved voices are then that library's only, so tenants' voices of the same name neither collide nor leak into each other's answers.
/// </summary>
public interface IChatSpeechOutput
{
    /// <summary>The voice used when a request names none.</summary>
    public string DefaultVoice { get; }

    /// <summary>
    /// The sample rate of the spoken answers (<see cref="ChatSpokenAnswer.ReadAudioAsync"/>; a spoken conversation, <see cref="ChatSpeechConversation"/>, reports it
    /// before the first answer). Default 24 kHz, the rate of MiniCPM-o's and Qwen2.5-Omni's token2wav.
    /// </summary>
    public int SampleRate => 24000;

    /// <summary>The voices the model speaks with (MiniCPM-o: token2wav's prompt caches, <c>default</c> first); loads the speech models on first use.</summary>
    /// <param name="library">
    /// The caller's voice library (a tenant's): the built-in voices and that library's saved voices of <see cref="VoiceArchitecture"/>; <see langword="null"/> for
    /// the model's own (MiniCPM-o: <see cref="Hosting.ChatModelOptions.VoiceLibrary"/>, else the voices taken in memory).
    /// </param>
    /// <param name="cancellationToken">Cancels a load.</param>
    public ValueTask<IReadOnlyList<string>> GetVoicesAsync(VoiceLibrary? library = null, CancellationToken cancellationToken = default);

    /// <summary>Starts a spoken answer (loads the speech models on first use); one per request, <see cref="ChatRequest.N"/> must be 1.</summary>
    /// <param name="voice">The voice, or <see langword="null"/> for <see cref="DefaultVoice"/>.</param>
    /// <param name="library">
    /// The caller's voice library (a tenant's), where a saved <paramref name="voice"/> is looked up instead of the model's; <see langword="null"/> for the model's own.
    /// </param>
    /// <param name="cancellationToken">Cancels a load.</param>
    /// <exception cref="ArgumentException">The model has no voice <paramref name="voice"/> (in <paramref name="library"/>).</exception>
    public ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, VoiceLibrary? library = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// The <see cref="VoiceProfile.Architecture"/> of the voices <see cref="CreateVoiceAsync"/> makes and the saved voices the model speaks with (MiniCPM-o 4.5:
    /// <c>minicpmo-token2wav</c>), or <see langword="null"/> when the model takes no voices from recordings.
    /// </summary>
    public string? VoiceArchitecture => null;

    /// <summary>
    /// Takes a voice from a recording and adds it to <see cref="GetVoicesAsync"/> (loads the speech models on first use). With a voice library (the caller's, else
    /// the model's: MiniCPM-o's <see cref="Hosting.ChatModelOptions.VoiceLibrary"/>) the voice is saved there, so it outlives the model and is found again by name
    /// after a reload; without one it is kept in memory.
    /// </summary>
    /// <param name="name">The voice's name (not a built-in voice's).</param>
    /// <param name="recording">The recording: the speaker alone (MiniCPM-o: at most 30 s).</param>
    /// <param name="library">
    /// The caller's voice library (a tenant's): the voice is saved there (its bounds apply, <see cref="VoiceLibraryFullException"/>) and only that library's
    /// callers see it; <see langword="null"/> for the model's own.
    /// </param>
    /// <param name="cancellationToken">Stops between the stages.</param>
    /// <exception cref="NotSupportedException">The model takes no voices from recordings (its speech models were imported without the encoders cloning needs).</exception>
    public Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, VoiceLibrary? library = null, CancellationToken cancellationToken = default)
        => throw new NotSupportedException("This chat model's voice takes no voices from recordings.");
}
