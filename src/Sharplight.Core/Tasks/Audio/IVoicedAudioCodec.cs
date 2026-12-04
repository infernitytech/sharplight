using Sharplight.Speech;

namespace Sharplight.Audio;

/// <summary>
/// Implemented by audio codecs whose decoder speaks in a voice (take it from the codec with <see cref="Tasks.ITaskClient.GetService(Type, object?)"/>): MiniCPM-o 4.5's
/// token2wav turns S3 speech tokens into speech in one of its prompt-cache voices. <see cref="IAudioCodec.DecodeAsync"/> decodes in <see cref="DefaultVoice"/>;
/// <see cref="DecodeAsync(CodecCodes, string, CancellationToken)"/> in any of <see cref="Voices"/>. Voices taken from recordings come from <see cref="IVoiceCloner"/>
/// (the same client) and saved ones join with <see cref="AddVoice"/>.
/// </summary>
public interface IVoicedAudioCodec
{
    /// <summary>The <see cref="VoiceProfile.Architecture"/> of the saved voices the decoder takes (<see cref="AddVoice"/>; MiniCPM-o 4.5: <c>minicpmo-token2wav</c>).</summary>
    public string VoiceArchitecture { get; }

    /// <summary>The voice <see cref="IAudioCodec.DecodeAsync"/> decodes in.</summary>
    public string DefaultVoice { get; }

    /// <summary>The voices the decoder speaks with now: the built-in ones and those added (taken from recordings, <see cref="AddVoice"/>).</summary>
    public IReadOnlyList<string> Voices { get; }

    /// <summary>The model's own voices (always there; <see cref="RemoveVoice"/> keeps them).</summary>
    public IReadOnlyList<string> BuiltInVoices { get; }

    /// <summary>Decodes codes back to audio in a voice.</summary>
    /// <param name="codes">The codes.</param>
    /// <param name="voice">One of <see cref="Voices"/>.</param>
    /// <param name="cancellationToken">Stops decoding.</param>
    /// <returns>The audio; it owns pooled memory, the caller disposes it.</returns>
    /// <exception cref="ArgumentException">The decoder has no voice <paramref name="voice"/>.</exception>
    public Task<AudioBuffer> DecodeAsync(CodecCodes codes, string voice, CancellationToken cancellationToken = default);

    /// <summary>
    /// Adds a saved voice of the codec's family (<see cref="IVoiceCloner.VoiceArchitecture"/>) to <see cref="Voices"/> under its name, replacing an added voice of
    /// that name. Large conditioning is streamed from the library's file instead of read whole (use this, not <see cref="VoiceLibrary.Load"/>).
    /// </summary>
    /// <param name="library">The library.</param>
    /// <param name="name">The saved voice.</param>
    /// <exception cref="FileNotFoundException">The library has no such voice.</exception>
    /// <exception cref="ArgumentException">The voice is of another family or names a built-in voice.</exception>
    /// <exception cref="InvalidDataException">The voice does not fit the model.</exception>
    public void AddVoice(VoiceLibrary library, string name);

    /// <summary>Removes an added voice; built-in voices stay.</summary>
    /// <param name="name">The voice.</param>
    /// <returns>Whether a voice was removed.</returns>
    public bool RemoveVoice(string name);
}
