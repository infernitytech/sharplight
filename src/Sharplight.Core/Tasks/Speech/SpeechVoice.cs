using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>
/// The voice a <see cref="ISpeechSynthesizer"/> speaks with: one of the model's own voices by name (<see cref="Named"/>), a recording of the voice
/// to clone with the words spoken in it (<see cref="FromRecording"/>), or a saved voice (<see cref="FromProfile"/>). Exactly one of
/// <see cref="Name"/>, <see cref="Recording"/> and <see cref="Profile"/> is set. A string converts to a named voice.
/// </summary>
public sealed record SpeechVoice
{
    private SpeechVoice()
    {
    }

    /// <summary>
    /// The name of one of the model's voices (<see cref="ISpeechSynthesizer.Voices"/>; Kyutai TTS also takes the path of a WAV recording here), or
    /// <see langword="null"/> when the voice is a recording or a profile.
    /// </summary>
    public string? Name { get; private init; }

    /// <summary>A recording of the voice to speak with (voice cloning; any rate and channel count), or <see langword="null"/>.</summary>
    public AudioBuffer? Recording { get; private init; }

    /// <summary>
    /// The words spoken in <see cref="Recording"/>, for models that align the recording with its text (F5-TTS, OmniVoice, Dia) or use it as an in-context
    /// prompt; <see langword="null"/> when not known. A <see cref="Profile"/> carries its own (<see cref="VoiceProfile.ReferenceText"/>).
    /// </summary>
    public string? RecordingText { get; private init; }

    /// <summary>A saved voice (<see cref="IVoiceCloner.CreateVoiceAsync"/>, <see cref="VoiceLibrary"/>) made for the model's family, or <see langword="null"/>.</summary>
    public VoiceProfile? Profile { get; private init; }

    /// <summary>One of the model's own voices.</summary>
    /// <param name="name">A name from <see cref="ISpeechSynthesizer.Voices"/>.</param>
    public static SpeechVoice Named(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        return new SpeechVoice { Name = name };
    }

    /// <summary>The voice of a recording (voice cloning), for models that take one.</summary>
    /// <param name="recording">The recording, any rate and channel count.</param>
    /// <param name="text">The words spoken in the recording, or <see langword="null"/> when not known (some models need them).</param>
    public static SpeechVoice FromRecording(AudioBuffer recording, string? text = null)
    {
        ArgumentNullException.ThrowIfNull(recording);
        return new SpeechVoice { Recording = recording, RecordingText = string.IsNullOrWhiteSpace(text) ? null : text };
    }

    /// <summary>A saved voice; its model family must be the model's.</summary>
    /// <param name="profile">The voice.</param>
    public static SpeechVoice FromProfile(VoiceProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        return new SpeechVoice { Profile = profile };
    }

    /// <summary>A named voice (<see cref="Named"/>); <see langword="null"/> stays <see langword="null"/> (the model's default voice).</summary>
    /// <param name="name">A name from <see cref="ISpeechSynthesizer.Voices"/>, or <see langword="null"/>.</param>
    public static implicit operator SpeechVoice?(string? name) => name is null ? null : Named(name);

    /// <summary>A saved voice (<see cref="FromProfile"/>); <see langword="null"/> stays <see langword="null"/>.</summary>
    /// <param name="profile">The voice, or <see langword="null"/>.</param>
    public static implicit operator SpeechVoice?(VoiceProfile? profile) => profile is null ? null : FromProfile(profile);

    /// <summary>A short description of the voice: its name, the profile's name or <c>reference</c> for a recording.</summary>
    public override string ToString() => Name ?? Profile?.Name ?? "reference";
}
