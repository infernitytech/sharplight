using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>A chunk of <see cref="ISpeechConversation.RespondStreamingAsync"/>.</summary>
/// <param name="Audio">The model's next audio, continuing the previous update's.</param>
/// <param name="Words">The text pieces produced in the chunk's frames.</param>
/// <param name="Time">The time of the chunk's first sample, from the start of the conversation.</param>
public sealed record SpeechConversationUpdate(AudioBuffer Audio, IReadOnlyList<SpeechConversationText> Words, TimeSpan Time);
