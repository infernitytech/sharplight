using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>The result of <see cref="ISpeechConversation.RespondAsync"/>.</summary>
/// <param name="Audio">The model's audio, aligned with the input (sample 0 is the moment the user's audio starts).</param>
/// <param name="Text">The text the model says (its text stream without padding).</param>
/// <param name="Words">The text pieces with the time each was produced, in order.</param>
public sealed record SpeechConversationResult(AudioBuffer Audio, string Text, IReadOnlyList<SpeechConversationText> Words);

/// <summary>A piece of the text a conversation model produces, with its time.</summary>
/// <param name="Text">The decoded piece (with its leading space when the model starts a word).</param>
/// <param name="Time">The time of the frame it was produced in, from the start of the conversation.</param>
public sealed record SpeechConversationText(string Text, TimeSpan Time);

/// <summary>A chunk of <see cref="ISpeechConversation.ConverseAsync"/>.</summary>
/// <param name="Audio">The model's next audio, continuing the previous update's.</param>
/// <param name="Words">The text pieces produced in the chunk's frames.</param>
/// <param name="Time">The time of the chunk's first sample, from the start of the conversation.</param>
public sealed record SpeechConversationUpdate(AudioBuffer Audio, IReadOnlyList<SpeechConversationText> Words, TimeSpan Time);
