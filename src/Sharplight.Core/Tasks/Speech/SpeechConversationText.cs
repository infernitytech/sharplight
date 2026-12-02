namespace Sharplight.Speech;

/// <summary>A piece of the text a conversation model produces, with its time.</summary>
/// <param name="Text">The decoded piece (with its leading space when the model starts a word).</param>
/// <param name="Time">The time of the frame it was produced in, from the start of the conversation.</param>
public sealed record SpeechConversationText(string Text, TimeSpan Time);
