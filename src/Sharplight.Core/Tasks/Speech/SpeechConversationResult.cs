using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>The result of <see cref="ISpeechConversation.RespondAsync"/>.</summary>
/// <param name="Audio">The model's audio, aligned with the input (sample 0 is the moment the user's audio starts).</param>
/// <param name="Text">The text the model says (its text stream without padding).</param>
/// <param name="Words">The text pieces with the time each was produced, in order.</param>
public sealed record SpeechConversationResult(AudioBuffer Audio, string Text, IReadOnlyList<SpeechConversationText> Words) : IDisposable
{
    /// <summary>Disposes <see cref="Audio"/> (pooled samples, docs/api/buffers.md). Idempotent.</summary>
    public void Dispose() => Audio.Dispose();
}
