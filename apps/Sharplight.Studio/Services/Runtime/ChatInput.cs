using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>A chat request from the app: the conversation and how to sample.</summary>
/// <param name="Messages">System, user and assistant messages, oldest first.</param>
/// <param name="Sampling">Sampling settings and the answer length limit.</param>
/// <param name="EnableThinking">Let reasoning models think first (passed to the chat template).</param>
internal sealed record ChatInput(IReadOnlyList<ChatInputMessage> Messages, SamplingSettings Sampling, bool EnableThinking)
{
    /// <summary>True when any message carries an image.</summary>
    public bool HasImages => Messages.Any(message => message.Images.Count > 0);

    /// <summary>True when any message carries a recording.</summary>
    public bool HasAudio => Messages.Any(message => message.Audio.Count > 0);

    /// <summary>True when any message carries a video.</summary>
    public bool HasVideo => Messages.Any(message => message.Video.Count > 0);

    /// <summary>Speak the answer in the chat model's own voice when it has one (<see cref="ChatVoice"/>); null: text only.</summary>
    public ChatVoice? Voice { get; init; }
}
