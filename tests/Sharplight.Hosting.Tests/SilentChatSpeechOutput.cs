using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Hosting.Tests;

/// <summary>A speech output of the service's own that never speaks (it only has to be set).</summary>
internal sealed class SilentChatSpeechOutput : IChatSpeechOutput
{
    public string DefaultVoice => "default";

    public ValueTask<IReadOnlyList<string>> GetVoicesAsync(CancellationToken cancellationToken = default) => new(["default"]);

    public ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, CancellationToken cancellationToken = default) => throw new NotSupportedException();
}
