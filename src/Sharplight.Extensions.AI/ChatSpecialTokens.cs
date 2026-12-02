using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tokenizers;

namespace Sharplight.Extensions.AI;

/// <summary>
/// The control tokens the in-process chat backends keep visible when <see cref="TextGenerationOptions.SkipSpecialTokens"/> hides the rest
/// (#677): those the chat template writes, the reasoning markers (<see cref="ReasoningMarkers"/>, #693) and those named by the request's stop strings, as
/// <see cref="ModelService"/> does for served chats.
/// </summary>
internal sealed class ChatSpecialTokens(ITokenizer tokenizer, string? chatTemplate)
{
    private IReadOnlySet<int>? _protocol;

    /// <summary><paramref name="options"/> with <see cref="TextGenerationOptions.KeepSpecialTokens"/> filled in where it hides special tokens.</summary>
    public TextGenerationOptions Apply(TextGenerationOptions options)
    {
        if (!options.SkipSpecialTokens || options.KeepSpecialTokens is not null)
        {
            return options;
        }

        var keep = _protocol ??= SpecialTokenSets.ReferencedBy(tokenizer,
            [chatTemplate, ChatOutputParserOptions.DefaultReasoningStart, ChatOutputParserOptions.DefaultReasoningEnd, .. ReasoningMarkers.ForTemplate(chatTemplate).ControlTokens]);
        if (options.StopStrings.Count > 0)
        {
            var stops = SpecialTokenSets.ReferencedBy(tokenizer, options.StopStrings);
            if (stops.Count > 0)
            {
                keep = new HashSet<int>([.. keep, .. stops]);
            }
        }

        return options with { KeepSpecialTokens = keep };
    }
}
