using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tokenizers;

namespace Sharplight.Extensions.AI;

/// <summary>
/// The control tokens the in-process chat backends keep visible when <see cref="TextGenerationOptions.SkipSpecialTokens"/> hides the rest
/// (#677): those the chat template writes, the tool-call markers of the template's formats (<see cref="ToolCallFormats.ForTemplate"/>:
/// Phi-4-mini's template never writes its <c>&lt;|tool_call|&gt;</c>, #2812), the reasoning markers (<see cref="ReasoningMarkers"/>, #693), content markup such as DeepSeek-OCR's
/// <c>&lt;td&gt;</c> / <c>&lt;tr&gt;</c> (<see cref="SpecialTokenSets.Markup"/>, #2181) and those named by the request's stop strings, as <see cref="ModelService"/>
/// does for served chats.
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

        var keep = _protocol ??= new HashSet<int>([
            .. SpecialTokenSets.ReferencedBy(tokenizer,
                [chatTemplate, ChatOutputParserOptions.DefaultReasoningStart, ChatOutputParserOptions.DefaultReasoningEnd, .. ReasoningMarkers.ForTemplate(chatTemplate).ControlTokens,
                .. ToolCallFormats.ForTemplate(chatTemplate).SelectMany(f => new[] { f.StartMarker, f.EndMarker })]),
            .. SpecialTokenSets.Markup(tokenizer)]);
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
