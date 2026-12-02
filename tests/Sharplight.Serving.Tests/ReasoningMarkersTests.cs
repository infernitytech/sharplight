using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>Detection of a chat template's reasoning markers (#693).</summary>
public sealed class ReasoningMarkersTests
{
    [Fact]
    public void Gemma4TemplateUsesTheThoughtChannel()
    {
        // The lines of Gemma 4's template that write the thought channel.
        const string template = "{%- if thinking_text and thinking_gate -%}{{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}{%- endif -%}" +
            "{%- if not enable_thinking -%}{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}";
        var markers = ReasoningMarkers.ForTemplate(template);
        Assert.Same(ReasoningMarkers.Gemma4Channel, markers);
        Assert.Equal("<|channel>thought", markers.Start);
        Assert.Equal("<channel|>", markers.End);
    }

    [Fact]
    public void ThinkTemplatesAndOthersKeepTheDefault()
    {
        Assert.Same(ReasoningMarkers.Think, ReasoningMarkers.Find("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        Assert.Null(ReasoningMarkers.Find("<|im_start|>assistant\n"));
        Assert.Null(ReasoningMarkers.Find(null));
        Assert.Null(ReasoningMarkers.Find("<|start|>assistant<|channel|>analysis<|message|>"));
        Assert.Same(ReasoningMarkers.Think, ReasoningMarkers.ForTemplate(null));
    }

    [Fact]
    public void PromptEndingInAnOpenThoughtChannelStartsInReasoning()
    {
        string start = ReasoningMarkers.Gemma4Channel.Start;
        Assert.True(ChatOutputParser.PromptEndsInReasoning("<|turn>model\n<|channel>thought\n", start));
        Assert.False(ChatOutputParser.PromptEndsInReasoning("<|turn>model\n<|channel>thought\n<channel|>", start));
        Assert.False(ChatOutputParser.PromptEndsInReasoning("<|turn>model\n", start));
    }

    [Fact]
    public void ParserSplitsTheThoughtChannelFedTokenByToken()
    {
        var m = ReasoningMarkers.Gemma4Channel;
        var parser = new ChatOutputParser(new ChatOutputParserOptions { ReasoningStart = m.Start, ReasoningEnd = m.End });
        var pieces = new List<ChatOutputPiece>();
        foreach (string token in new[] { "<|channel>", "thought", "\n", "The user", " asks.", "\n", "<channel|>", "17 * 3", " = 51" })
        {
            pieces.AddRange(parser.Push(token));
        }

        pieces.AddRange(parser.Complete());
        Assert.Equal("The user asks.", string.Concat(pieces.Where(p => p.Kind == ChatOutputPieceKind.Reasoning).Select(p => p.Text)));
        Assert.Equal("17 * 3 = 51", string.Concat(pieces.Where(p => p.Kind == ChatOutputPieceKind.Content).Select(p => p.Text)));
    }
}
