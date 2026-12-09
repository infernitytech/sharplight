using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// An answer that follows tool results does not end before its first token (#2639: Gemma 4 E4B, thinking off, puts up to ~30 % of its first token
/// after a tool result on end tokens, which left empty answers under the tool card).
/// </summary>
public sealed class ToolResultAnswerTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static readonly ToolCall Call = new("call_1", "calculate", """{"expression":"2+2"}""");

    private static async Task<ChatResult> AnswerAsync(ApiHost host, IReadOnlyList<ChatTurn> messages) =>
        await host.Model.Submit(new ChatRequest { Messages = messages, Sampling = SamplingOptions.Greedy, MaxTokens = 4 }, Ct)
            .CompleteAsync(Ct);

    [Fact]
    public async Task AnAnswerAfterAToolResult_GetsAtLeastOneToken()
    {
        await using var host = await ApiHost.Create();
        // The model ends at once (end of generation as its first token).
        host.Decoder.Script("");
        var afterTool = await AnswerAsync(host, [new ChatTurn("user", "What is 2+2?"), new ChatTurn("assistant", "", ToolCalls: [Call]), new ChatTurn("tool", "4", ToolCallId: "call_1")]);
        Assert.True(afterTool.Usage.CompletionTokens >= 1);
        Assert.NotEqual("", afterTool.Choices[0].Text);

        // Elsewhere the model may still end at once.
        var plain = await AnswerAsync(host, [new ChatTurn("user", "Say nothing.")]);
        Assert.Equal("", plain.Choices[0].Text);
        Assert.Equal(FinishReason.Stop, plain.Choices[0].Finish);
    }
}
