using System.Text;
using Microsoft.Extensions.AI;
using Sharplight.Extensions.AI;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Reasoning tokens in the usage (#2648, <see cref="GenerationUsage.ReasoningTokens"/>): the tokens a chat choice spent inside its reasoning block,
/// markers included, counted from the engine's per-chunk token counts (<see cref="GenerationChunk.TokenCount"/>) and reported as OpenAI
/// <c>completion_tokens_details.reasoning_tokens</c>, Responses <c>output_tokens_details.reasoning_tokens</c> and MEAI <c>ReasoningTokenCount</c>.
/// </summary>
public sealed class ReasoningTokensTests
{
    private static int[] Bytes(string text) => [.. Encoding.UTF8.GetBytes(text).Select(b => (int)b)];

    /// <summary><c>&lt;think&gt;</c> (one control token) + "ré" (3 byte tokens, é split over two) + "&lt;/think&gt;" (8) = 12 reasoning tokens, then "aaa".</summary>
    private static readonly int[] Thinking = [FakeTokenizer.Think, .. Bytes("ré"), .. Bytes("</think>"), .. Bytes("aaa")];
    private const int ReasoningCount = 1 + 3 + 8;
    private const int Completion = ReasoningCount + 3;

    private static async Task<ChatResult> Run(ApiHost h, int n = 1) =>
        await h.Model.Submit(new ChatRequest
        {
            Messages = [new("user", "hi")], Reasoning = ChatReasoning.On, MaxTokens = 50, Sampling = SamplingOptions.Greedy, N = n,
        }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);

    [Fact]
    public async Task ReasoningBlock_TokensAreCountedWithTheirMarkers()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.ScriptTokens(Thinking);
        var result = await Run(h);
        var c = result.Choices[0];
        Assert.Equal("ré", c.Reasoning);
        Assert.Equal("aaa", c.Text);
        Assert.Equal(Completion, c.Usage.CompletionTokens);
        Assert.Equal(ReasoningCount, c.Usage.ReasoningTokens);
        Assert.Equal(ReasoningCount, result.Usage.ReasoningTokens);
    }

    [Fact]
    public async Task SeveralChoices_AddUp()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.ScriptTokens(Thinking);
        var result = await Run(h, n: 2);
        Assert.All(result.Choices, c => Assert.Equal(ReasoningCount, c.Usage.ReasoningTokens));
        Assert.Equal(2 * ReasoningCount, result.Usage.ReasoningTokens);
        Assert.Equal(2 * Completion, result.Usage.CompletionTokens);
    }

    [Fact]
    public async Task AnswerWithoutReasoning_HasNone()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Script("hello");
        var c = (await Run(h)).Choices[0];
        Assert.Equal("hello", c.Text);
        Assert.Equal(5, c.Usage.CompletionTokens);
        Assert.Equal(0, c.Usage.ReasoningTokens);
    }

    [Fact]
    public async Task ReasoningCutByTheLimit_IsAllReasoning()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.ScriptTokens([FakeTokenizer.Think, .. Bytes("rrrrrrrrrrrrrrrrrrrr")]);
        var c = (await h.Model.Submit(new ChatRequest
        {
            Messages = [new("user", "hi")], Reasoning = ChatReasoning.On, MaxTokens = 6, Sampling = SamplingOptions.Greedy,
        }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Choices[0];
        Assert.Equal(FinishReason.Length, c.Finish);
        Assert.Equal(6, c.Usage.CompletionTokens);
        Assert.Equal(6, c.Usage.ReasoningTokens);
    }

    [Fact]
    public async Task EngineChunks_AddUpToTheCompletionTokens()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.ScriptTokens(Thinking);
        var handle = h.Engine.Submit(new GenerationRequest { PromptTokens = new[] { FakeBatchDecoder.Marker }, MaxTokens = 50, Sampling = SamplingOptions.Greedy }, TestContext.Current.CancellationToken);
        int counted = 0;
        GenerationUsage? usage = null;
        await foreach (var chunk in handle.ReadAllAsync(TestContext.Current.CancellationToken))
        {
            counted += chunk.TokenCount;
            usage ??= chunk.Usage;
        }

        Assert.Equal(Completion, usage!.Value.CompletionTokens);
        Assert.Equal(Completion, counted);
    }

    [Fact]
    public void Counter_WithoutEngineCounts_FallsBackToOneTokenPerTextChunk()
    {
        var counter = new ReasoningTokenCounter();
        counter.Add(new GenerationChunk("<think>"), inReasoning: true);
        counter.Add(new GenerationChunk("r"), inReasoning: true);
        counter.Add(new GenerationChunk(""), inReasoning: true);
        counter.Add(new GenerationChunk("a"), inReasoning: false);
        Assert.Equal(2, counter.Total(10));
        Assert.Equal(1, counter.Total(1));
    }

    [Fact]
    public async Task OpenAiChat_ReportsCompletionTokensDetails()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.ScriptTokens(Thinking);
        var (_, body) = await h.PostJson("/v1/chat/completions",
            """{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"high"}}""");
        var usage = body.GetProperty("usage");
        Assert.Equal(Completion, usage.GetProperty("completion_tokens").GetInt32());
        Assert.Equal(ReasoningCount, usage.GetProperty("completion_tokens_details").GetProperty("reasoning_tokens").GetInt32());
    }

    [Fact]
    public async Task OpenAiChatStream_ReportsCompletionTokensDetails()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.ScriptTokens(Thinking);
        var events = await h.PostSse("/v1/chat/completions",
            """{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"high"},"stream":true,"stream_options":{"include_usage":true}}""");
        var usage = events.Where(e => e.Data != "[DONE]").Select(e => System.Text.Json.JsonDocument.Parse(e.Data).RootElement)
            .Single(e => e.TryGetProperty("usage", out var u) && u.ValueKind == System.Text.Json.JsonValueKind.Object).GetProperty("usage");
        Assert.Equal(ReasoningCount, usage.GetProperty("completion_tokens_details").GetProperty("reasoning_tokens").GetInt32());
    }

    [Fact]
    public async Task Responses_ReportOutputTokensDetails()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.ScriptTokens(Thinking);
        var (_, body) = await h.PostJson("/v1/responses", """{"model":"fake-model","input":"hi","reasoning":{"effort":"high"}}""");
        var usage = body.GetProperty("usage");
        Assert.Equal(Completion, usage.GetProperty("output_tokens").GetInt32());
        Assert.Equal(ReasoningCount, usage.GetProperty("output_tokens_details").GetProperty("reasoning_tokens").GetInt32());
    }

    [Fact]
    public async Task ServingChatClient_ReportsReasoningTokenCount()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.ScriptTokens(Thinking);
        using var client = new ServingChatClient(h.Model);
        var response = await client.GetResponseAsync([new(ChatRole.User, "hi")], new ChatOptions { Reasoning = new ReasoningOptions { Effort = ReasoningEffort.High } },
            TestContext.Current.CancellationToken);
        Assert.Equal(ReasoningCount, response.Usage!.ReasoningTokenCount);
        Assert.Equal(Completion, response.Usage.OutputTokenCount);
    }
}
