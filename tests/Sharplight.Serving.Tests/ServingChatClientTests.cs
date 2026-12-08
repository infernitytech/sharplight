using Microsoft.Extensions.AI;
using Sharplight.Extensions.AI;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary><see cref="ServingChatClient"/>: an IChatClient over the batched engine with tenant and cache partition.</summary>
public sealed class ServingChatClientTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static (SequentialEngine Engine, ModelService Service, List<string?> Tenants) Create()
    {
        var tenants = new List<string?>();
        var decoder = new FakeBatchDecoder(2);
        decoder.Script("hello");
        var engine = T.Sequential(decoder, new ChatModelOptions
        {
            RequestFinished = finished =>
            {
                lock (tenants)
                {
                    tenants.Add(finished.Tenant);
                }
            },
        });
        return (engine, new ModelService(engine, ApiHost.Template, new ModelServiceOptions { ModelName = "fake", DefaultMaxTokens = 64 }), tenants);
    }

    [Fact]
    public void ResponseFormatHint_FromOptionsAndPerCall()
    {
        var (engine, service, _) = Create();
        using var _e = engine;
        var json = new ChatOptions { ResponseFormat = ChatResponseFormat.Json };
        using (var client = new ServingChatClient(service))
        {
            Assert.Null(client.CreateRequest([new(ChatRole.User, "hi")], json).ResponseFormat!.AddsPromptHint);
        }

        using var off = new ServingChatClient(service, new ServingChatClientOptions { ResponseFormatHint = false });
        var request = off.CreateRequest([new(ChatRole.User, "hi")], json);
        Assert.False(request.ResponseFormat!.AddsPromptHint);
        Assert.Equal(service.BuildPrompt(new ChatRequest { Messages = request.Messages }).Text, service.BuildPrompt(request).Text);
        Assert.True(off.CreateRequest([new(ChatRole.User, "hi")], new ChatOptions
        {
            ResponseFormat = ChatResponseFormat.Json,
            AdditionalProperties = new() { [ServingChatClient.ResponseFormatHintProperty] = true },
        }).ResponseFormat!.AddsPromptHint);
    }

    [Fact]
    public void ContinueFinalMessage_ContinuesTheAssistantPrefix()
    {
        // #2281: the continue_final_message property reaches ChatRequest.ContinueFinalMessage, and the prompt ends with the unfinished answer.
        var (engine, service, _) = Create();
        using var _e = engine;
        using var client = new ServingChatClient(service);
        List<ChatMessage> messages = [new(ChatRole.User, "hi"), new(ChatRole.Assistant, "The capital is")];
        Assert.False(client.CreateRequest(messages, null).ContinueFinalMessage);
        var request = client.CreateRequest(messages, new ChatOptions { AdditionalProperties = new() { [ServingChatClient.ContinueFinalMessageProperty] = true } });
        Assert.True(request.ContinueFinalMessage);
        Assert.EndsWith("<|im_start|>assistant\nThe capital is", service.BuildPrompt(request).Text);
        Assert.EndsWith("<|im_start|>assistant\nThe capital is<|im_end|>\n<|im_start|>assistant\n\u0001", service.BuildPrompt(request with { ContinueFinalMessage = false }).Text);
    }

    [Fact]
    public async Task AnswersThroughTheEngineWithUsage()
    {
        var (engine, service, tenants) = Create();
        using var _ = engine;
        using var client = new ServingChatClient(service, new ServingChatClientOptions { Tenant = "space-1" });
        var response = await client.GetResponseAsync("hi", new ChatOptions { Temperature = 0 }, Ct);
        Assert.Equal("hello", response.Text);
        Assert.Equal(Microsoft.Extensions.AI.ChatFinishReason.Stop, response.FinishReason);
        Assert.Equal("fake", response.ModelId);
        Assert.Equal(5, response.Usage!.OutputTokenCount);
        Assert.True(await T.WaitUntil(() => tenants.Count == 1));
        Assert.Equal("space-1", tenants[0]);

        var text = "";
        await foreach (var update in client.GetStreamingResponseAsync("hi", new ChatOptions { AdditionalProperties = new() { [ServingChatClient.TenantProperty] = "other" } }, Ct))
        {
            text += update.Text;
        }

        Assert.Equal("hello", text);
        Assert.True(await T.WaitUntil(() => tenants.Count == 2));
        Assert.Equal("other", tenants[1]);
    }

    [Fact]
    public async Task ThePrefixCacheIsPartitioned()
    {
        var (engine, service, _) = Create();
        using var _ = engine;
        using var a = new ServingChatClient(service, new ServingChatClientOptions { CachePartition = "a" });
        using var b = new ServingChatClient(service, new ServingChatClientOptions { CachePartition = "b" });
        const string Prompt = "a fairly long question that repeats";
        await a.GetResponseAsync(Prompt, cancellationToken: Ct);
        var same = await a.GetResponseAsync(Prompt, cancellationToken: Ct);
        var other = await b.GetResponseAsync(Prompt, cancellationToken: Ct);
        Assert.Equal(0, other.Usage!.CachedInputTokenCount);
        Assert.True(same.Usage!.CachedInputTokenCount > 0);
    }

    [Fact]
    public async Task TheCacheSaltNarrowsSharingWithinAPartition()
    {
        var (engine, service, _) = Create();
        using var _ = engine;
        using var a = new ServingChatClient(service, new ServingChatClientOptions { CachePartition = "p", CacheSalt = "user-1" });
        using var b = new ServingChatClient(service, new ServingChatClientOptions { CachePartition = "p", CacheSalt = "user-2" });
        const string Prompt = "a fairly long question that repeats";
        await a.GetResponseAsync(Prompt, cancellationToken: Ct);
        var perCall = await b.GetResponseAsync(Prompt, new ChatOptions { AdditionalProperties = new() { [ServingChatClient.CacheSaltProperty] = "user-1" } }, Ct);
        var other = await b.GetResponseAsync(Prompt, cancellationToken: Ct);
        Assert.Equal(0, other.Usage!.CachedInputTokenCount);
        Assert.True(perCall.Usage!.CachedInputTokenCount > 0);
    }

    [Fact]
    public void MapsMessagesToolsAndOptions()
    {
        var (engine, service, _) = Create();
        using var _ = engine;
        using var client = new ServingChatClient(service, new ServingChatClientOptions { DefaultSystemPrompt = "Be brief.", CachePartition = "p", DefaultMaxOutputTokens = 9 });
        var tool = AIFunctionFactory.Create((string city) => "sunny", "weather", "Weather of a city");
        var request = client.CreateRequest(
        [
            new ChatMessage(ChatRole.User, "Weather in Paris?"),
            new ChatMessage(ChatRole.Assistant, [new FunctionCallContent("call_1", "weather", new Dictionary<string, object?> { ["city"] = "Paris" })]),
            new ChatMessage(ChatRole.Tool, [new FunctionResultContent("call_1", "sunny")]),
        ], new ChatOptions { Tools = [tool], ToolMode = ChatToolMode.RequireSpecific("weather"), TopP = 0.5f, StopSequences = ["END"] });

        Assert.Equal(["system", "user", "assistant", "tool"], request.Messages.Select(message => message.Role));
        Assert.Equal("Be brief.", request.Messages[0].Content);
        var call = Assert.Single(request.Messages[2].ToolCalls!);
        Assert.Equal(("call_1", "weather"), (call.Id, call.Name));
        Assert.Contains("Paris", call.ArgumentsJson, StringComparison.Ordinal);
        Assert.Equal(("call_1", "sunny"), (request.Messages[3].ToolCallId, request.Messages[3].Content));
        Assert.Equal("weather", Assert.Single(request.Tools).Name);
        Assert.Equal(ToolChoice.Function("weather"), request.ToolChoice);
        Assert.Equal(0.5f, request.Sampling.TopP);
        Assert.Equal(["END"], request.StopStrings);
        Assert.Equal(9, request.MaxTokens);
        Assert.Equal("p", request.CachePartition);
    }

    [Fact]
    public void AudioDataContentBecomesAnAudioPartInMessageOrder()
    {
        var (engine, service, _) = Create();
        using var _ = engine;
        using var client = new ServingChatClient(service);
        byte[] wav = [1, 2, 3];
        var request = client.CreateRequest(
        [
            new ChatMessage(ChatRole.User, [new TextContent("What is said?"), new DataContent(wav, "audio/wav")]),
        ], null);

        var parts = Assert.Single(request.Messages).Parts!;
        Assert.Equal(["text", "audio"], parts.Select(part => part.Type));
        Assert.Equal(wav, parts[1].Audio!.Bytes.ToArray());
        Assert.Equal("audio/wav", parts[1].Audio!.Format);
    }

    [Fact]
    public void EachResultOfAToolMessageIsItsOwnTurn()
    {
        var (engine, service, _) = Create();
        using var _ = engine;
        using var client = new ServingChatClient(service);
        var request = client.CreateRequest(
        [
            new ChatMessage(ChatRole.User, "Weather in Paris and Rome?"),
            new ChatMessage(ChatRole.Assistant,
            [
                new FunctionCallContent("call_1", "weather", new Dictionary<string, object?> { ["city"] = "Paris" }),
                new FunctionCallContent("call_2", "weather", new Dictionary<string, object?> { ["city"] = "Rome" }),
            ]),
            new ChatMessage(ChatRole.Tool,
            [
                new FunctionResultContent("call_1", "sunny"),
                new FunctionResultContent("call_2", System.Text.Json.JsonSerializer.SerializeToElement(new Dictionary<string, int> { ["celsius"] = 21 })),
                new FunctionResultContent("call_3", new Dictionary<string, object?> { ["ok"] = true }),
            ]),
        ], null);

        Assert.Equal(["user", "assistant", "tool", "tool", "tool"], request.Messages.Select(message => message.Role));
        Assert.Equal(2, request.Messages[1].ToolCalls!.Count);
        Assert.Equal(("call_1", "sunny"), (request.Messages[2].ToolCallId, request.Messages[2].Content));
        Assert.Equal(("call_2", "{\"celsius\":21}"), (request.Messages[3].ToolCallId, request.Messages[3].Content));
        Assert.Equal(("call_3", "{\"ok\":true}"), (request.Messages[4].ToolCallId, request.Messages[4].Content));
    }

    [Fact]
    public void ReasoningAtTheModelsDefaultEffort()
    {
        var defaulted = new ChatOptions
        {
            Reasoning = new ReasoningOptions { Effort = ReasoningEffort.Medium },
            AdditionalProperties = new() { [ServingChatClient.ReasoningModelDefaultProperty] = true },
        };
        Assert.Equal(ChatReasoning.On, ServingChatClient.Reasoning(defaulted));
        Assert.Equal(ChatReasoning.On, ServingChatClient.Reasoning(defaulted.Clone()));
        Assert.Equal(ChatReasoning.On, ServingChatClient.Reasoning(new ChatOptions { AdditionalProperties = new() { [ServingChatClient.ReasoningModelDefaultProperty] = true } }));

        // Another effort wins over the flag; without the flag medium is an explicit medium.
        defaulted.Reasoning = new ReasoningOptions { Effort = ReasoningEffort.High };
        Assert.Equal(ChatReasoning.WithEffort("high"), ServingChatClient.Reasoning(defaulted));
        defaulted.Reasoning = new ReasoningOptions { Effort = ReasoningEffort.None };
        Assert.Equal(ChatReasoning.Off, ServingChatClient.Reasoning(defaulted));
        Assert.Equal(ChatReasoning.WithEffort("medium"), ServingChatClient.Reasoning(new ChatOptions { Reasoning = new ReasoningOptions { Effort = ReasoningEffort.Medium } }));
        Assert.Null(ServingChatClient.Reasoning(null));
    }

    [Fact]
    public void AnEventWithSeveralPartsKeepsThemAll()
    {
        static ChatResponseUpdate Create(IList<AIContent> contents) => new(ChatRole.Assistant, contents);
        var update = ServingChatClient.ToUpdate(new ChatEvent(0, Text: "hi", Reasoning: "think", ToolCall: new ToolCall("c", "f", "{}"),
            Finish: Sharplight.Llm.Serving.FinishReason.ToolCalls, Usage: new GenerationUsage(3, 2, 1)), Create)!;

        Assert.IsType<TextReasoningContent>(update.Contents[0]);
        Assert.Equal("hi", Assert.IsType<TextContent>(update.Contents[1]).Text);
        Assert.Equal("f", Assert.IsType<FunctionCallContent>(update.Contents[2]).Name);
        var usage = Assert.IsType<UsageContent>(update.Contents[3]).Details;
        Assert.Equal((3L, 2L, 1L), (usage.InputTokenCount!.Value, usage.OutputTokenCount!.Value, usage.CachedInputTokenCount!.Value));
        Assert.Equal(Microsoft.Extensions.AI.ChatFinishReason.ToolCalls, update.FinishReason);

        Assert.Null(ServingChatClient.ToUpdate(new ChatEvent(0, Logprobs: []), Create));
        Assert.Throws<InvalidOperationException>(() => ServingChatClient.ToUpdate(new ChatEvent(0, Finish: Sharplight.Llm.Serving.FinishReason.Error, Failure: new InvalidOperationException("boom")), Create));
        Assert.Throws<InvalidOperationException>(() => ServingChatClient.ToUpdate(new ChatEvent(0, Finish: Sharplight.Llm.Serving.FinishReason.Timeout), Create));
        Assert.Throws<InvalidOperationException>(() => ServingChatClient.ToUpdate(new ChatEvent(0, Finish: Sharplight.Llm.Serving.FinishReason.Cancelled), Create));
    }
}
