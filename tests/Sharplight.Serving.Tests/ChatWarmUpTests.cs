using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Structured;
using Sharplight.Runtime;

namespace Sharplight.Serving.Tests;

/// <summary><see cref="ModelService.WarmUpAsync"/>: prefills the shared prompt prefix into the prefix cache without an answer (#664).</summary>
public sealed class ChatWarmUpTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private const string System = "You are a terse assistant of a hardware store. Answer in one short sentence.";
    private const string Schema = """{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}""";

    private static (FakeBatchDecoder Decoder, SequentialEngine Engine, ModelService Service) Create()
    {
        var decoder = new FakeBatchDecoder(1);
        decoder.Script("hello");
        var engine = T.Sequential(decoder);
        return (decoder, engine, new ModelService(engine, ApiHost.Template, new ModelServiceOptions { ModelName = "fake", DefaultMaxTokens = 16 }));
    }

    private static ChatRequest Prefix(OutputFormat? format = null, bool? hint = null) => new()
    {
        Messages = [new ChatTurn("system", System)],
        ResponseFormat = format?.WithPromptHint(hint),
        Reasoning = ChatReasoning.Off,
    };

    private static ChatRequest Question(OutputFormat? format = null, bool? hint = null) => new()
    {
        Messages = [new ChatTurn("system", System), new ChatTurn("user", "When do you open?")],
        ResponseFormat = format?.WithPromptHint(hint),
        Reasoning = ChatReasoning.Off,
        Sampling = SamplingOptions.Greedy,
    };

    [Fact]
    public async Task WarmUp_PrefillsThePrefixOfLaterRequests()
    {
        var (_, engine, service) = Create();
        using var _e = engine;
        var warm = await service.WarmUpAsync(Prefix(), Ct);
        var prompt = service.BuildPrompt(Question());
        // The prefix ends where the user's text starts (its turn header included), one byte per token here.
        int userText = prompt.Text.IndexOf("When do you open?", StringComparison.Ordinal);
        Assert.Equal(userText, warm.PromptTokens);
        Assert.EndsWith("<|im_end|>\n<|im_start|>user\n", prompt.Text[..userText], StringComparison.Ordinal);
        Assert.Equal(0, warm.CachedTokens);
        Assert.True(warm.Timings.Total > TimeSpan.Zero);

        var again = await service.WarmUpAsync(Prefix(), Ct);
        Assert.Equal(warm.PromptTokens, again.PromptTokens);
        Assert.True(again.CachedTokens >= warm.PromptTokens - 4, $"cached {again.CachedTokens} of {again.PromptTokens}");

        var result = await service.Submit(Question(), Ct).CompleteAsync(Ct);
        var choice = Assert.Single(result.Choices);
        Assert.Equal(FinishReason.Stop, choice.Finish);
        Assert.True(choice.Usage.CachedTokens >= warm.PromptTokens - 4, $"cached {choice.Usage.CachedTokens}, prefix {warm.PromptTokens}");
        Assert.NotNull(choice.Timings);
        Assert.True(choice.Timings.Value.Total >= choice.Timings.Value.Prefill);
    }

    /// <summary>
    /// The open engine as the C API loads it (#2320): two sessions whose decoders only append (<c>SessionBatchDecoder</c>). A repeated warm-up
    /// finds its whole prefix on the session that holds it, and the requests that follow continue that session.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task WarmUp_Twice_FindsThePrefixCached_OnSessionsThatOnlyAppend(bool schema)
    {
        var decoders = new[] { new FakeBatchDecoder(1, batches: false, canTruncate: false), new FakeBatchDecoder(1, batches: false, canTruncate: false) };
        foreach (var d in decoders)
        {
            d.Script("""{"answer":"at 8"}""");
        }

        using var engine = new SequentialEngine(decoders, new FakeTokenizer(), new ChatModelOptions());
        var service = new ModelService(engine, ApiHost.Template, new ModelServiceOptions { ModelName = "fake", DefaultMaxTokens = 32 });
        var format = schema ? OutputFormat.JsonSchema(Schema) : null;
        for (int round = 0; round < 4; round++)
        {
            var warm = await service.WarmUpAsync(Prefix(format), Ct);
            Assert.True(warm.PromptTokens > 20);
            // Computed: no session holds the bare prefix (after the first round they hold a prompt with its answer, which it does not continue).
            Assert.Equal(0, warm.CachedTokens);
            var again = await service.WarmUpAsync(Prefix(format), Ct);
            Assert.Equal(warm.PromptTokens, again.PromptTokens);
            Assert.Equal(warm.PromptTokens, again.CachedTokens);

            var result = await service.Submit(Question(format), Ct).CompleteAsync(Ct);
            var choice = Assert.Single(result.Choices);
            Assert.Equal(FinishReason.Stop, choice.Finish);
            Assert.Equal(warm.PromptTokens, choice.Usage.CachedTokens);
            Assert.True(choice.Usage.CompletionTokens > 0);
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData(false)]
    public async Task WarmUp_WithASchema_SharesThePromptOfSchemaRequests(bool? hint)
    {
        var (_, engine, service) = Create();
        using var _e = engine;
        var format = OutputFormat.JsonSchema(Schema);
        var warm = await service.WarmUpAsync(Prefix(format, hint), Ct);
        var withFormat = service.BuildPrompt(Question(format, hint));
        Assert.Equal(withFormat.Text.IndexOf("When do you open?", StringComparison.Ordinal), warm.PromptTokens);
        // The hint is part of the system message, so the prefix holds it; without it the prompt equals the plain one.
        var plain = service.BuildPrompt(Question());
        Assert.Equal(hint == false, withFormat.Text == plain.Text);
        if (hint == false)
        {
            Assert.DoesNotContain(format.PromptHint!, withFormat.Text, StringComparison.Ordinal);
        }
        else
        {
            Assert.Contains(format.PromptHint!, withFormat.Text[..warm.PromptTokens], StringComparison.Ordinal);
        }

        var result = await service.Submit(Question(format, hint), Ct).CompleteAsync(Ct);
        Assert.True(result.Usage.CachedTokens >= warm.PromptTokens - 4, $"cached {result.Usage.CachedTokens}, prefix {warm.PromptTokens}");
    }

    [Fact]
    public async Task WarmUp_OfAFailingDevice_IsAnError()
    {
        var (decoder, engine, service) = Create();
        using var _e = engine;
        decoder.Fault = _ => throw new DeviceExecutionException("fake", "command buffer failed");
        var error = await Assert.ThrowsAsync<EngineException>(() => service.WarmUpAsync(Prefix(), Ct));
        Assert.Contains("command buffer failed", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task WarmUp_OfALostDevice_ThrowsDeviceLost()
    {
        var (decoder, engine, service) = Create();
        using var _e = engine;
        decoder.Fault = _ => throw new DeviceLostException("fake GPU", "The driver reported VK_ERROR_DEVICE_LOST.");
        // #691: kept as a device loss (the C API reports SHARPLIGHT_ERROR_DEVICE_LOST), not an engine_error.
        var lost = await Assert.ThrowsAsync<DeviceLostException>(() => service.WarmUpAsync(Prefix(), Ct));
        Assert.Contains("VK_ERROR_DEVICE_LOST", lost.Message, StringComparison.Ordinal);
        Assert.IsType<DeviceLostException>(lost.InnerException);

        // Later warm-ups are rejected by the engine with the same kind of exception.
        await Assert.ThrowsAsync<DeviceLostException>(() => service.WarmUpAsync(Prefix(), Ct));
    }

    [Fact]
    public async Task Chat_OfALostDevice_ReportsTheLossOnTheChoice()
    {
        var (decoder, engine, service) = Create();
        using var _e = engine;
        decoder.Fault = _ => throw new DeviceLostException("fake GPU", "The driver reported VK_ERROR_DEVICE_LOST.");
        var result = await service.Submit(Question(), Ct).CompleteAsync(Ct);
        var choice = Assert.Single(result.Choices);
        Assert.Equal(FinishReason.Error, choice.Finish);
        Assert.IsType<DeviceLostException>(choice.Failure);
        Assert.Contains("VK_ERROR_DEVICE_LOST", choice.Failure?.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task WarmUp_OfAFailingDevice_IsNotADeviceLoss()
    {
        var (decoder, engine, service) = Create();
        using var _e = engine;
        decoder.Fault = _ => throw new DeviceExecutionException("fake", "command buffer failed");
        var error = await Assert.ThrowsAsync<EngineException>(() => service.WarmUpAsync(Prefix(), Ct));
        Assert.Equal("engine_error", error.Code);
        Assert.Null(engine.DeviceLost);
    }

    [Fact]
    public async Task WarmUp_Cancelled_Throws()
    {
        var (_, engine, service) = Create();
        using var _e = engine;
        using var cancelled = new CancellationTokenSource();
        await cancelled.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => service.WarmUpAsync(Prefix(), cancelled.Token));
    }

    [Fact]
    public async Task WarmUp_TemplateWithoutTheUserText_IsRefused()
    {
        var decoder = new FakeBatchDecoder(1);
        using var engine = T.Sequential(decoder);
        var service = new ModelService(engine, "{% for m in messages %}{{ m.role }};{% endfor %}", null);
        var error = await Assert.ThrowsAsync<EngineException>(() => service.WarmUpAsync(Prefix(), Ct));
        Assert.Equal("invalid_request", error.Code);
    }

    [Fact]
    public async Task MalformedSchema_IsAnInvalidRequest()
    {
        var (_, engine, service) = Create();
        using var _e = engine;
        var error = Assert.Throws<EngineException>(() => service.Submit(Question(OutputFormat.JsonSchema("""{"type": 17}""")), Ct));
        Assert.Equal("invalid_request", error.Code);
        await Task.CompletedTask;
    }
}
