using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// #2725, found by the bindings' suites with their default chat model (SmolLM2-135M Q8_0, the base model) on the CPU; skipped without it.
/// </summary>
[Collection("RealModel")]
public class SmolLm2CpuChatTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf");

    /// <summary>
    /// The same greedy chat asked twice answers bit for bit the same (the Python binding's <c>test_chat</c>). The second request finds the
    /// prompt in the session up to its last token and computes that row alone; before #2725 the first request computed it inside the prompt's
    /// integer GEMM chunk, the second on the int-dot rows, and the logits differed by up to 0.45 (on the Apple M6 enough to answer "It is the
    /// capital of France." instead of "The capital of France is Paris."). Bitwise equal log-probabilities show the same arithmetic on every
    /// machine, also where the greedy tokens happen to agree.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public async Task SameGreedyChatTwice_OnTheCpu_AnswersBitForBitTheSame(int sessions)
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        var ct = TestContext.Current.CancellationToken;
        using var device = OpenCpu();
        using var model = Load(device, ct);
        using var engine = Engine(model, sessions, ct);
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "smol" });
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("system", "You are terse."), new ChatTurn("user", "What is the capital of France?")],
            Sampling = SamplingOptions.Greedy, MaxTokens = 16, Logprobs = true,
        };

        var first = (await service.Submit(request, ct).CompleteAsync(ct)).Choices[0];
        var again = (await service.Submit(request, ct).CompleteAsync(ct)).Choices[0];
        Assert.Equal(first.Text, again.Text);
        Assert.Equal(first.Finish, again.Finish);
        Assert.Equal(first.Logprobs.Select(l => (l.Id, BitConverter.SingleToInt32Bits(l.Logprob))), again.Logprobs.Select(l => (l.Id, BitConverter.SingleToInt32Bits(l.Logprob))));
        // The sequential engine hands the next request to the session that held the prompt: only the last prompt row is computed again.
        Assert.Equal(again.Usage.PromptTokens - 1, again.Usage.CachedTokens);
    }

    /// <summary>
    /// The C smoke's forced tool call (<c>tools/c-api-check/smoke.c</c>, 64 tokens): a named tool choice makes one call and ends. While the
    /// grammar allowed more calls, this model wrote its complete call and then began the same call again until the limit (finish "length").
    /// </summary>
    [Fact]
    public async Task ForcedNamedToolCall_EndsAfterTheCall()
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        var ct = TestContext.Current.CancellationToken;
        using var device = OpenCpu();
        using var model = Load(device, ct);
        using var engine = Engine(model, 1, ct);
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "smol" });
        var choice = (await service.Submit(new ChatRequest
        {
            Messages = [new ChatTurn("user", "What is the weather in Vienna right now?")], Sampling = SamplingOptions.Greedy, MaxTokens = 64,
            Tools = [new ToolSpec("get_weather", "The current weather of a city.", """{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}""", Strict: true)],
            ToolChoice = ToolChoice.Function("get_weather"),
        }, ct).CompleteAsync(ct)).Choices[0];
        Assert.Equal(FinishReason.ToolCalls, choice.Finish);
        var call = Assert.Single(choice.ToolCalls);
        Assert.Equal("get_weather", call.Name);
        Assert.Contains("\"city\"", call.ArgumentsJson);
    }

    private static IComputeDevice OpenCpu()
    {
        var provider = TestHost.Providers.Discover().First(x => x.Provider.Name == "cpu").Provider;
        return provider.OpenDevice(TestHost.DefaultDevice(provider)!, new DeviceOptions());
    }

    private static LlmModel Load(IComputeDevice device, CancellationToken cancellationToken)
        => new(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = ModelPath, Devices = [new DeviceSlot { Device = device }], ContextLength = 512 },
            cancellationToken: cancellationToken));

    private static IGenerationEngine Engine(LlmModel model, int sessions, CancellationToken cancellationToken)
        => SequentialEngineFactory.Default.Create(new GenerationEngineContext
        {
            Model = model, Options = new ChatModelOptions { MaxConcurrentRequests = sessions }, ContextLength = 512,
        }, cancellationToken);
}
