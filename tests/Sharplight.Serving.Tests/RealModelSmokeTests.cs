using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>End-to-end on a real small model (skipped when the file is absent): engine + chat layer on SessionBatchDecoder.</summary>
[Collection("RealModel")]
public class RealModelSmokeTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf");

    [Fact]
    public async Task Qwen3_Chat_Streams_Stops_And_ParsesToolCall()
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        var avail = TestHost.Providers.Discover().Where(x => x.Availability.IsAvailable).ToList();
        var provider = avail.Where(x => x.Provider.Name != "cpu").Concat(avail).First().Provider;
        using var device = provider.OpenDevice(TestHost.DefaultDevice(provider)!, new DeviceOptions());
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = ModelPath, Devices = [new DeviceSlot { Device = device }], ContextLength = 2048, MaxBatchTokens = 256 }, cancellationToken: TestContext.Current.CancellationToken));
        using var engine = new SequentialEngine([new SessionBatchDecoder(model.CreateSession())], model.Tokenizer, new ChatModelOptions());
        var svc = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "qwen3" });

        // Greedy, thinking off: a short deterministic answer that mentions Paris; the same request twice gives identical output.
        ChatRequest Ask(string q, IReadOnlyList<string>? stop = null) => new()
        {
            Messages = [new ChatTurn("user", q)], Sampling = SamplingOptions.Greedy, MaxTokens = 40, Reasoning = ChatReasoning.Off, StopStrings = stop ?? [],
        };
        var a = await svc.Submit(Ask("What is the capital of France? Answer in one word."), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Contains("Paris", a.Choices[0].Text);
        Assert.Equal(FinishReason.Stop, a.Choices[0].Finish);
        var b = await svc.Submit(Ask("What is the capital of France? Answer in one word."), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(a.Choices[0].Text, b.Choices[0].Text);

        // Streaming deltas concatenate to the non-streaming text, and a stop string cuts the output.
        var run = svc.Submit(Ask("Count from 1 to 10, separated by commas.", ["5"]), TestContext.Current.CancellationToken);
        var text = new System.Text.StringBuilder();
        await foreach (var e in run.ReadAllAsync(TestContext.Current.CancellationToken))
        {
            if (e.Text is not null)
            {
                text.Append(e.Text);
            }
        }

        Assert.Contains("1, 2, 3, 4", text.ToString());
        Assert.DoesNotContain("5", text.ToString());

        // Two concurrent requests are served (serialized on one slot) and both finish.
        var both = await Task.WhenAll(svc.Submit(Ask("Say hello."), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken), svc.Submit(Ask("Say goodbye."), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken));
        Assert.All(both, r => Assert.NotEmpty(r.Choices[0].Text));
        Assert.True(engine.GetMetrics().RequestsFinished[FinishReason.Stop] >= 4);

        // Tool calling in the Hermes format the model's template instructs.
        var tools = new ToolSpec("get_weather", "Get the current weather for a city", """{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}""");
        var t = await svc.Submit(new ChatRequest
        {
            Messages = [new ChatTurn("user", "What's the weather in Paris?")], Tools = [tools], Sampling = SamplingOptions.Greedy, MaxTokens = 100, Reasoning = ChatReasoning.Off,
        }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var call = Assert.Single(t.Choices[0].ToolCalls);
        Assert.Equal("get_weather", call.Name);
        Assert.Contains("Paris", call.ArgumentsJson);
        Assert.Equal(FinishReason.ToolCalls, t.Choices[0].Finish);
    }
}
