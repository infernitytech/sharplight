using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <see cref="LlmModel.CreateEngine"/> (#1093): the public way to build an engine. It carries the model's chat template to a
/// <see cref="ModelService"/>, and its n-gram speculation (<see cref="ChatModelOptions.NgramDraftTokens"/>) keeps greedy output token-identical.
/// Real small model on the CPU; skipped when the file is absent.
/// </summary>
[Collection("RealModel")]
public class CreateEngineTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf");

    [Fact]
    public async Task CreateEngine_CarriesTheChatTemplate_AndNgramDraftsKeepGreedyOutput()
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        var cpu = TestHost.Providers.Discover().First(x => x.Provider.Name == "cpu").Provider;
        using var device = cpu.OpenDevice(TestHost.DefaultDevice(cpu)!, new DeviceOptions());
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = ModelPath, Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 128 }, cancellationToken: TestContext.Current.CancellationToken));
        var prompt = model.Tokenizer.Encode("Repeat after me: one two three, one two three, one two three,", addSpecial: true, parseSpecial: false);
        var request = new GenerationRequest { PromptTokens = prompt, MaxTokens = 24, Sampling = SamplingOptions.Greedy, StopAtEog = false };

        string plain;
        using (var engine = model.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 2 }))
        {
            Assert.Equal(2, engine.MaxConcurrentRequests);
            var service = new ModelService(engine, new ModelServiceOptions { ModelName = "qwen3" });
            Assert.True(service.HasChatTemplate);
            Assert.False(service.SupportsImages);
            var answer = await service.Submit(new ChatRequest
            {
                Messages = [new ChatTurn("user", "What is the capital of France? Answer in one word.")],
                Sampling = SamplingOptions.Greedy,
                MaxTokens = 16,
                Reasoning = ChatReasoning.Off,
            }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            Assert.Contains("Paris", answer.Choices[0].Text);
            plain = (await engine.Submit(request, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Text;
        }

        using (var engine = model.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 2, NgramDraftTokens = 3 }))
        {
            var drafted = (await engine.Submit(request, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Text;
            Assert.Equal(plain, drafted);
        }
    }
}
