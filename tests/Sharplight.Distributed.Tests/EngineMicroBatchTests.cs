using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// Decode micro-batches in one serving engine (#56): a hosted chat model with <see cref="ChatModelOptions.MicroBatches"/> = 2 over a local
/// stage and a segment worker runs two scheduler lanes whose steps overlap on the stages, and greedy chats give what one process gives.
/// </summary>
public class EngineMicroBatchTests
{
    private static readonly string[] Prompts =
    [
        "The capital of France is", "Once upon a time, in a small village,", "The three primary colors are", "Water boils at",
    ];

    private static async Task<string[]> Generate(InferenceEngine engine, LlmModel model)
    {
        var handles = Prompts.Select(p => engine.Submit(new GenerationRequest
        {
            PromptTokens = model.Tokenizer.Encode(p, addSpecial: true, parseSpecial: false),
            MaxTokens = 12,
            Sampling = SamplingParams.GreedyDefault,
        })).ToArray();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync()));
        return [.. results.Select(r => r.Text)];
    }

    [Fact]
    public async Task TwoLanesOverAWorkerMatchOneProcess()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        string[] expected;
        using (var cpu = TestModels.Cpu())
        using (var single = TestModels.Load(path, [cpu]))
        {
            // One lane per prompt in one process: each sequence decodes alone, as on the lanes below (batched rows may round differently).
            using var reference = new InferenceEngine([.. Prompts.Select(_ => single.CreateBatchDecoder(1, 256))], single.Tokenizer);
            expected = await Generate(reference, single);
        }

        using var worker = TestModels.StartWorker(path);
        using var provider = new RemoteProvider(TestModels.Options(worker));
        var remote = provider.OpenAll();
        using var local = TestModels.Cpu();
        try
        {
            var load = new LlmLoadOptions
            {
                Devices = [.. new[] { local }.Concat(remote).Select(d => new DeviceSlot { Device = d, Weight = 1, MemoryLimit = TestModels.MemoryLimit })],
                ReservePerDevice = 0,
                ContextLength = 256,
                MaxBatchTokens = 32,
            };
            var chat = new ChatModelOptions { Slots = Prompts.Length, MicroBatches = Prompts.Length, KvCacheTokens = 0 };
            using var prepared = new LlmChatModelLoader(TestModels.Loader, "smol", path, load, chat).Prepare();
            using var instance = (ChatModelInstance)prepared.Load(null);
            Assert.Equal(Prompts.Length, instance.Engine.LaneCount);
            Assert.Equal(Prompts.Length, instance.Engine.SlotCount);
            Assert.Equal(expected, await Generate(instance.Engine, instance.Model!));
            Assert.Equal(1, worker.Connections);
        }
        finally
        {
            foreach (var device in remote)
            {
                device.Dispose();
            }
        }
    }
}
