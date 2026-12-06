using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// Decode micro-batches in one serving engine (#56): a hosted chat model with <see cref="BatchingEngineOptions.MicroBatches"/> = 2 over a local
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
            Sampling = SamplingOptions.Greedy,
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
            // One lane per prompt in one process: each sequence decodes alone, as on the lanes below (batched rows may round differently),
            // on the decoder the hosted lanes compile: a one-slot multi-sequence decoder (prefix cache on), not the single-sequence session
            // the public overload gives one slot. The two graphs round differently (step-0 log-probabilities ~0.07 apart on SmolLM2), enough
            // to flip "Water boils at"'s 0.027 margin at step 1 once #1019 changed the CPU's scalar exp (#1077).
            using var reference = new InferenceEngine(
                [.. Prompts.Select(_ => single.CreateBatchDecoder(1, 256, null, null, null, 0, null, false, singleSlotSession: false))], single.Tokenizer);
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
                DeviceReserveBytes = 0,
                ContextLength = 256,
                MaxBatchTokens = 32,
            };
            var chat = new ChatModelOptions { Engine = new BatchingEngineFactory(new BatchingEngineOptions { Slots = Prompts.Length, MicroBatches = Prompts.Length }), KvCacheTokens = 0 };
            using var prepared = new LlmChatModelLoader(TestModels.Loader, "smol", path, load, chat).Prepare(TestContext.Current.CancellationToken);
            using var instance = (ChatModelInstance)prepared.Load(null, TestContext.Current.CancellationToken);
            Assert.Equal(Prompts.Length, ((InferenceEngine)instance.Engine).LaneCount);
            Assert.Equal(Prompts.Length, ((InferenceEngine)instance.Engine).SlotCount);
            Assert.Equal(expected, await Generate((InferenceEngine)instance.Engine, instance.Model!));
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

    [Theory]
    [InlineData(16, 2, 1)]
    [InlineData(31, 2, 1)]
    [InlineData(32, 2, 2)]
    [InlineData(64, 2, 2)]
    [InlineData(48, 4, 3)]
    [InlineData(64, 1, 1)]
    [InlineData(1, 3, 1)]
    public void AutomaticMicroBatchesKeepSixteenSlotsPerLane(int slots, int stages, int lanes)
    {
        Assert.Equal(lanes, BatchingEngineOptions.AutomaticMicroBatches(slots, stages));
    }

    /// <summary>
    /// Stages of the automatic rule (#618): every device over a worker, distinct local GPUs in one process (benchmarks §286), never the CPU
    /// provider or the same GPU twice.
    /// </summary>
    [Theory]
    [InlineData("cuda:0", 1)]
    [InlineData("cuda:0,cuda:1", 2)]
    [InlineData("cuda:0,cuda:0", 1)]
    [InlineData("cuda:0,cpu:0", 1)]
    [InlineData("cpu:0,cpu:0", 1)]
    [InlineData("cuda:0,cuda:1,vulkan:0=cuda:0", 2)]
    [InlineData("cpu:0,remote:0", 2)]
    [InlineData("cuda:0,cuda:1,remote:0", 3)]
    public void ConcurrentStagesCountGpusAndWorkers(string devices, int stages)
    {
        // provider:index, optionally "=provider:index" naming the GPU (Uuid) another entry stands for.
        var infos = devices.Split(',').Select(entry =>
        {
            string[] parts = entry.Split('=');
            string[] id = parts[0].Split(':');
            return new DeviceInfo
            {
                Provider = id[0], Index = int.Parse(id[1]), Name = entry, Kind = id[0] == "cpu" ? DeviceKind.Cpu : DeviceKind.DiscreteGpu,
                Uuid = id[0] is "cpu" or "remote" ? null : parts.Length > 1 ? parts[1] : parts[0],
            };
        }).ToList();
        Assert.Equal(stages, BatchingEngineOptions.ConcurrentStages(infos));
    }

    /// <summary>The default (<see cref="BatchingEngineOptions.MicroBatches"/> = 0) gives a lane per stage over a worker from 32 slots, one below and in one process.</summary>
    [Theory]
    [InlineData(32, true, 2)]
    [InlineData(16, true, 1)]
    [InlineData(32, false, 1)]
    public void AutomaticLanesFollowTheStages(int slots, bool overWorker, int lanes)
    {
        string path = TestModels.Require(TestModels.SmolLm);
        using var worker = overWorker ? TestModels.StartWorker(path) : null;
        using var provider = worker is null ? null : new RemoteProvider(TestModels.Options(worker));
        var remote = provider?.OpenAll() ?? [];
        using var local = TestModels.Cpu();
        try
        {
            var load = new LlmLoadOptions
            {
                Devices = [.. new[] { local }.Concat(remote).Select(d => new DeviceSlot { Device = d, Weight = 1, MemoryLimit = TestModels.MemoryLimit })],
                DeviceReserveBytes = 0,
                ContextLength = 256,
                MaxBatchTokens = 32,
            };
            var chat = new ChatModelOptions { Engine = new BatchingEngineFactory(new BatchingEngineOptions { Slots = slots }), KvCacheTokens = 0 };
            using var prepared = new LlmChatModelLoader(TestModels.Loader, "smol", path, load, chat).Prepare(TestContext.Current.CancellationToken);
            using var instance = (ChatModelInstance)prepared.Load(null, TestContext.Current.CancellationToken);
            Assert.Equal(lanes, ((InferenceEngine)instance.Engine).LaneCount);
            Assert.Equal(slots, ((InferenceEngine)instance.Engine).SlotCount);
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
