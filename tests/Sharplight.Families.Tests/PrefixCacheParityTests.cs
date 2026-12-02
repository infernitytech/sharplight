using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Prefix caching on real model graphs (paged decoders, the default for several slots): prompts sharing a 40-token prefix decode
/// token-identically with the cache on and off, and later prompts reuse cached blocks: attention-only models attach them directly,
/// models with recurrent state (gated delta nets, Mamba, Mamba-2, short convolutions, RWKV-7) together with a snapshot of the
/// recurrent state taken at a block boundary. Several samples of one prompt submitted together fork the first one's context
/// (copy-on-write) and decode identically as well. The engine prices waits and snapshots with a fixed cost model in which rows are
/// expensive, so every cache path is taken whatever the device's timing. The GPU cases run on Vulkan, or on CUDA with
/// <c>SHARPLIGHT_TEST_PROVIDER=cuda</c>. The real checkpoints may part from the reference only at a greedy near-tie (see
/// <see cref="NearTie"/>), since a cached prefix changes the row count of a step and quantized GEMM / matvec paths are not row-invariant.
/// </summary>
public class PrefixCacheParityTests
{
    /// <summary>One greedy generation: its tokens, the reference's best two alternatives per token and the cached prompt tokens.</summary>
    private sealed record Generated(int[] Tokens, IReadOnlyList<TokenAlternative>[] Alternatives, int Cached);

    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    /// <summary>Model paths under ~/models and whether they have recurrent state, each on the CPU and on the GPU.</summary>
    public static TheoryData<string, bool, bool> Cases()
    {
        var data = new TheoryData<string, bool, bool>();
        (string Path, bool Recurrent)[] models =
        [
            ("gguf/tiny-random-qwen1-f32.gguf", false),
            ("hf/tiny-random-granite", false),
            ("gguf/tiny-random-qwen3.8-flash-next-nomtp-f32.gguf", true),   // gated delta net + gated attention
            ("hf/tiny-random-MambaForCausalLM", true),
            ("hf/tiny-random-falcon-h1", true),                              // Mamba-2 + attention
            ("gguf/tiny-random-lfm3-f32.gguf", true),                        // short convolutions + attention
            ("gguf/tiny-random-arwkv7-f32.gguf", true),
        ];
        foreach (var (path, recurrent) in models)
        {
            data.Add(path, recurrent, false);
            data.Add(path, recurrent, true);
        }

        return data;
    }

    /// <summary>Real checkpoints (GPU only): Qwen3.5-0.8B (gated delta net hybrid) and Qwen3-0.6B.</summary>
    public static TheoryData<string, bool> RealCases() => new()
    {
        { "hf/Qwen3.5-0.8B", true },
        { "gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf", false },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public Task SharedPrefixes_DecodeIdentically_WithAndWithoutTheCache(string name, bool recurrent, bool gpu) => Run(name, recurrent, gpu, 16, 0);

    [Theory]
    [MemberData(nameof(RealCases))]
    public Task RealModels_DecodeIdentically_WithAndWithoutTheCache(string name, bool recurrent) => Run(name, recurrent, true, 512, NearTie);

    /// <summary>
    /// Greedy margin (nats between the reference's best and second-best token) below which a real checkpoint may pick the
    /// runner-up with the cache. A cached prefix changes how many rows a step computes (a fully cached prompt recomputes one
    /// row, a decode-shaped matvec step, where the reference ran a many-row prefill GEMM), and the quantized GEMM and matvec
    /// paths round differently: Qwen3-0.6B Q8_0 moves a first-token logprob by ~0.02 that way, which flips a reference margin of
    /// 0.015 on an RTX 4090 (Vulkan and CUDA, #163). The tiny f32 models keep exact parity.
    /// </summary>
    private const double NearTie = 0.05;

    private static async Task Run(string name, bool recurrent, bool gpu, int maxBatch, double nearTie)
    {
        string path = Path.Combine(Models, name);
        Assert.SkipUnless(Directory.Exists(path) || File.Exists(path), $"{path} not present");
        using var device = OpenDevice(gpu);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 256, MaxBatchTokens = maxBatch }));
        var rng = new Random(5);
        int vocab = Math.Min(1000, model.Tokenizer.VocabSize);
        int[] prefix = [.. Enumerable.Range(0, 40).Select(_ => rng.Next(10, vocab))];
        int[][] prompts = [.. new[] { 5, 9, 12, 7, 11, 6 }.Select(n => prefix.Concat(Enumerable.Range(0, n).Select(_ => rng.Next(10, vocab))).ToArray())];
        var ct = TestContext.Current.CancellationToken;

        Generated[] expected;
        using (var engine = new InferenceEngine(model.CreateBatchDecoder(slots: 2), model.Tokenizer, new EngineOptions { PrefixCache = false }))
        {
            expected = new Generated[prompts.Length];
            for (int i = 0; i < prompts.Length; i++)
            {
                expected[i] = await Generate(engine, prompts[i], ct);
            }
        }

        var decoder = model.CreateBatchDecoder(slots: 2);
        Assert.True(decoder.KvBlockSize > 0, "the decoder is not paged by default");
        Assert.True(decoder.CachesKvBlocks, "the decoder does not cache blocks");
        using var cached = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions { StepCost = new StepCostModel(fixedMs: 1, perRowMs: 1, copyMs: 0, frozen: true) });
        var hits = new int[prompts.Length];
        // One after another: the first leaves blocks, the second (recurrent: a state snapshot at the shared prefix), the rest reuse them.
        for (int i = 0; i < 4; i++)
        {
            var r = await Generate(cached, prompts[i], ct);
            AssertSameGreedy(expected[i], r, nearTie);
            hits[i] = r.Cached;
        }

        // Two at once, both finding the shared prefix cached.
        var both = await Task.WhenAll(Generate(cached, prompts[4], ct), Generate(cached, prompts[5], ct));
        AssertSameGreedy(expected[4], both[0], nearTie);
        AssertSameGreedy(expected[5], both[1], nearTie);
        Assert.Equal(0, hits[0]);
        Assert.True(hits[recurrent ? 2 : 1] >= 32, $"cached tokens per prompt: {string.Join(", ", hits)}");
        Assert.True(both[0].Cached >= 32 && both[1].Cached >= 32, $"cached tokens: {both[0].Cached}, {both[1].Cached}");
        if (recurrent)
        {
            Assert.True(cached.GetMetrics().StateSnapshots >= 1);
        }

        // Three samples of one prompt at once (n = 3): the second and third fork the first's context. They are admitted in one pass (the
        // prompt is cached, so the first would otherwise finish its one-row prefill before a sample submitted a moment later arrives).
        long forks = cached.GetMetrics().ForkedSequences;
        cached.PauseAdmission();
        var pending = Enumerable.Range(0, 3).Select(_ => Generate(cached, prompts[1], ct)).ToList();
        Assert.True(await WaitForQueue(cached, 3, ct), "the samples were not queued");
        cached.ResumeAdmission();
        var samples = await Task.WhenAll(pending);
        Assert.All(samples, x => AssertSameGreedy(expected[1], x, nearTie));
        Assert.True(cached.GetMetrics().ForkedSequences - forks >= 1, "no sample forked the first one's context");
    }

    /// <summary>Waits until <paramref name="count"/> requests wait in the engine's queue (at most 10 s).</summary>
    private static async Task<bool> WaitForQueue(InferenceEngine engine, int count, CancellationToken ct)
    {
        for (int i = 0; i < 1000 && engine.GetMetrics().QueueDepth < count; i++)
        {
            await Task.Delay(10, ct);
        }

        return engine.GetMetrics().QueueDepth >= count;
    }

    /// <summary>
    /// Asserts that <paramref name="actual"/> decodes the reference's greedy tokens. With <paramref name="nearTie"/> &gt; 0 the
    /// two may part at a position where the reference's best two tokens are closer than that and the actual one picked the
    /// runner-up; the continuations differ from there on, so the comparison stops.
    /// </summary>
    private static void AssertSameGreedy(Generated expected, Generated actual, double nearTie)
    {
        Assert.Equal(expected.Tokens.Length, actual.Tokens.Length);
        for (int i = 0; i < expected.Tokens.Length; i++)
        {
            if (expected.Tokens[i] == actual.Tokens[i])
            {
                continue;
            }

            var alt = expected.Alternatives[i];
            double margin = alt.Count > 1 ? alt[0].Logprob - alt[1].Logprob : double.PositiveInfinity;
            bool tie = nearTie > 0 && margin < nearTie && alt.Count > 1 && alt[1].TokenId == actual.Tokens[i];
            Assert.True(tie, $"token {i}: {actual.Tokens[i]} instead of {expected.Tokens[i]} (reference margin {margin:F4}, near-tie bound {nearTie}); "
                + $"expected [{string.Join(", ", expected.Tokens)}], actual [{string.Join(", ", actual.Tokens)}]");
            return;
        }
    }

    private static async Task<Generated> Generate(InferenceEngine engine, int[] prompt, CancellationToken ct)
    {
        var r = await engine.Submit(new GenerationRequest
        {
            PromptTokens = prompt, MaxTokens = 16, StopAtEog = false, Logprobs = true, TopLogprobs = 2, Sampling = SamplingParams.GreedyDefault,
        }, ct).CompleteAsync(ct);
        Assert.Null(r.Error);
        return new Generated([.. r.Logprobs.Select(l => l.TokenId)], [.. r.Logprobs.Select(l => l.TopAlternatives)], r.Usage.CachedTokens);
    }

    private static IComputeDevice OpenDevice(bool gpu)
    {
        if (!gpu)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        IExecutionProvider p = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() == CudaProvider.ProviderName
            ? new CudaProvider()
            : new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, $"{p.Name} is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, $"no {p.Name} device");
        return p.OpenDevice(dev!);
    }
}
