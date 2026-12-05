using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Llm.Serving;
using Sharplight.Tests;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Serving batch invariance (#1453, <see cref="LlmLoadOptions.BatchInvariant"/>): a sequence's logits must not depend on what else runs in
/// the same step. One multi-sequence decoder prefills slot 0's 12-token prompt alone and then again in one step with other slots' prompts
/// (12 + 2s tokens), and decodes one row of slot 0 alone and next to the other slots' rows (prompts prefilled in steps of their own).
/// Without the option the prompt step's attention form followed the step (split-K decoding for 12 rows alone, flash attention for 26 rows
/// together; the decode key splits followed the step's rows) and so did the row norm's reduction order above the SM count: Qwen3-8B-FP4 moved
/// by 2.84 (2 sequences) / 1.55 (16). Then the output head's forms chosen by the row count (bf16: the f32 matvec for one row, the skinny GEMM,
/// gemm_cm2; Q8_0: the f32 matvec, the integer-dot matvec for 2-8, the int8 GEMM above) moved it by 2-4e-3 (bf16) / 0.2 (Q8_0), until its
/// products took gemm_cm2 from one row (#1471): now bit-identical. Qwen3-8B-FP8's FP8 products changed form with the row count (the skinny
/// GEMM / matvec below 9 rows, the register-streaming decode GEMM, the tensor-copy 128-row tiles, norm-written E4M3 rows from 17 rows; prompt
/// 0.3-0.5, 40 decode rows 1.3) until they took gemm_fp8_native from one row (#1472), and the row norm's 1024- and 256-thread forms (steps up to
/// and above the SM count) contracted the sum of squares differently (0.44): now bit-identical; the 40-sequence case runs every prompt in one
/// 2,040-row step and 40 decode rows. Qwen3.5-0.8B's narrow projections split K for every row count (#1471); its 16- and 40-sequence prompt
/// steps (432 / 2,040 rows) sum the split's slices inside one gemm_cm2 workgroup (#1484), slot 0's prompt alone and the decode rows through
/// the split-K launch and its reduction. Skips when the checkpoint is absent and under SHARPLIGHT_TEST_PROVIDER=vulkan (CUDA-only option).
/// </summary>
public class ServingBatchInvarianceTests(ITestOutputHelper output)
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>Services importing quantized checkpoints with the Q8_0 output head, as served by default (#1314; <see cref="TestHost"/> keeps it 16-bit).</summary>
    private static readonly Lazy<ServiceProvider> s_quantizedHead = new(() => SharplightDefaults.CreateServiceProvider());

    /// <summary>
    /// Checkpoints (folder names under <c>~/models/hfsnap</c> or <c>~/models/hf</c>), the sequence counts of the shared steps and whether the
    /// output head is imported as Q8_0 (else it keeps the checkpoint's bf16). Every case must come out bit-identical.
    /// </summary>
    public static TheoryData<string, int, bool> Cases() => new()
    {
        { "Qwen3-8B-FP4", 2, false },
        { "Qwen3-8B-FP4", 5, false },
        { "Qwen3-8B-FP4", 16, false },
        { "Qwen3-8B-FP4", 2, true },
        { "Qwen3-8B-FP4", 16, true },
        { "Qwen3.5-0.8B", 2, false },
        { "Qwen3.5-0.8B", 16, false },
        { "Qwen3.5-0.8B", 40, false },
        { "Qwen3-8B-FP8", 2, false },
        { "Qwen3-8B-FP8", 5, false },
        { "Qwen3-8B-FP8", 16, false },
        { "Qwen3-8B-FP8", 16, true },
        { "Qwen3-8B-FP8", 40, false },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void SequenceLogits_DoNotDependOnTheStep(string checkpoint, int sequences, bool quantizedHead)
    {
        string? path = new[] { "hfsnap", "hf" }.Select(d => Path.Combine(Home, "models", d, checkpoint)).FirstOrDefault(ModelFiles.HasWeights);
        if (path is null)
        {
            Assert.Skip($"{checkpoint} not present");
        }

        // The option is CUDA-only (LlmLoadOptions.BatchInvariant): other providers keep the per-step forms, so the nightly Vulkan run
        // (SHARPLIGHT_TEST_PROVIDER=vulkan) has nothing to check here (#1669: RTX 4090 Vulkan prompt 0.3-0.86, decode up to 1.31 apart).
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() == VulkanProvider.ProviderName,
            "batch-invariant serving is CUDA-only");
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, $"{provider.Name} is not available");
        var devices = provider.GetDevices();
        var info = devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0];
        using var device = provider.OpenDevice(info);
        var ct = TestContext.Current.CancellationToken;
        var loader = quantizedHead ? s_quantizedHead.Value.GetRequiredService<ModelLoader>() : TestHost.Loader;
        using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = 256,
            // Every prompt in one step (40 sequences: 2,040 tokens).
            MaxBatchTokens = Math.Max(512, sequences * 12 + sequences * (sequences - 1)),
            DeviceSampling = false,
            BatchInvariant = true,
        }, cancellationToken: ct));
        var rng = new Random(5);
        int[][] prompts = [.. Enumerable.Range(0, sequences).Select(s => Enumerable.Range(0, 12 + 2 * s).Select(_ => rng.Next(100, 20000)).ToArray())];
        int[] next = [.. Enumerable.Range(0, sequences).Select(_ => rng.Next(100, 20000))];
        using var decoder = model.CreateBatchDecoder(sequences, null, null, null, null, 0, null, false, singleSlotSession: false);

        void ResetAll()
        {
            for (int s = 0; s < sequences; s++)
            {
                decoder.Reset(s);
            }
        }

        // Slot 0's prompt alone, then its decode row alone.
        ResetAll();
        float[] promptAlone = decoder.Step([new SequenceInput(0, prompts[0])])[0].ToArray();
        float[] decodeAlone = decoder.Step([new SequenceInput(0, next.AsMemory(0, 1))])[0].ToArray();

        // All prompts in one step.
        ResetAll();
        float[] promptShared = decoder.Step([.. Enumerable.Range(0, sequences).Select(s => new SequenceInput(s, prompts[s]))])[0].ToArray();

        // Prompts in steps of their own, then one decode step of every slot.
        ResetAll();
        for (int s = 0; s < sequences; s++)
        {
            decoder.Step([new SequenceInput(s, prompts[s])]);
        }

        float[] decodeShared = decoder.Step([.. Enumerable.Range(0, sequences).Select(s => new SequenceInput(s, next.AsMemory(s, 1)))])[0].ToArray();

        static double MaxDiff(float[] a, float[] b)
        {
            double d = 0;
            for (int i = 0; i < a.Length; i++)
            {
                d = Math.Max(d, Math.Abs(a[i] - b[i]));
            }

            return d;
        }

        double prompt = MaxDiff(promptAlone, promptShared), decode = MaxDiff(decodeAlone, decodeShared);
        output.WriteLine($"{checkpoint} ({(quantizedHead ? "Q8_0" : "bf16")} head), {sequences} sequences: prompt step max |d| {prompt:G3}, decode step max |d| {decode:G3}");
        Assert.Equal(0, prompt);
        Assert.Equal(0, decode);
    }

    /// <summary>
    /// A prompt shorter than <see cref="IBatchDecoder.MinPromptRunRows"/> runs on split-K decoding however it is cut (a slot-context or
    /// prefix-cache hit leaves its last row or rows to compute): its last row's logits must not depend on the runs (#1473).
    /// </summary>
    [Theory]
    [MemberData(nameof(EngineCases))]
    public void ShortPrompt_DoesNotDependOnItsRuns(string checkpoint)
    {
        string? path = new[] { "hfsnap", "hf" }.Select(d => Path.Combine(Home, "models", d, checkpoint)).FirstOrDefault(ModelFiles.HasWeights);
        if (path is null)
        {
            Assert.Skip($"{checkpoint} not present");
        }

        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, $"{provider.Name} is not available");
        var devices = provider.GetDevices();
        using var device = provider.OpenDevice(devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0]);
        var ct = TestContext.Current.CancellationToken;
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = 256,
            MaxBatchTokens = 64,
            DeviceSampling = false,
            BatchInvariant = true,
        }, cancellationToken: ct));
        using var decoder = model.CreateBatchDecoder(2, 256, null, null, 2 * 256L, 0, null, false, singleSlotSession: false);
        var rng = new Random(11);
        int[] prompt = [.. Enumerable.Range(0, 15).Select(_ => rng.Next(100, 20000))];
        int[] other = [.. Enumerable.Range(0, 15).Select(_ => rng.Next(100, 20000))];

        float[] Run(params int[] cuts)
        {
            decoder.Reset(0);
            decoder.Reset(1);
            int pos = 0;
            float[] last = [];
            foreach (int end in cuts.Append(prompt.Length))
            {
                bool final = end == prompt.Length;
                // The other slot's prompt rides along in the first step (a step of two runs).
                var inputs = new List<SequenceInput> { new(0, prompt.AsMemory(pos, end - pos), final) };
                if (pos == 0)
                {
                    inputs.Add(new SequenceInput(1, other, true));
                }

                var logits = decoder.Step(inputs);
                if (final)
                {
                    last = logits[0].ToArray();
                }

                pos = end;
            }

            return last;
        }

        float[] whole = Run();
        foreach (int[] cuts in new[] { new[] { 14 }, new[] { 8 }, new[] { 4, 9, 13 } })
        {
            float[] cut = Run(cuts);
            double d = whole.Zip(cut, (a, b) => (double)Math.Abs(a - b)).Max();
            output.WriteLine($"{checkpoint} runs cut at {string.Join(",", cuts)}: max |d logit| {d:G3}");
            Assert.Equal(0, d);
        }
    }

    /// <summary>
    /// Checkpoints of the engine case (<see cref="Generation_DoesNotDependOnChunkingOrCacheHits"/>): FP4, FP8 (#1472) and bf16
    /// ones (the FP4 one is absent on fedora-ws).
    /// </summary>
    public static TheoryData<string> EngineCases() => new() { "Qwen3-8B-FP4", "Qwen3-8B-FP8", "Qwen2.5-0.5B-Instruct", "Llama-3.1-8B-Instruct" };

    /// <summary>
    /// The engine side (#1473): a 40-token prompt that runs alone in one run (flash attention) must generate the same tokens with the same
    /// logprobs when the step budget cuts it into chunks next to another prompt and its decode rows, and when a cached prefix (two 16-token
    /// blocks of an earlier prompt) holds most of it. Before #1473 the chunking left a short rest and the cache hit left 8 rows to compute,
    /// which ran on split-K decoding instead of flash attention; now the engine keeps every prompt chunk at least
    /// <see cref="IBatchDecoder.MinPromptRunRows"/> rows long (24 + 16 chunks, at most 24 reused / cached tokens).
    /// </summary>
    [Theory]
    [MemberData(nameof(EngineCases))]
    public async Task Generation_DoesNotDependOnChunkingOrCacheHits(string checkpoint)
    {
        string? path = new[] { "hfsnap", "hf" }.Select(d => Path.Combine(Home, "models", d, checkpoint)).FirstOrDefault(ModelFiles.HasWeights);
        if (path is null)
        {
            Assert.Skip($"{checkpoint} not present");
        }

        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, $"{provider.Name} is not available");
        var devices = provider.GetDevices();
        using var device = provider.OpenDevice(devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0]);
        var ct = TestContext.Current.CancellationToken;
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = 256,
            MaxBatchTokens = 64,
            DeviceSampling = false,
            BatchInvariant = true,
        }, cancellationToken: ct));
        const int slots = 4;
        using var decoder = model.CreateBatchDecoder(slots, 256, null, null, slots * 256L, 0, null, false, singleSlotSession: false);
        Assert.Equal(16, decoder.MinPromptRunRows);
        using var engine = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions { MaxBatchTokens = 64 });

        var rng = new Random(7);
        int[] Tokens(int n) => [.. Enumerable.Range(0, n).Select(_ => rng.Next(100, 20000))];
        int[] prefix = Tokens(32);
        int[] target = [.. prefix, .. Tokens(8)];
        int[] sharing = [.. prefix, .. Tokens(8)];
        int[] other = Tokens(30);

        GenerationRequest Req(int[] prompt, bool bypass = false) => new()
        {
            PromptTokens = prompt, MaxTokens = 8, StopAtEog = false, Logprobs = true, Sampling = SamplingOptions.Greedy, BypassPrefixCache = bypass,
        };

        async Task<GenerationResult> Run(GenerationRequest request) => await engine.Submit(request, ct).CompleteAsync(ct);

        // Alone, without the cache: one run of 40 rows.
        var alone = await Run(Req(target, bypass: true));

        // A 30-token prompt arrives with the target: the 64-row step leaves 34 rows for the target, which the engine before #1473 cut into
        // 34 + 6 (the 6 rows on split-K decoding), now 24 + 16.
        engine.PauseAdmission();
        var wave = new[] { engine.Submit(Req(other, bypass: true), ct), engine.Submit(Req(target, bypass: true), ct) };
        engine.ResumeAdmission();
        var chunked = (await Task.WhenAll(wave.Select(h => h.CompleteAsync(ct))))[^1];

        // A cache hit: an earlier prompt with the same 32-token prefix published its blocks.
        await Run(Req(sharing));
        var cached = await Run(Req(target));

        foreach (var (name, r) in new[] { ("chunked", chunked), ("cached", cached) })
        {
            Assert.Null(r.Failure);
            double diff = alone.Logprobs.Zip(r.Logprobs, (a, b) => (double)Math.Abs(a.Logprob - b.Logprob)).Max();
            output.WriteLine($"{checkpoint} {name}: cached {r.Usage.CachedTokens} tokens, max |d logprob| {diff:G3}, ids {string.Join(",", r.Logprobs.Select(l => l.Id))}");
        }

        // The slot's own context (the target alone ran in it) or the cached blocks: at most 24 tokens, so 16 or more rows run.
        Assert.InRange(cached.Usage.CachedTokens, 16, 24);
        Assert.Equal(alone.Logprobs.Select(l => (l.Id, l.Logprob)), chunked.Logprobs.Select(l => (l.Id, l.Logprob)));
        Assert.Equal(alone.Logprobs.Select(l => (l.Id, l.Logprob)), cached.Logprobs.Select(l => (l.Id, l.Logprob)));
    }

    /// <summary>
    /// Preemption (#1530): a sequence whose blocks a growing neighbor takes recomputes its context later (prompt and decoded tokens). Its
    /// prompt rows took flash attention in runs of at least <see cref="IBatchDecoder.MinPromptRunRows"/> rows, its decoded rows split-K
    /// decoding; the replay must compute each row in that form again, so the sequence generates the same tokens with the same logprobs as
    /// when it runs alone. A pool of 9 blocks of 16 tokens holds the two 40-token prompts and their first 32 tokens each; then the newer
    /// sequence (the target) gives its blocks back and replays 72 rows once the other has finished (before #1530: 64 + 8 rows on flash
    /// attention, the decoded rows included).
    /// </summary>
    [Theory]
    [MemberData(nameof(EngineCases))]
    public async Task Generation_DoesNotDependOnPreemption(string checkpoint)
    {
        string? path = new[] { "hfsnap", "hf" }.Select(d => Path.Combine(Home, "models", d, checkpoint)).FirstOrDefault(ModelFiles.HasWeights);
        if (path is null)
        {
            Assert.Skip($"{checkpoint} not present");
        }

        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, $"{provider.Name} is not available");
        var devices = provider.GetDevices();
        using var device = provider.OpenDevice(devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0]);
        var ct = TestContext.Current.CancellationToken;
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = 128,
            MaxBatchTokens = 64,
            DeviceSampling = false,
            BatchInvariant = true,
        }, cancellationToken: ct));
        using var decoder = model.CreateBatchDecoder(2, 128, null, null, 9 * 16L, 0, null, false, singleSlotSession: false);
        Assert.Equal(16, decoder.MinPromptRunRows);
        Assert.Equal(16, decoder.KvBlockSize);
        using var engine = new InferenceEngine(decoder, model.Tokenizer,
            new EngineOptions { MaxBatchTokens = 64, KvAdmission = KvAdmissionPolicy.Preempt });

        var rng = new Random(13);
        int[] Tokens(int n) => [.. Enumerable.Range(0, n).Select(_ => rng.Next(100, 20000))];
        int[] target = Tokens(40);
        int[] other = Tokens(40);

        GenerationRequest Req(int[] prompt, int max) => new()
        {
            PromptTokens = prompt, MaxTokens = max, StopAtEog = false, Logprobs = true, Sampling = SamplingOptions.Greedy, BypassPrefixCache = true,
        };

        var alone = await engine.Submit(Req(target, 40), ct).CompleteAsync(ct);
        Assert.Equal(0, engine.GetMetrics().Preemptions);

        // The other sequence first: the target is the newer one, which preemption takes.
        var first = engine.Submit(Req(other, 80), ct);
        var second = engine.Submit(Req(target, 40), ct);
        var preempted = (await Task.WhenAll(first.CompleteAsync(ct), second.CompleteAsync(ct)))[1];
        Assert.Null(preempted.Failure);
        Assert.True(engine.GetMetrics().Preemptions >= 1, "expected a preemption");
        double diff = alone.Logprobs.Zip(preempted.Logprobs, (a, b) => (double)Math.Abs(a.Logprob - b.Logprob)).Max();
        output.WriteLine($"{checkpoint} preempted ({engine.GetMetrics().Preemptions}x): max |d logprob| {diff:G3}, ids {string.Join(",", preempted.Logprobs.Select(l => l.Id))}");
        Assert.Equal(alone.Logprobs.Select(l => (l.Id, l.Logprob)), preempted.Logprobs.Select(l => (l.Id, l.Logprob)));
    }
}
