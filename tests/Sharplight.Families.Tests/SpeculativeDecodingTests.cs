using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Speculative;
using Sharplight.Metal;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// End-to-end speculative decoding through the <see cref="InferenceEngine"/> on a model with recurrent layers (tiny random
/// Qwen3.5 with an MTP layer): greedy output with the MTP head or n-gram drafts is token-identical to decoding without
/// speculation, with several sequences in flight and drafts actually verified and rolled back.
/// </summary>
public partial class SpeculativeDecodingTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-qwen3.5-mtp");
    private const int Slots = 3;
    private const int Drafts = 3;

    /// <summary>
    /// Greedy steps of the plain GPU run whose top-2 logit margin is below this may pick the runner-up in the speculative run (#879: the tiny
    /// DSpark target's step 26 of one prompt is a 1e-4 tie, which 8-row verification passes flip on an RTX PRO 4500's CUDA kernels).
    /// </summary>
    private const float GpuNearTie = 0.01f;

    [Theory]
    [InlineData(false, "mtp", false)]
    [InlineData(false, "ngram", false)]
    [InlineData(true, "mtp", false)]
    [InlineData(true, "ngram", false)]
    [InlineData(true, "mtp", true)]
    [InlineData(true, "ngram", true)]
    public async Task GreedyOutput_Matches_NonSpeculativeDecoding(bool vulkan, string speculator, bool deviceSampling)
        => await Matches_NonSpeculativeDecoding(ModelPath, vulkan, speculator, deviceSampling, SamplingOptions.Greedy);

    /// <summary>
    /// NextN heads (DeepSeek-V3 on the latent decoder, GLM-4.5 / GLM-4 MoE on the generic decoder, imported from the checkpoint's trailing MTP
    /// layer; the Qwen3-Next MTP layer on the qwen3_5 adapter): one draft layer, and greedy output with it is token-identical.
    /// </summary>
    [Theory]
    [InlineData("tiny-random-deepseek-v3.1", false)]
    [InlineData("tiny-random-deepseek-v3.1", true)]
    [InlineData("tiny-random-glm-4.5", false)]
    [InlineData("tiny-random-glm-4.5", true)]
    [InlineData("tiny-random-glm-4-moe", false)]
    [InlineData("tiny-random-qwen3-next-moe", false)]
    [InlineData("tiny-random-qwen3-next-moe", true)]
    public async Task NextnHead_GreedyOutput_Matches_NonSpeculativeDecoding(string model, bool vulkan)
        => await Matches_NonSpeculativeDecoding(Path.Combine(Path.GetDirectoryName(ModelPath)!, model), vulkan, "mtp", vulkan, SamplingOptions.Greedy,
            m => Assert.Equal(1, m.Definition.Properties[WellKnown.DraftLayers]));

    /// <summary>
    /// Seeded sampling verified on the device: every verification row draws from the sequence's random stream at the position it
    /// would have without drafts, so the output is not just equally distributed but identical to decoding without speculation.
    /// </summary>
    [Theory]
    [InlineData("mtp")]
    [InlineData("ngram")]
    public async Task SeededSampling_OnDevice_Matches_NonSpeculativeDecoding(string speculator)
        => await Matches_NonSpeculativeDecoding(ModelPath, true, speculator, true, new SamplingOptions { Temperature = 0.5f, TopK = 4, Seed = 5 });

    /// <summary>
    /// An EAGLE-3 drafter (a separate checkpoint, loaded as the <see cref="AuxiliaryRoles.Draft"/> source of a tiny Llama target; its own
    /// 512-token vocabulary mapped to target ids, three fused target layers of another width than its own): greedy output with it is
    /// token-identical, Hugging Face and GGUF.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task Eagle3Drafter_GreedyOutput_Matches_NonSpeculativeDecoding(bool gguf, bool vulkan)
    {
        var (target, drafter) = Eagle3Paths(gguf);
        Assert.SkipUnless(Path.Exists(drafter), $"{drafter} not present");
        await Matches_NonSpeculativeDecoding(target, vulkan, "mtp", vulkan, SamplingOptions.Greedy,
            m => Assert.Equal(Eagle3DraftHead.TapsOutput, m.Definition.Properties[WellKnown.DraftHiddenSource]), new Dictionary<string, string> { [AuxiliaryRoles.Draft] = drafter });
    }

    /// <summary>
    /// The EAGLE-3 drafter's proposals after each prompt (two prompts drafted together) are the reference's: transformers' layer inputs of the
    /// target fused by a numpy forward of the drafter, the first draft from the prompt rows, the next two chained on the drafter's own
    /// pre-norm output, all mapped through d2t (<c>tools/mk_tiny_eagle3.py</c>).
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task Eagle3Drafter_Proposes_ReferenceDrafts(bool gguf, bool vulkan)
    {
        var (target, drafter) = Eagle3Paths(gguf);
        string referencePath = Path.Combine(Path.GetDirectoryName(ModelPath)!, "tiny-random-eagle3", "eagle3_reference.json");
        Assert.SkipUnless(Path.Exists(drafter) && File.Exists(referencePath), $"{drafter} or its reference not present");
        using var reference = JsonDocument.Parse(File.ReadAllText(referencePath));
        var cases = reference.RootElement.EnumerateArray().Select(e => (
            Prompt: e.GetProperty("prompt").EnumerateArray().Select(t => t.GetInt32()).ToArray(),
            Pending: e.GetProperty("pending").GetInt32(),
            Drafts: e.GetProperty("drafts").EnumerateArray().Select(t => t.GetInt32()).ToArray())).ToList();
        using var device = OpenDevice(vulkan);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = target,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64, DeviceSampling = vulkan,
            Auxiliary = { [AuxiliaryRoles.Draft] = drafter },
        }, cancellationToken: TestContext.Current.CancellationToken));
        var decoder = model.CreateBatchDecoder(Slots, maxLogitsRows: Slots * (Drafts + 1), draftTokens: Drafts);
        var recorder = new RecordingSpeculator(model.CreateMtpSpeculator(Slots, Drafts));
        var outputs = await Generate(model, decoder, recorder, [.. cases.Select(c => c.Prompt)], SamplingOptions.Greedy, TestContext.Current.CancellationToken);
        for (int i = 0; i < cases.Count; i++)
        {
            var (prompt, pending, drafts) = cases[i];
            Assert.Equal(pending, outputs[i][0]);
            int[] context = [.. prompt, pending];
            var proposal = recorder.Proposals.First(p => p.Context.SequenceEqual(context));
            Assert.Equal(drafts, proposal.Drafts);
        }
    }

    private static (string Target, string Drafter) Eagle3Paths(bool gguf)
    {
        string models = Path.GetDirectoryName(Path.GetDirectoryName(ModelPath))!;
        return gguf
            ? (Path.Combine(models, "gguf", "tiny-random-llama-eagle3-target-f32.gguf"), Path.Combine(models, "gguf", "tiny-random-eagle3-f32.gguf"))
            : (Path.Combine(models, "hf", "tiny-random-llama-eagle3-target"), Path.Combine(models, "hf", "tiny-random-eagle3"));
    }

    private static async Task Matches_NonSpeculativeDecoding(string modelPath, bool vulkan, string speculator, bool deviceSampling, SamplingOptions sampling,
        Action<LlmModel>? check = null, IReadOnlyDictionary<string, string>? auxiliary = null, bool cpuFallback = false, int slots = Slots,
        int maxPromptToken = 5000)
    {
        Assert.SkipUnless(Path.Exists(modelPath), $"{modelPath} not present");
        using var device = OpenDevice(vulkan);
        using var fallback = cpuFallback && vulkan ? OpenDevice(false) : null;
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = modelPath,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64, DeviceSampling = deviceSampling,
            Auxiliary = new Dictionary<string, string>(auxiliary ?? new Dictionary<string, string>()),
            Fallback = fallback is null ? null : new DeviceSlot { Device = fallback },
        }));
        Assert.True(model.HasDraftHead);
        check?.Invoke(model);
        var rng = new Random(11);
        // Repetitive prompts give the n-gram speculator something to find; the random model's own output repeats too.
        int[][] prompts = [.. Enumerable.Range(0, 4).Select(i =>
        {
            int[] motif = [.. Enumerable.Range(0, 3 + i).Select(_ => rng.Next(10, maxPromptToken))];
            return Enumerable.Repeat(motif, 4).SelectMany(m => m).ToArray();
        })];
        var ct = TestContext.Current.CancellationToken;

        // One slot: a multi-sequence decoder as the speculative one, not the session, whose CUDA prompt passes round differently (#438).
        var plain = slots > 1 ? model.CreateBatchDecoder(slots) : model.CreateBatchDecoder(slots, null, null, null, null, 0, null, false, singleSlotSession: false);
        // On a GPU greedy runs also report each step's runner-up: verification passes of several rows round differently from single rows, so a
        // near tie of a random model may flip there (#879). CPU runs stay exact.
        bool tolerateTies = vulkan && (sampling.IsGreedy);
        var (expected, _, alternatives) = await GenerateWithMetrics(model, plain, null, prompts, sampling, ct, topLogprobs: tolerateTies ? 2 : 0);
        var decoder = model.CreateBatchDecoder(slots, maxLogitsRows: slots * (Drafts + 1), draftTokens: Drafts);
        ISpeculator spec = speculator == "mtp" ? model.CreateMtpSpeculator(slots, Drafts) : new NgramSpeculator(Drafts, minNgram: 1);
        var (actual, metrics, _) = await GenerateWithMetrics(model, decoder, spec, prompts, sampling, ct);
        for (int i = 0; i < prompts.Length; i++)
        {
            int diverged = Enumerable.Range(0, Math.Min(expected[i].Length, actual[i].Length)).FirstOrDefault(k => expected[i][k] != actual[i][k], -1);
            if (tolerateTies && diverged >= 0 && alternatives[i][diverged] is [var top, var second] && top.Logprob - second.Logprob < GpuNearTie
                && actual[i][diverged] == second.Id)
            {
                // A near tie the speculative run resolved the other way: equal up to it, the rest continues another text.
                TestContext.Current.SendDiagnosticMessage($"sequence {i}: near tie at step {diverged} ({top.Logprob - second.Logprob:G3}), compared up to it");
                Assert.Equal(expected[i][..diverged], actual[i][..diverged]);
                continue;
            }

            Assert.Equal(expected[i], actual[i]);
        }

        Assert.True(metrics.DraftTokens > 0, "no drafts were verified");
        // The random MTP head rarely guesses right; the n-gram drafts of the repetitive prompts must be accepted (rows past the first verified).
        Assert.True(speculator != "ngram" || metrics.AcceptedDraftTokens > 0, $"no draft was accepted ({metrics.DraftTokens} verified)");
        TestContext.Current.SendDiagnosticMessage($"{speculator}: {metrics.AcceptedDraftTokens} of {metrics.DraftTokens} drafts accepted");
    }

    /// <summary>
    /// The draft head shares the embedding / LM head buffers of the decoder (<see cref="LlmModel.SharedWeights"/>): compiling it
    /// adds exactly its own weights to the device, and disposing it gives them back.
    /// </summary>
    [Fact]
    public void DraftHead_Reuses_DecoderWeights()
    {
        Assert.SkipUnless(Directory.Exists(ModelPath), $"{ModelPath} not present");
        using var device = OpenDevice(vulkan: true);
        Assert.True(device.SharesWeights);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = ModelPath,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64, DeviceSampling = false,
        }, cancellationToken: TestContext.Current.CancellationToken));
        static HashSet<IWeightSource> Sources(ComputeGraph g)
            => g.Nodes.SelectMany(n => n.Inputs).Where(v => v.Weight is not null).Select(v => v.Weight!.Source).ToHashSet<IWeightSource>(ReferenceEqualityComparer.Instance);
        var decodeSources = Sources(model.Definition.Graph(WellKnown.DecodeGraph));
        var draftWeights = model.Definition.Graph(WellKnown.DraftGraph).Nodes.SelectMany(n => n.Inputs).Where(v => v.Weight is not null)
            .Select(v => v.Weight!).DistinctBy(w => w.Source, ReferenceEqualityComparer.Instance).ToList();
        long draftOnly = draftWeights.Where(w => !decodeSources.Contains(w.Source)).Sum(w => w.ByteSize);
        long reused = draftWeights.Where(w => decodeSources.Contains(w.Source)).Sum(w => w.ByteSize);
        Assert.True(reused > draftOnly, $"the head should mostly reuse the decoder's weights ({reused} reused, {draftOnly} own)");

        using var decoder = model.CreateBatchDecoder(Slots, maxLogitsRows: Slots * (Drafts + 1), draftTokens: Drafts);
        long resident = model.SharedWeights.ResidentBytes;
        using (var spec = model.CreateMtpSpeculator(Slots, Drafts))
        {
            Assert.Equal(resident + draftOnly, model.SharedWeights.ResidentBytes);
        }

        Assert.Equal(resident, model.SharedWeights.ResidentBytes);
    }

    /// <summary>
    /// <see cref="M:Sharplight.Llm.LlmModel.EstimateFootprint(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Boolean,System.Nullable{System.Int32},System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with speculation counts exactly the record states of the rollback form and the
    /// draft head's own weights (not the ones it shares with the decoder).
    /// </summary>
    [Fact]
    public void Footprint_Counts_RollbackRecords_And_DraftHead()
    {
        Assert.SkipUnless(Directory.Exists(ModelPath), $"{ModelPath} not present");
        using var device = OpenDevice(vulkan: false);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = ModelPath, Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64 }, cancellationToken: TestContext.Current.CancellationToken));
        var plain = model.EstimateFootprint(Slots, 512, maxLogitsRows: Slots * (Drafts + 1));
        var spec = model.EstimateFootprint(Slots, 512, draftTokens: Drafts);
        var withHead = model.EstimateFootprint(Slots, 512, draftTokens: Drafts, draftHead: true);

        var ms = MultiSequence.Transform(model.Definition.Graph(WellKnown.DecodeGraph), Slots, 0, 0, Drafts + 1);
        long records = ms.Graph.Nodes.SelectMany(n => n.Inputs).Select(v => v.State).OfType<StateDefinition>().Distinct()
            .Where(s => s.Name.EndsWith(RecurrentRollback.RecordStateSuffix, StringComparison.Ordinal)).Sum(s => s.Type.ByteSize(s.Shape.Elements()));
        Assert.True(records > 0);
        Assert.Equal(plain.StateBytes + records, spec.StateBytes);
        Assert.Equal(plain.WeightBytes, spec.WeightBytes);

        var decodeSources = model.Definition.Graph(WellKnown.DecodeGraph).Nodes.SelectMany(n => n.Inputs).Where(v => v.Weight is not null)
            .Select(v => v.Weight!.Source).ToHashSet<IWeightSource>(ReferenceEqualityComparer.Instance);
        long headOwn = model.Definition.Graph(WellKnown.DraftGraph).Nodes.SelectMany(n => n.Inputs).Select(v => v.Weight).OfType<WeightInfo>()
            .DistinctBy(w => w.Source, ReferenceEqualityComparer.Instance).Where(w => !decodeSources.Contains(w.Source)).Sum(w => w.ByteSize);
        Assert.Equal(spec.WeightBytes + headOwn, withHead.WeightBytes);
        Assert.True(withHead.StateBytes > spec.StateBytes, "the head's KV cache is counted");
    }

    private static async Task<int[][]> Generate(LlmModel model, IBatchDecoder decoder, ISpeculator? spec, int[][] prompts, SamplingOptions sampling, CancellationToken ct,
        int maxTokens = 40, bool padSteps = false)
        => (await GenerateWithMetrics(model, decoder, spec, prompts, sampling, ct, maxTokens: maxTokens, padSteps: padSteps)).Tokens;

    /// <summary>
    /// Generates <paramref name="maxTokens"/> tokens per prompt; with <paramref name="topLogprobs"/> also each step's top alternatives (best first).
    /// <paramref name="padSteps"/> pads prompt-bearing steps to shape buckets wherever the caches allow (<see cref="EngineOptions.StepShapeBuckets"/>
    /// without <see cref="EngineOptions.PricedStepShapes"/>, so from the first step on, independent of the clock).
    /// </summary>
    private static async Task<(int[][] Tokens, EngineMetricsSnapshot Metrics, TokenAlternative[][][] Alternatives)> GenerateWithMetrics(LlmModel model, IBatchDecoder decoder,
        ISpeculator? spec, int[][] prompts, SamplingOptions sampling, CancellationToken ct, int topLogprobs = 0, int maxTokens = 40, bool padSteps = false)
    {
        // The step shapes follow the requests and not the clock (#1033): steps of other shapes round differently on a GPU, enough to flip the tiny
        // targets' near ties (6e-5 nats at the DSpark target's step 37 of the first prompt) between two runs that must agree. So no scheduling on
        // measured step prices (tile-aware prompt rows, priced chunk sizes, the cost model), which a GPU shared with other tests makes differ from
        // run to run, and steps at their exact shapes (priced shape buckets start padding once a run has measured both prices), ...
        using var engine = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions
        {
            Speculator = spec, TileAwarePrompts = false, PricedPromptChunks = false, StepShapeBuckets = padSteps, PricedStepShapes = false,
            StepCost = new StepCostModel(frozen: true),
        });
        Assert.Equal(spec is not null, engine.Speculates);
        // ... and all prompts are admitted in one pass: the scheduler thread runs from the engine's construction, so requests submitted one after
        // another would otherwise join the steps at timing-dependent points.
        engine.PauseAdmission();
        var handles = prompts.Select(p => engine.Submit(new GenerationRequest
        {
            PromptTokens = p, MaxTokens = maxTokens, StopAtEog = false, Logprobs = true, TopLogprobs = topLogprobs, Sampling = sampling,
        }, ct)).ToList();
        engine.ResumeAdmission();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync(ct)));
        foreach (var r in results)
        {
            Assert.Null(r.Failure);
        }

        return ([.. results.Select(r => r.Logprobs.Select(l => l.Id).ToArray())], engine.GetMetrics(),
            [.. results.Select(r => r.Logprobs.Select(l => l.TopAlternatives.OrderByDescending(a => a.Logprob).ToArray()).ToArray())]);
    }

    private static IComputeDevice OpenDevice(bool vulkan)
    {
        if (!vulkan)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        // The GPU cases (the "vulkan" rows) run on the provider the nightly runs pick (#889): Vulkan, or CUDA / Metal with
        // SHARPLIGHT_TEST_PROVIDER=cuda / metal (tests/Shared/TestGpu.cs).
        IExecutionProvider p = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() switch
        {
            CudaProvider.ProviderName => new CudaProvider(),
            MetalProvider.ProviderName => new MetalProvider(),
            _ => new VulkanProvider(),
        };
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, $"{p.Name} is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, $"no {p.Name} device");
        return p.OpenDevice(dev!);
    }
}
