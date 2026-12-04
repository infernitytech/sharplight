using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Families.Tests;

/// <summary>
/// DFlash block drafters (llama.cpp <c>dflash</c> GGUF, loaded as the <see cref="AuxiliaryRoles.Draft"/> source of the tiny Llama target of the
/// EAGLE-3 tests; <c>tools/mk_tiny_dflash.py</c>): a plain drafter and a DFlash2 drafter (convolution, selector lattice, sinks, post norms); a DSpark
/// drafter (Inkling 2's form: per-layer context K / V, mask embeddings, gated Markov head; <c>tools/mk_tiny_dspark.py</c>, with its own tiny Qwen3 target),
/// its anchor-sampling form (#558) and Mistral Large 4's DSpark backbone (#740: latent-attention stages, YaRN, <c>DSPARK_VARIANT=mistral4</c>; #814: the
/// same drafter in Mistral's native form, params.json + consolidated.safetensors, through the HF importer). The GPU rows (<c>vulkan: true</c>) run on
/// the provider in <c>SHARPLIGHT_TEST_PROVIDER</c> (Vulkan by default, <c>cuda</c> / <c>metal</c>; #889: the DeepSeek-V4 / V4.1 drafters' windowed
/// non-causal attention with sinks on a K = V cache verified on CUDA).
/// </summary>
public partial class SpeculativeDecodingTests
{
    /// <summary>Greedy output with the block drafter is token-identical to decoding without it, several sequences in flight.</summary>
    [Theory]
    [InlineData("tiny-random-dflash-f32.gguf", false)]
    [InlineData("tiny-random-dflash-f32.gguf", true)]
    [InlineData("tiny-random-dflash2-f32.gguf", false)]
    [InlineData("tiny-random-dflash2-f32.gguf", true)]
    [InlineData("tiny-random-dspark-f32.gguf", false)]
    [InlineData("tiny-random-dspark-f32.gguf", true)]
    [InlineData("tiny-random-dspark-anchor-f32.gguf", false)]
    [InlineData("tiny-random-dspark-anchor-f32.gguf", true)]
    [InlineData("tiny-random-dspark-mistral4-f32.gguf", false)]
    [InlineData("tiny-random-dspark-mistral4-f32.gguf", true)]
    [InlineData("tiny-random-dspark-dsv4-f32.gguf", false)]
    [InlineData("tiny-random-dspark-dsv4-f32.gguf", true)]
    [InlineData("tiny-random-dspark-dsv41-f32.gguf", false)]
    [InlineData("tiny-random-dspark-dsv41-f32.gguf", true)]
    [InlineData(MistralFormatDrafter, false)]
    [InlineData(MistralFormatDrafter, true)]
    [InlineData(DeepseekV4HfDrafter, false)]
    [InlineData(DeepseekV4HfDrafter, true)]
    [InlineData(DeepseekV41HfDrafter, false)]
    [InlineData(DeepseekV41HfDrafter, true)]
    public async Task DflashDrafter_GreedyOutput_Matches_NonSpeculativeDecoding(string drafterFile, bool vulkan)
    {
        var (target, drafter, _) = DflashPaths(drafterFile);
        Assert.SkipUnless(DrafterPresent(drafter), $"{drafter} not present");
        await Matches_NonSpeculativeDecoding(target, vulkan, "mtp", vulkan, SamplingOptions.Greedy, m =>
        {
            Assert.Equal(DflashDraftHead.TapsOutput, m.Definition.Properties[WellKnown.DraftHiddenSource]);
            Assert.Equal(8, m.Definition.Property<int>(WellKnown.DraftBlockSize));
        }, new Dictionary<string, string> { [AuxiliaryRoles.Draft] = drafter });
    }

    /// <summary>
    /// A DSpark drafter on a <c>latent_decoder</c> target (#923: Mistral Small 4 and Mistral Large 4 are latent-attention targets): the tiny
    /// Mistral Large 4 target with the tiny mistral4 drafter, its Markov rows cut to the target's 512 tokens
    /// (<c>tools/mk_tiny_dspark_latent_target.py</c>); the token graphs export the drafter's target layers and greedy speculative output equals plain
    /// decoding.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task DflashDrafter_OnLatentDecoderTarget_GreedyOutput_Matches_NonSpeculativeDecoding(bool vulkan)
    {
        string gguf = Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(ModelPath))!, "gguf");
        string target = Path.Combine(gguf, "tiny-random-mistral-large4-native-f32.gguf");
        string drafter = Path.Combine(gguf, "tiny-random-dspark-mistral4-v512-f32.gguf");
        Assert.SkipUnless(File.Exists(drafter), $"{drafter} not present (tools/mk_tiny_dspark_latent_target.py)");
        await Matches_NonSpeculativeDecoding(target, vulkan, "mtp", vulkan, SamplingOptions.Greedy, m =>
        {
            Assert.Equal("latent_decoder", m.Definition.Architecture);
            Assert.Equal(DflashDraftHead.TapsOutput, m.Definition.Properties[WellKnown.DraftHiddenSource]);
            Assert.True(m.Definition.Graphs[WellKnown.DecodeGraph].Outputs.ContainsKey(DflashDraftHead.TapsOutput));
        }, new Dictionary<string, string> { [AuxiliaryRoles.Draft] = drafter }, maxPromptToken: 512);
    }

    /// <summary>
    /// The block drafter's proposals are the reference's (a float64 numpy forward of llama.cpp's dflash graph over transformers' layer inputs of
    /// the target, greedy verification, 24 generated tokens): two prompts drafted in one batch match the reference's single sequences, for every
    /// proposal whose smallest top-2 gap leaves room for f32 rounding; the first proposal always. The anchor-sampling DSpark drafter (#558:
    /// pending row drafting, vanilla Markov head over a reduced vocabulary, confidence head) also runs with a confidence cutoff: proposals end
    /// before the reference's first draft below it (proposals with a confidence within 0.02 of the cutoff are not compared).
    /// <paramref name="padSteps"/> (#1437): with prompt-bearing steps padded to shape buckets the proposals stay the reference's; only the
    /// prompt step is padded, the verification steps (a token and its drafts) keep their exact shapes. Padding them to 64 rows moved the
    /// target features of every verified row on CUDA and flipped a DeepSeek-V4.1 drafter's proposal.
    /// </summary>
    [Theory]
    [InlineData("tiny-random-dflash-f32.gguf", false, 0f)]
    [InlineData("tiny-random-dflash-f32.gguf", true, 0f)]
    [InlineData("tiny-random-dflash2-f32.gguf", false, 0f)]
    [InlineData("tiny-random-dflash2-f32.gguf", true, 0f)]
    [InlineData("tiny-random-dspark-f32.gguf", false, 0f)]
    [InlineData("tiny-random-dspark-f32.gguf", true, 0f)]
    [InlineData("tiny-random-dspark-anchor-f32.gguf", false, 0f)]
    [InlineData("tiny-random-dspark-anchor-f32.gguf", true, 0f)]
    [InlineData("tiny-random-dspark-anchor-f32.gguf", false, 0.5f)]
    [InlineData("tiny-random-dspark-anchor-f32.gguf", true, 0.5f)]
    [InlineData("tiny-random-dspark-mistral4-f32.gguf", false, 0f)]
    [InlineData("tiny-random-dspark-mistral4-f32.gguf", true, 0f)]
    [InlineData("tiny-random-dspark-dsv4-f32.gguf", false, 0f)]
    [InlineData("tiny-random-dspark-dsv4-f32.gguf", true, 0f)]
    [InlineData("tiny-random-dspark-dsv41-f32.gguf", false, 0f)]
    [InlineData("tiny-random-dspark-dsv41-f32.gguf", true, 0f)]
    [InlineData("tiny-random-dspark-dsv41-f32.gguf", false, 0.5f)]
    [InlineData(MistralFormatDrafter, false, 0f)]
    [InlineData(MistralFormatDrafter, true, 0f)]
    [InlineData(DeepseekV4HfDrafter, false, 0f)]
    [InlineData(DeepseekV4HfDrafter, true, 0f)]
    [InlineData(DeepseekV41HfDrafter, false, 0f)]
    [InlineData(DeepseekV41HfDrafter, true, 0f)]
    [InlineData(Inkling2DsparkGgufDrafter, false, 0f)]
    [InlineData(Inkling2DsparkGgufDrafter, true, 0f)]
    [InlineData(Inkling2DsparkMtpDrafter, false, 0f)]
    [InlineData(Inkling2DsparkMtpDrafter, true, 0f)]
    [InlineData(Inkling2DsparkBundledDrafter, false, 0f)]
    [InlineData("tiny-random-dflash-f32.gguf", true, 0f, true)]
    [InlineData("tiny-random-dspark-f32.gguf", true, 0f, true)]
    [InlineData("tiny-random-dspark-dsv4-f32.gguf", true, 0f, true)]
    [InlineData("tiny-random-dspark-dsv41-f32.gguf", true, 0f, true)]
    [InlineData(DeepseekV41HfDrafter, true, 0f, true)]
    public async Task DflashDrafter_Proposes_ReferenceDrafts(string drafterFile, bool vulkan, float minConfidence, bool padSteps = false)
    {
        var (target, drafter, referencePath) = DflashPaths(drafterFile);
        Assert.SkipUnless(DrafterPresent(drafter) && File.Exists(referencePath), $"{drafter} or its reference not present");
        using var reference = JsonDocument.Parse(File.ReadAllText(referencePath));
        using var device = OpenDevice(vulkan);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = target,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64, DeviceSampling = vulkan,
            Auxiliary = { [AuxiliaryRoles.Draft] = drafter },
        }, cancellationToken: TestContext.Current.CancellationToken));
        var cases = reference.RootElement.EnumerateArray().Select(e =>
        {
            var engine = e.GetProperty("engine");
            int[] prompt = [.. e.GetProperty("prompt").EnumerateArray().Select(t => t.GetInt32())];
            int[] output = [.. engine.GetProperty("output").EnumerateArray().Select(t => t.GetInt32())];
            return (Prompt: prompt, Sequence: (int[])[.. prompt, .. output],
                Proposals: engine.GetProperty("proposals").EnumerateArray().Select(p => p.EnumerateArray().Select(t => t.GetInt32()).ToArray()).ToArray(),
                Gaps: engine.GetProperty("gaps").EnumerateArray().Select(g => g.GetDouble()).ToArray(),
                Lengths: engine.GetProperty("context_lengths").EnumerateArray().Select(l => l.GetInt32()).ToArray(),
                Confidences: engine.TryGetProperty("confidences", out var conf)
                    ? conf.EnumerateArray().Select(p => p.EnumerateArray().Select(t => t.GetDouble()).ToArray()).ToArray() : null);
        }).ToList();

        var decoder = model.CreateBatchDecoder(Slots, maxLogitsRows: Slots * (Drafts + 1), draftTokens: Drafts);
        var speculator = model.CreateMtpSpeculator(Slots, Drafts);
        if (minConfidence > 0f)
        {
            var block = Assert.IsType<Llm.Serving.Speculative.BlockDraftSpeculator>(speculator);
            Assert.True(block.HasConfidence);
            block.MinConfidence = minConfidence;
        }

        var recorder = new RecordingSpeculator(speculator);
        var outputs = await Generate(model, decoder, recorder, [.. cases.Select(c => c.Prompt)], SamplingOptions.Greedy, TestContext.Current.CancellationToken,
            padSteps: padSteps);
        if (padSteps && decoder is Llm.Serving.MultiSequenceDecoder { RecordsStepShapes: true } multi)
        {
            // The prompts run in one step, padded to a bucket of rows; no verification step adds pad rows.
            int promptRows = cases.Sum(c => c.Prompt.Length);
            Assert.True(promptRows < Llm.Serving.MultiSequenceDecoder.StepRowsBucket);
            Assert.Equal(Llm.Serving.MultiSequenceDecoder.StepRowsBucket - promptRows, multi.PadRowsRun);
        }

        int compared = 0;
        foreach (var c in cases)
        {
            Assert.Equal(c.Sequence[c.Prompt.Length..], outputs[cases.IndexOf(c)][..(c.Sequence.Length - c.Prompt.Length)]);
            for (int j = 0; j < c.Proposals.Length; j++)
            {
                var context = c.Sequence[..c.Lengths[j]];
                var proposal = recorder.Proposals.FirstOrDefault(p => p.Context.SequenceEqual(context));
                var expected = c.Proposals[j];
                if (minConfidence > 0f)
                {
                    var confidences = c.Confidences![j];
                    int keep = Array.FindIndex(confidences, x => x < minConfidence) is >= 0 and var cut ? cut : confidences.Length;
                    if (confidences.Take(keep + 1).Any(x => Math.Abs(x - minConfidence) < 0.02) || c.Gaps[j] < 5e-3)
                    {
                        continue;
                    }

                    expected = expected[..keep];
                    if (keep == 0)
                    {
                        Assert.Null(proposal.Drafts);
                        compared++;
                        continue;
                    }
                }

                if (j == 0)
                {
                    Assert.NotNull(proposal.Drafts);
                }

                if (proposal.Drafts is null || (j > 0 && c.Gaps[j] < 5e-3))
                {
                    continue;
                }

                Assert.Equal(expected, proposal.Drafts);
                compared++;
            }
        }

        TestContext.Current.SendDiagnosticMessage($"{drafterFile}: {compared} proposals compared");
        Assert.True(compared >= cases.Count * 4, $"only {compared} proposals compared");
    }

    /// <summary>
    /// The drafter's context pass (#880, <see cref="WellKnown.DraftContextGraph"/>): with prompts longer than
    /// <see cref="Llm.Serving.Speculative.BlockDraftSpeculator.ContextFeedRows"/> (prefilled in chunks of 64 rows) the prompt rows reach the
    /// drafter's cache through it, and the proposals of every sequence equal those with the prompt rows run through the draft graph as context
    /// rows (<see cref="Llm.Serving.Speculative.BlockDraftSpeculator.UsesContextPass"/> false), several sequences in flight. Drafters whose context
    /// rows run through their stages (latent attention, hyper-connections) have no context pass.
    /// </summary>
    [Theory]
    [InlineData("tiny-random-dflash-f32.gguf", false, true)]
    [InlineData("tiny-random-dflash-f32.gguf", true, true)]
    [InlineData("tiny-random-dflash2-f32.gguf", false, true)]
    [InlineData("tiny-random-dflash2-f32.gguf", true, true)]
    [InlineData("tiny-random-dspark-f32.gguf", false, true)]
    [InlineData("tiny-random-dspark-f32.gguf", true, true)]
    [InlineData("tiny-random-dspark-anchor-f32.gguf", false, true)]
    [InlineData("tiny-random-dspark-anchor-f32.gguf", true, true)]
    [InlineData("tiny-random-dspark-mistral4-f32.gguf", false, false)]
    [InlineData("tiny-random-dspark-dsv4-f32.gguf", false, false)]
    [InlineData(Inkling2DsparkGgufDrafter, false, true)]
    [InlineData(Inkling2DsparkMtpDrafter, false, true)]
    public async Task DflashDrafter_ContextPass_Proposes_DraftGraphDrafts(string drafterFile, bool vulkan, bool contextPass)
    {
        var (target, drafter, referencePath) = DflashPaths(drafterFile);
        Assert.SkipUnless(DrafterPresent(drafter) && File.Exists(referencePath), $"{drafter} or its reference not present");
        using var reference = JsonDocument.Parse(File.ReadAllText(referencePath));
        using var device = OpenDevice(vulkan);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = target,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64, DeviceSampling = vulkan,
            Auxiliary = { [AuxiliaryRoles.Draft] = drafter },
        }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal(contextPass, model.Definition.Graphs.ContainsKey(WellKnown.DraftContextGraph));
        if (!contextPass)
        {
            return;
        }

        // The reference cases' prompts and outputs, repeated to 100 tokens (64 + 36 prompt rows, both chunks above the cutoff).
        int[][] prompts = [.. reference.RootElement.EnumerateArray().Select(e =>
        {
            int[] tokens = [.. e.GetProperty("prompt").EnumerateArray().Concat(e.GetProperty("engine").GetProperty("output").EnumerateArray()).Select(t => t.GetInt32())];
            return Enumerable.Range(0, 100).Select(i => tokens[i % tokens.Length]).ToArray();
        })];
        var ct = TestContext.Current.CancellationToken;
        // #950: the context pass takes the target's features on the device where both models share it (CUDA); deviceFeatures false reads
        // them back and uploads them.
        async Task<(int[][] Outputs, List<(int[] Context, int[] Drafts)> Proposals, Llm.Serving.TokenAlternative[][][] Alternatives)> Run(bool usesContextPass, bool deviceFeatures)
        {
            var decoder = model.CreateBatchDecoder(Slots, maxLogitsRows: Slots * (Drafts + 1), draftTokens: Drafts);
            var speculator = Assert.IsType<Llm.Serving.Speculative.BlockDraftSpeculator>(model.CreateMtpSpeculator(Slots, Drafts));
            Assert.True(speculator.UsesContextPass);
            speculator.UsesContextPass = usesContextPass;
            speculator.DeviceFeatures = deviceFeatures;
            var recorder = new RecordingSpeculator(speculator);
            var (outputs, _, alternatives) = await GenerateWithMetrics(model, decoder, recorder, prompts, SamplingOptions.Greedy, ct, topLogprobs: 2);
            if (deviceFeatures && vulkan && Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() == Cuda.CudaProvider.ProviderName)
            {
                Assert.True(speculator.DeviceFeatures, "the CUDA context pass fell back to the host path");
                Assert.True(speculator.DeviceFeatureRows > 0, $"{speculator.DeviceFeatureRows} rows copied on the device");
            }

            return (outputs, recorder.Proposals, alternatives);
        }

        var (expectedOutputs, expectedProposals, expectedAlternatives) = await Run(false, false);
        int compared = 0;
        foreach (bool deviceFeatures in new[] { true, false })
        {
            var (outputs, proposals, alternatives) = await Run(true, deviceFeatures);
            for (int i = 0; i < prompts.Length; i++)
            {
                // Both runs verify the same drafts in steps of the same shapes, so a difference is no near tie to tolerate: report the step.
                int diverged = Enumerable.Range(0, Math.Min(expectedOutputs[i].Length, outputs[i].Length)).FirstOrDefault(k => expectedOutputs[i][k] != outputs[i][k], -1);
                if (diverged >= 0)
                {
                    static string Top(Llm.Serving.TokenAlternative[] top) => string.Join(", ", top.Select(a => $"{a.Id} {a.Logprob:G6}"));
                    TestContext.Current.SendDiagnosticMessage(
                        $"prompt {i} diverged at step {diverged} (deviceFeatures {deviceFeatures}): without the context pass {Top(expectedAlternatives[i][diverged])}, with it {Top(alternatives[i][diverged])}");
                }
            }

            Assert.Equal(expectedOutputs, outputs);
            foreach (var (context, drafts) in expectedProposals)
            {
                var proposal = proposals.FirstOrDefault(p => p.Context.SequenceEqual(context));
                Assert.NotNull(proposal.Drafts);
                Assert.Equal(drafts, proposal.Drafts);
                compared++;
            }
        }

        TestContext.Current.SendDiagnosticMessage($"{drafterFile}: {compared} proposals compared");
        Assert.True(compared >= prompts.Length * 8, $"only {compared} proposals compared");
    }

    /// <summary>
    /// A released target and its DFlash drafter (opt-in: <c>SHARPLIGHT_TEST_DFLASH_TARGET</c> and <c>SHARPLIGHT_TEST_DFLASH_DRAFTER</c>, a GGUF
    /// file or an HF checkpoint folder, optionally <c>SHARPLIGHT_TEST_DFLASH_DRAFTS</c> (7), <c>SHARPLIGHT_TEST_DFLASH_TOKENS</c> (40) and <c>SHARPLIGHT_TEST_DFLASH_PROMPT</c> (raw text); on the GPU, CUDA with <c>SHARPLIGHT_TEST_PROVIDER=cuda</c>): greedy
    /// output of a raw text prompt with speculation equals the output without (up to a near tie the verification passes flip, #879), and the
    /// acceptance rate and mean acceptance length are reported (to compare with llama.cpp's <c>llama-speculative-simple</c> on the same prompt).
    /// Routed experts that do not fit the GPU go to a CPU fallback. Inkling-2-Mini (#193): the ggml-org IQ4_NL GGUF with
    /// incoai/Inkling-2-Mini-DFlash2; Mistral Small 4 119B (#923): bartowski's Q4_K_M with shanjiaz/dspark-mistral-small-119b.
    /// </summary>
    [Fact]
    public async Task DflashDrafter_RealCheckpoint_GreedyOutput_Matches_NonSpeculativeDecoding()
    {
        string? target = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_DFLASH_TARGET");
        string? drafter = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_DFLASH_DRAFTER");
        Assert.SkipUnless(target is not null && drafter is not null && File.Exists(target) && (File.Exists(drafter) || Directory.Exists(drafter)),
            "SHARPLIGHT_TEST_DFLASH_TARGET / SHARPLIGHT_TEST_DFLASH_DRAFTER not set");
        int drafts = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_DFLASH_DRAFTS"), out int d) ? d : 7;
        int tokens = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_DFLASH_TOKENS"), out int n) ? n : 40;
        using var device = OpenDevice(vulkan: true);
        // A CPU fallback takes the routed experts that do not fit the GPU (Mistral Small 4 119B Q4_K_M on a 32 GB card, #923).
        using var fallback = OpenDevice(vulkan: false);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = target,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 1024, MaxBatchTokens = 128, DeviceSampling = true,
            Fallback = new DeviceSlot { Device = fallback },
            // The plain run's decode steps split the CPU layers' experts with the GPU: at a share that follows the timing its logits move by up
            // to ~0.25 nats from run to run (#1411), so the comparison pins the share.
            Experts = { ReproducibleDecode = true },
            Auxiliary = { [AuxiliaryRoles.Draft] = drafter },
        }, cancellationToken: TestContext.Current.CancellationToken));
        string text = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_DFLASH_PROMPT")
            ?? "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and type hints.\n\n```python\n";
        int[] prompt = [.. model.Tokenizer.Encode(text, addSpecial: true, parseSpecial: false)];
        var ct = TestContext.Current.CancellationToken;
        // As Matches_NonSpeculativeDecoding: the plain run on a multi-sequence decoder, reporting each step's runner-up, since verification passes of
        // several rows round differently from single rows and may flip a near tie (#879; Mistral Small 4 Q4_K_M at step 63 of 256, #923).
        var plain = model.CreateBatchDecoder(1, null, null, null, null, 0, null, false, singleSlotSession: false);
        var (expected, _, alternatives) = await GenerateWithMetrics(model, plain, null, [prompt], SamplingOptions.Greedy, ct, topLogprobs: 2, maxTokens: tokens);
        var decoder = model.CreateBatchDecoder(1, maxLogitsRows: drafts + 1, draftTokens: drafts);
        var (actual, metrics, _) = await GenerateWithMetrics(model, decoder, model.CreateMtpSpeculator(1, drafts), [prompt], SamplingOptions.Greedy, ct,
            maxTokens: tokens);
        // Every verification step after the prompt's first token yields its accepted drafts plus one token of its own.
        long steps = actual[0].Length - 1 - metrics.AcceptedDraftTokens;
        TestContext.Current.SendDiagnosticMessage(
            $"dflash: {metrics.AcceptedDraftTokens} of {metrics.DraftTokens} drafts accepted ({metrics.DraftAcceptanceRate:P1}), {steps} verification steps, "
            + $"mean acceptance length {(actual[0].Length - 1) / (double)Math.Max(1, steps):F2}; prompt {string.Join(',', prompt)}; output {string.Join(',', actual[0])}");
        int diverged = Enumerable.Range(0, Math.Min(expected[0].Length, actual[0].Length)).FirstOrDefault(k => expected[0][k] != actual[0][k], -1);
        if (diverged >= 0 && alternatives[0][diverged] is [var top, var second])
        {
            TestContext.Current.SendDiagnosticMessage(
                $"dflash: diverged at step {diverged}: plain {top.Id} ({top.Logprob:G4}), runner-up {second.Id} ({second.Logprob:G4}), speculative {actual[0][diverged]}");
            // The same prefix scored by a fresh prompt pass (several rows, no rejected drafts in the caches): which run it sides with.
            var (rescored, _, rescoredAlternatives) = await GenerateWithMetrics(model, model.CreateBatchDecoder(1, null, null, null, null, 0, null, false,
                singleSlotSession: false), null, [[.. prompt, .. expected[0][..diverged]]], SamplingOptions.Greedy, ct, topLogprobs: 5, maxTokens: 1);
            TestContext.Current.SendDiagnosticMessage(
                $"dflash: a prompt pass over the shared prefix picks {rescored[0][0]} (top-5 {string.Join(", ", rescoredAlternatives[0][0].Select(a => $"{a.Id} {a.Logprob:G4}"))})");
            // The verification passes are prompt passes too: the speculative token must be the prompt pass's choice or near-tied with it, or the plain
            // run's own near-tied runner-up. (#923, #1411: the plain run alone is no reference, its single rows round differently.)
            var rescoredTop = rescoredAlternatives[0][0];
            bool promptPassAgrees = rescored[0][0] == actual[0][diverged]
                || rescoredTop.Any(a => a.Id == actual[0][diverged] && rescoredTop[0].Logprob - a.Logprob < RealCheckpointNearTie);
            if (promptPassAgrees || (top.Logprob - second.Logprob < GpuNearTie && actual[0][diverged] == second.Id))
            {
                // A near tie the speculative run resolved the other way: equal up to it, the rest continues another text.
                Assert.Equal(expected[0][..diverged], actual[0][..diverged]);
                expected[0] = actual[0];
            }
        }

        Assert.Equal(expected[0], actual[0]);
        Assert.True(metrics.AcceptedDraftTokens > 0, "no draft was accepted");
    }

    /// <summary>
    /// Log-probability margin to the best token of a prompt pass over a real quantized checkpoint below which a verification pass may pick another
    /// token. The CPU's int-dot products quantize activations to 8 bits and the GPU's quantized GEMMs likewise, each with a sum order of its own per
    /// row count, so passes of 1, a few and many rows move a margin by up to ~0.25 nats on Mistral Small 4 119B Q4_K_M (#1411, HTTPS prompt step
    /// 24: f32 activations give a top-2 margin of 0.250 in every pass shape; int-dot on the CPU 0.17 at one row, 0.12 in a verification pass and
    /// 0.37 in a prompt pass; with CUDA 0.20, 0.15 / 0.00 in verification passes of a few / 8 rows and 0.16 in a prompt pass).
    /// </summary>
    private const float RealCheckpointNearTie = 0.25f;

    /// <summary>
    /// The mistral4 drafter in Mistral's native form (#814, <c>tools/mk_tiny_dspark_mistral_format.py</c>: params.json + consolidated.safetensors
    /// with the weights of tiny-random-dspark-mistral4-f32.gguf), read by the HF importer; it shares that GGUF's reference.
    /// </summary>
    private const string MistralFormatDrafter = "tiny-random-dspark-mistral4-native";

    /// <summary>
    /// Inkling 2's DSpark drafter (#918, <c>tools/mk_tiny_inkling2_dspark.py</c>) on the tiny looped Inkling 2 target of hidden size 192: llama.cpp's
    /// <c>--dspark</c> GGUF with the target's GGUF, and through the HF importer as <c>&lt;target&gt;/mtp.safetensors</c> (vLLM's file) or bundled into the
    /// target's shards (EXL3 <c>sc_*</c> layout) with the HF target. Its reference holds llama.cpp b12774's own proposals
    /// (<c>tools/inkling2_dspark_reference.py</c>).
    /// </summary>
    /// <summary>
    /// The tiny DeepSeek-V4 / V4.1 DSpark drafters (#890) in deepseek-ai's form: the <c>mtp.N.*</c> stages bundled into a DeepSeek checkpoint, opened
    /// as <c>&lt;folder&gt;/mtp.safetensors</c> (<c>tools/mk_tiny_dspark_dsv4_hf.py</c> writes them from the dsv4 / dsv41 GGUFs, whose references they share).
    /// </summary>
    private const string DeepseekV4HfDrafter = "tiny-random-dspark-dsv4";

    private const string DeepseekV41HfDrafter = "tiny-random-dspark-dsv41";

    private const string Inkling2DsparkGgufDrafter = "tiny-random-inkling2-dspark-f32.gguf";

    private const string Inkling2DsparkMtpDrafter = "tiny-random-inkling2-dspark";

    private const string Inkling2DsparkBundledDrafter = "tiny-random-inkling2-dspark-bundled";

    /// <summary>Whether the drafter exists: a file, a folder, or the <c>mtp.safetensors</c> path of a drafter bundled into its target's shards.</summary>
    private static bool DrafterPresent(string drafter)
        => File.Exists(drafter) || Directory.Exists(drafter)
           || (Path.GetFileName(drafter) == "mtp.safetensors" && File.Exists(Path.Combine(Path.GetDirectoryName(drafter)!, "config.json")));

    private static (string Target, string Drafter, string Reference) DflashPaths(string drafterFile)
    {
        string models = Path.GetDirectoryName(Path.GetDirectoryName(ModelPath))!;
        string gguf = Path.Combine(models, "gguf");
        string inklingReference = Path.Combine(gguf, Inkling2DsparkGgufDrafter + ".reference.json");
        switch (drafterFile)
        {
            case Inkling2DsparkGgufDrafter:
                return (Path.Combine(gguf, "tiny-random-inkling2-wide-f32.gguf"), Path.Combine(gguf, drafterFile), inklingReference);
            case Inkling2DsparkMtpDrafter or Inkling2DsparkBundledDrafter:
                string folder = Path.Combine(models, "hf", drafterFile);
                return (folder, Path.Combine(folder, "mtp.safetensors"), inklingReference);
            case DeepseekV4HfDrafter or DeepseekV41HfDrafter:
                return (Path.Combine(gguf, "tiny-random-qwen3-dspark-target-f32.gguf"), Path.Combine(models, "hf", drafterFile, "mtp.safetensors"),
                    Path.Combine(gguf, drafterFile + "-f32.gguf.reference.json"));
        }

        string target = Path.Combine(gguf, drafterFile.Contains("dspark", StringComparison.Ordinal) ? "tiny-random-qwen3-dspark-target-f32.gguf" : "tiny-random-llama-eagle3-target-f32.gguf");
        return drafterFile == MistralFormatDrafter
            ? (target, Path.Combine(models, "hf", drafterFile), Path.Combine(gguf, "tiny-random-dspark-mistral4-f32.gguf.reference.json"))
            : (target, Path.Combine(gguf, drafterFile), Path.Combine(gguf, drafterFile + ".reference.json"));
    }
}
