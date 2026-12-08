using Sharplight.Bio;
using Sharplight.Llm;
using Sharplight.Tasks;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Evo 1 / StripedHyena (#1849) against the remote code (Fixtures/evo-&lt;model&gt;.json from Fixtures/make_evo_reference.py, float32 on the CPU, the
/// long convolution by FFT): as a causal <see cref="IBioSequenceModel"/> (sequence log-likelihoods, log-likelihood-ratio variant scores) and as a
/// language model (the prompt's last logits from one prefill, every next-token log-probability from token-by-token decoding — the modal recurrence
/// against the remote code's FFT convolution — and the greedy continuation). tiny-random-evo is a random 4-block StripedHyena (3 Hyena blocks, one
/// attention block with linear rope scaling, artifact <c>models/tiny-random-evo-issue-1849.tar.gz</c>). Evo 2 / StripedHyena 2 (#1850) against
/// vortex (Fixtures/make_evo2_reference.py, float32 on the CPU, the FP8 input projections in float32): tiny-random-evo2 is a random 6-block model
/// with every block kind (HCS, HCM with a 128-tap filter, HCL, attention with linear rope scaling and bf16 rotary frequencies; vortex's .pt layout
/// with Transformer Engine extra state, artifact <c>models/tiny-random-evo2-issue-1850.tar.gz</c>), evo2_1b_base the published 1B
/// (arcinstitute/evo2_1b_base), evo2_7b the 7B with 1M context (linear rope scaling 128), evo2_40b the 40B
/// (#1886; 82 GB of bf16 weights, its two published parts concatenated into evo2_40b.pt). The chunked cases (#1866) load with fewer rows per
/// pass than the fixture sequences have tokens and a 512-token context, so every sequence runs in chunks that continue the states. Skipped when a model is missing.
/// </summary>
public class EvoReferenceTests
{
    public static TheoryData<string, string, string, int> Models => new()
    {
        { "tiny-random-evo", "hf", "cpu", 0 }, { "tiny-random-evo", "hf", "vulkan", 0 }, { "tiny-random-evo", "slm", "cpu", 0 },
        { "evo-1-131k-base", "hf", "cpu", 0 }, { "evo-1-131k-base", "hf", "vulkan", 0 }, { "tiny-random-evo", "hf", "cpu", Chunk },
        { "tiny-random-evo", "hf", "vulkan", Chunk },
        { "tiny-random-evo2", "hf", "cpu", 0 }, { "tiny-random-evo2", "slm", "cpu", 0 }, { "tiny-random-evo2", "hf", "cpu", Chunk },
        { "evo2_1b_base", "hf", "cpu", 0 }, { "evo2_7b", "hf", "cpu", 0 }, { "evo2_40b", "hf", "cpu", 0 },
    };

    // Rows per pass of the chunked cases: fewer than every fixture sequence's tokens (21, 78, 110), not a divisor of them.
    private const int Chunk = 16;

    public static TheoryData<string, string> LanguageModels => new()
    {
        { "tiny-random-evo", "cpu" }, { "tiny-random-evo", "vulkan" }, { "evo-1-131k-base", "cpu" }, { "evo-1-131k-base", "vulkan" },
        { "tiny-random-evo2", "cpu" }, { "evo2_1b_base", "cpu" }, { "evo2_7b", "cpu" }, { "evo2_40b", "cpu" },
    };

    private static IBioSequenceModel Load(string model, string format, string device, int chunk = 0)
    {
        string? package = format == "slm" ? Path.Combine(Path.GetTempPath(), $"sharplight-evo-{model}.slm") : null;
        return LoadedModels.Get($"evo/{model}/{format}" + (chunk > 0 ? $"/chunk{chunk}" : ""), Env.Device(device), () =>
        {
            if (package is not null && !File.Exists(package))
            {
                TestHost.Packages.Convert(Env.Hf(model), package);
            }

            return chunk > 0
                ? TestHost.Load<IBioSequenceModel>(package ?? Env.Hf(model), Env.Device(device), maxBatchTokens: chunk, contextLength: 512)
                : TestHost.Load<IBioSequenceModel>(package ?? Env.Hf(model), Env.Device(device), maxBatchTokens: 512);
        }, package).Client;
    }

    [Theory, MemberData(nameof(Models))]
    public async Task ScoresLikeTheRemoteCode(string model, string format, string device, int chunk)
    {
        Env.Init();
        Env.RequireModel(Env.Hf(model));
        _ = Env.Device(device);
        var reference = Env.Reference("evo-" + model);
        var evo = Load(model, format, device, chunk);
        var ct = TestContext.Current.CancellationToken;
        if (chunk > 0)
        {
            Assert.Equal(512, evo.MaxSequenceLength);
            await Assert.ThrowsAsync<ArgumentException>(() => evo.ScoreSequencesAsync([new string('A', 513)], ct));
        }

        Assert.True(evo.IsCausal);
        Assert.Equal("dna", evo.Alphabet);
        Assert.Equal(512, evo.Vocabulary.Count);
        Assert.Equal("", evo.MaskToken);
        await Assert.ThrowsAsync<NotSupportedException>(() => evo.PredictAsync("ACGT", ct));
        await Assert.ThrowsAsync<NotSupportedException>(() => evo.ScoreVariantsAsync("ACGT", ["A1G"], new BioVariantScoringOptions { Method = BioVariantScoring.MaskedMarginal }, ct));

        // Sequence log-likelihoods: the sum of every next-token log-probability.
        var sequences = reference.GetProperty("sequences").EnumerateArray().ToList();
        var texts = sequences.Select(s => s.GetProperty("text").GetString()!).ToList();
        var likelihoods = await evo.ScoreSequencesAsync(texts, ct);
        double worst = 0;
        for (int i = 0; i < sequences.Count; i++)
        {
            var expected = Env.Floats(sequences[i].GetProperty("token_log_probs"));
            Assert.Equal(expected.Length, likelihoods[i].ScoredTokens);
            worst = Math.Max(worst, Math.Abs(expected.Sum(x => (double)x) - likelihoods[i].LogLikelihood) / expected.Length);
        }

        using (var embedded = await evo.EmbedAsync([texts[1]], new BioSequenceEmbeddingOptions { IncludeResidues = true }, ct))
        {
            Assert.Equal(Env.Ints(sequences[1].GetProperty("ids")), embedded.Embeddings[0].TokenIds);
            Assert.Equal(texts[1].Length * evo.EmbeddingLength, embedded.Embeddings[0].Residues.Length);
        }

        if (chunk > 0)
        {
            // Embeddings of a sequence longer than a chunk: the same as from one pass (the residue rows of every chunk, their mean).
            var onePass = Load(model, format, device);
            using var chunked = await evo.EmbedAsync([texts[2]], new BioSequenceEmbeddingOptions { IncludeResidues = true }, ct);
            using var whole = await onePass.EmbedAsync([texts[2]], new BioSequenceEmbeddingOptions { IncludeResidues = true }, ct);
            double scale = Math.Max(1e-6, MaxAbs(whole.Embeddings[0].Residues.Span));
            double embedWorst = Math.Max(MaxDiff(whole.Embeddings[0].Residues.ToArray(), chunked.Embeddings[0].Residues.ToArray()),
                MaxDiff(whole.Embeddings[0].Vector.ToArray(), chunked.Embeddings[0].Vector.ToArray())) / scale;
            Assert.True(embedWorst < (device == "cpu" ? 1e-4 : 1e-2), $"chunked embeddings: max |diff| {embedWorst:G3} of the scale");
        }

        // Variant scores: log-likelihood of the mutant sequence minus the wild type's.
        var variants = reference.GetProperty("variants");
        double wildType = variants.GetProperty("wild_type_sum_log_prob").GetDouble();
        var items = variants.GetProperty("items").EnumerateArray().ToList();
        var scores = await evo.ScoreVariantsAsync(variants.GetProperty("wild_type").GetString()!, [.. items.Select(v => v.GetProperty("variant").GetString()!)], null, ct);
        double variantWorst = 0;
        for (int i = 0; i < items.Count; i++)
        {
            Assert.Equal(items[i].GetProperty("variant").GetString(), scores[i].Variant);
            variantWorst = Math.Max(variantWorst, Math.Abs(items[i].GetProperty("sum_log_prob").GetDouble() - wildType - scores[i].Score));
        }

        Env.Summary[$"evo {model} {format} {device}" + (chunk > 0 ? $" chunk{chunk}" : "")] = $"logLikelihoodErrPerToken={worst:G3} variantErr={variantWorst:G3}";
        double tolerance = device == "cpu" ? 1e-3 : 2e-2;
        Assert.True(worst < tolerance, $"max log-likelihood error per token {worst:G3}");
        Assert.True(variantWorst < tolerance * 100, $"max variant score error {variantWorst:G3}");
    }

    [Theory, MemberData(nameof(LanguageModels))]
    public void GeneratesLikeTheRemoteCode(string model, string device)
    {
        Env.Init();
        Env.RequireModel(Env.Hf(model));
        var slot = Env.Device(device);
        var reference = Env.Reference("evo-" + model);
        using var llm = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = Env.Hf(model), Devices = [slot], ContextLength = 512, MaxBatchTokens = 128, DeviceSampling = false,
        }, TestContext.Current.CancellationToken));
        var first = reference.GetProperty("sequences")[0];
        int[] ids = Env.Ints(first.GetProperty("ids"));
        Assert.Equal(ids, llm.Tokenizer.Encode(first.GetProperty("text").GetString()!, addSpecial: true, parseSpecial: false));

        // One prefill: the last row's logits.
        float[] last;
        using (var session = llm.CreateSession())
        {
            last = session.Process(ids);
        }

        double scale = Env.Floats(first.GetProperty("last_logits")).Max(Math.Abs);
        double prefillError = MaxDiff(Env.Floats(first.GetProperty("last_logits")), last) / scale;

        // Token by token (the recurrent decode path): every next-token log-probability.
        var expected = Env.Floats(first.GetProperty("token_log_probs"));
        double decodeError = 0;
        using (var session = llm.CreateSession())
        {
            for (int t = 0; t + 1 < ids.Length; t++)
            {
                var logits = session.Process([ids[t]]);
                double logProb = logits[ids[t + 1]] - LogSumExp(logits);
                decodeError = Math.Max(decodeError, Math.Abs(logProb - expected[t]) / Math.Max(1, Math.Abs(expected[t])));
            }
        }

        // Greedy continuation of the prompt, teacher-forced with the remote code's tokens; the argmax is compared where its top two logits are
        // more than 0.05 apart (closer ones are too close to call in float32).
        var generation = reference.GetProperty("generation");
        int[] prompt = Env.Ints(generation.GetProperty("prompt_ids"));
        int[] greedy = Env.Ints(generation.GetProperty("greedy_ids"));
        float[] margins = Env.Floats(generation.GetProperty("greedy_margins"));
        int compared = 0;
        using (var session = llm.CreateSession())
        {
            var logits = session.Process(prompt);
            for (int i = 0; i < greedy.Length; i++)
            {
                if (margins[i] > 0.05)
                {
                    int next = Array.IndexOf(logits, logits.Max());
                    Assert.True(greedy[i] == next, $"greedy step {i}: {next}, remote code {greedy[i]}");
                    compared++;
                }

                logits = session.Process([greedy[i]]);
            }
        }

        Env.Summary[$"evo-lm {model} {device}"] = $"prefillErr={prefillError:G3} decodeErr={decodeError:G3} greedySteps={compared}";
        double tolerance = device == "cpu" ? 1e-4 : 1e-2;
        Assert.True(prefillError < tolerance, $"prefill logits: max |diff| {prefillError:G3} of the logit scale");
        Assert.True(decodeError < tolerance * 10, $"decode: max relative log-probability error {decodeError:G3}");
        Assert.True(compared > 0);
    }

    private static double MaxDiff(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        return expected.Zip(actual, (e, a) => (double)Math.Abs(e - a)).Max();
    }

    private static double MaxAbs(ReadOnlySpan<float> values)
    {
        double max = 0;
        foreach (float x in values)
        {
            max = Math.Max(max, Math.Abs(x));
        }

        return max;
    }

    private static double LogSumExp(float[] logits)
    {
        double max = logits.Max();
        return max + Math.Log(logits.Sum(x => Math.Exp(x - max)));
    }
}
