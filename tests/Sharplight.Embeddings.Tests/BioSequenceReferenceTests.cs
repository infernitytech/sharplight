using Sharplight.Bio;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// ESM-2 protein language models through <see cref="IBioSequenceModel"/> against transformers' EsmForMaskedLM (Fixtures/esm2_*.json from
/// Fixtures/make_bio_reference.py, float32 on the CPU): identical token ids, mean residue embeddings (cosine), masked-LM log-probabilities of a
/// sequence with mask tokens (ESM's token dropout rescales its embeddings) and without, and masked / wild-type marginal variant scores. Each model
/// also runs from a converted <c>.slm</c> package. DNA language models (Nucleotide Transformer v2, DNABERT-2, DNABERT 6-mer; Fixtures from
/// Fixtures/make_dna_reference.py with their own remote code) are checked the same way without variant scores (k-mer / BPE tokens), their
/// log-probabilities as the 32 most likely entries of every row. Skipped when a model is missing.
/// </summary>
public class BioSequenceReferenceTests
{
    public static TheoryData<string, string, string> Models => new()
    {
        { "esm2_t6_8M_UR50D", "hf", "cpu" }, { "esm2_t6_8M_UR50D", "hf", "vulkan" }, { "esm2_t6_8M_UR50D", "slm", "cpu" },
        { "esm2_t12_35M_UR50D", "hf", "cpu" }, { "esm2_t12_35M_UR50D", "hf", "vulkan" },
        { "esm2_t30_150M_UR50D", "hf", "cpu" }, { "esm2_t30_150M_UR50D", "hf", "vulkan" }, { "esm2_t30_150M_UR50D", "slm", "cpu" },
        { "esm2_t33_650M_UR50D", "hf", "cpu" }, { "esm2_t33_650M_UR50D", "hf", "vulkan" },
        { "nucleotide-transformer-v2-50m-multi-species", "hf", "cpu" }, { "nucleotide-transformer-v2-50m-multi-species", "hf", "vulkan" },
        { "nucleotide-transformer-v2-50m-multi-species", "slm", "cpu" },
        { "DNABERT-2-117M", "hf", "cpu" }, { "DNABERT-2-117M", "hf", "vulkan" }, { "DNABERT-2-117M", "slm", "cpu" },
        { "DNA_bert_6", "hf", "cpu" }, { "DNA_bert_6", "hf", "vulkan" },
    };

    private static IBioSequenceModel Load(string model, string format, string device)
    {
        string? package = format == "slm" ? Path.Combine(Path.GetTempPath(), $"sharplight-bio-{model}.slm") : null;
        return LoadedModels.Get($"bio/{model}/{format}", Env.Device(device), () =>
        {
            if (package is not null && !File.Exists(package))
            {
                TestHost.Packages.Convert(Env.Hf(model), package);
            }

            return TestHost.Load<IBioSequenceModel>(package ?? Env.Hf(model), Env.Device(device), maxBatchTokens: 2048);
        }, package).Client;
    }

    [Theory, MemberData(nameof(Models))]
    public async Task MatchesTransformers(string model, string format, string device)
    {
        Env.Init();
        Env.RequireModel(Env.Hf(model));
        _ = Env.Device(device);
        var reference = Env.Reference(model);
        var esm = Load(model, format, device);
        var ct = TestContext.Current.CancellationToken;
        Assert.Equal(reference.GetProperty("vocabulary").EnumerateArray().Select(v => v.GetString()!), esm.Vocabulary);

        // Embeddings: the residue tokens and their mean hidden state.
        var sequences = reference.GetProperty("sequences").EnumerateArray().Select(s => s.GetString()!).ToList();
        var tokens = reference.GetProperty("tokens").EnumerateArray().Select(Env.Ints).ToList();
        var embeddings = reference.GetProperty("embeddings").EnumerateArray().Select(Env.Floats).ToList();
        using var embedded = await esm.EmbedAsync(sequences, new BioSequenceEmbeddingOptions { IncludeResidues = true }, ct);
        double minCos = 1;
        for (int i = 0; i < sequences.Count; i++)
        {
            var e = embedded.Embeddings[i];
            Assert.Equal(Residues(reference, tokens[i]), e.TokenIds);
            Assert.Equal(e.TokenIds.Count * e.Dimensions, e.Residues.Length);
            minCos = Math.Min(minCos, Env.Cosine(e.Vector.Span, embeddings[i]));
        }

        // Log-probabilities with and without mask tokens.
        double maskedError = await MaxLogProbError(esm, reference, "masked", ct);
        double unmaskedError = await MaxLogProbError(esm, reference, "unmasked", ct);

        Assert.Equal(reference.TryGetProperty("kmer", out _) ? "dna" : "protein", esm.Alphabet);   // the DNA fixtures carry "kmer"

        // Variant scores (protein models: one token per residue).
        double scoreError = 0;
        if (!reference.TryGetProperty("variants", out var variantList))
        {
            Env.Summary[$"bio {model} {format} {device}"] = $"minCos={minCos:F6} maskedErr={maskedError:F5} unmaskedErr={unmaskedError:F5}";
            Assert.True(minCos > 0.9999, $"min embedding cosine {minCos:F6}");
            Assert.True(maskedError < (device == "cpu" ? 5e-3 : 3e-2), $"max masked log-probability error {maskedError:F5}");
            Assert.True(unmaskedError < (device == "cpu" ? 5e-3 : 3e-2), $"max log-probability error {unmaskedError:F5}");
            return;
        }

        string wildType = reference.GetProperty("unmasked").GetString()!;
        var variants = variantList.EnumerateArray().Select(v => v.GetString()!).ToList();
        foreach (var (method, key) in new[] { (BioVariantScoring.MaskedMarginal, "masked_marginal"), (BioVariantScoring.WildTypeMarginal, "wild_type_marginal") })
        {
            var expected = Env.Floats(reference.GetProperty(key));
            var scores = await esm.ScoreVariantsAsync(wildType, variants, new BioVariantScoringOptions { Method = method }, ct);
            for (int i = 0; i < variants.Count; i++)
            {
                Assert.Equal(variants[i], scores[i].Variant);
                scoreError = Math.Max(scoreError, Math.Abs(scores[i].Score - expected[i]));
            }
        }

        Env.Summary[$"bio {model} {format} {device}"] = $"minCos={minCos:F6} maskedErr={maskedError:F5} unmaskedErr={unmaskedError:F5} scoreErr={scoreError:F5}";
        Assert.True(minCos > 0.9999, $"min embedding cosine {minCos:F6}");
        // Float32 on the CPU: 1e-4 (35M) to 2.4e-3 (150M) nats, spread over all positions (accumulation order over up to 33 layers).
        double tolerance = device == "cpu" ? 5e-3 : 3e-2;
        Assert.True(maskedError < tolerance, $"max masked log-probability error {maskedError:F5}");
        Assert.True(unmaskedError < tolerance, $"max log-probability error {unmaskedError:F5}");
        Assert.True(scoreError < 2 * tolerance, $"max variant score error {scoreError:F5}");
    }

    // The residue tokens of a reference tokenization: without the classifier token in front and the end token (ESM-2's <eos>, BERT's [SEP];
    // the Nucleotide Transformer writes none).
    private static int[] Residues(System.Text.Json.JsonElement reference, int[] tokens)
    {
        string last = reference.GetProperty("vocabulary")[tokens[^1]].GetString()!;
        return last is "<eos>" or "[SEP]" ? tokens[1..^1] : tokens[1..];
    }

    private static async Task<double> MaxLogProbError(IBioSequenceModel esm, System.Text.Json.JsonElement reference, string key, CancellationToken ct)
    {
        using var prediction = await esm.PredictAsync(reference.GetProperty(key).GetString()!, ct);
        Assert.Equal(Residues(reference, Env.Ints(reference.GetProperty(key + "_tokens"))), prediction.TokenIds);
        if (reference.TryGetProperty(key + "_top_log_probs", out var top))
        {
            // DNA fixtures: per row the 32 most likely [id, log-probability] pairs, the most likely first.
            Assert.Equal(top.GetArrayLength(), prediction.Length);
            double topError = 0;
            int p = 0;
            foreach (var row in top.EnumerateArray())
            {
                var predicted = prediction.Position(p++);
                foreach (var entry in row.EnumerateArray())
                {
                    topError = Math.Max(topError, Math.Abs(predicted[entry[0].GetInt32()] - entry[1].GetDouble()));
                }
            }

            return topError;
        }

        var expected = reference.GetProperty(key + "_log_probs").EnumerateArray().Select(Env.Floats).ToList();
        Assert.Equal(expected.Count, prediction.Length);
        double error = 0;
        for (int p = 0; p < prediction.Length; p++)
        {
            var row = prediction.Position(p);
            for (int v = 0; v < row.Length; v++)
            {
                // Rows of the special tokens the model never predicts sit near -20 and are noisy; compare what carries probability.
                if (expected[p][v] > -12)
                {
                    error = Math.Max(error, Math.Abs(row[v] - expected[p][v]));
                }
            }
        }

        return error;
    }

    [Fact]
    public async Task RejectsVariantsThatDoNotMatchTheSequence()
    {
        Env.Init();
        Env.RequireModel(Env.Hf("esm2_t6_8M_UR50D"));
        var esm = Load("esm2_t6_8M_UR50D", "hf", "cpu");
        var ct = TestContext.Current.CancellationToken;
        await Assert.ThrowsAsync<ArgumentException>(() => esm.ScoreVariantsAsync("MKTAYIAK", ["A2R"], cancellationToken: ct));
        await Assert.ThrowsAsync<ArgumentException>(() => esm.ScoreVariantsAsync("MKTAYIAK", ["K20R"], cancellationToken: ct));
        await Assert.ThrowsAsync<FormatException>(() => esm.ScoreVariantsAsync("MKTAYIAK", ["2R"], cancellationToken: ct));
        using var prediction = await esm.PredictAsync("MKTAYIAK" + esm.MaskToken + "QR", ct);
        Assert.Equal(11, prediction.Length);
        Assert.Equal(11, prediction.MostLikelySequence().Length);
    }
}
