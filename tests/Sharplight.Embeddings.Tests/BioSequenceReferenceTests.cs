using Sharplight.Bio;
using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// ESM-2, ESM-1b and ESM-1v protein language models through <see cref="IBioSequenceModel"/> against transformers' EsmForMaskedLM, and ESM C against the
/// esm package's EsmcForMaskedLM (Fixtures/esm*.json / ESMC-*.json from Fixtures/make_bio_reference.py, float32 on the CPU): identical token ids, mean residue embeddings (cosine), masked-LM log-probabilities of a
/// sequence with mask tokens (ESM's token dropout rescales its embeddings) and without, masked / wild-type marginal variant scores and, where the
/// fixture has them, EsmModel.predict_contacts' contact maps. Some models also run from a converted <c>.slm</c> package. ESM-2 classifier
/// fine-tunes (EsmForSequenceClassification / EsmForTokenClassification) run through <see cref="ITextClassifier"/> / <see cref="ITokenClassifier"/>.
/// The Caduceus DNA models (#1830; Fixtures/caduceus-*.json from Fixtures/make_caduceus_reference.py, the authors' remote code on mamba-ssm's PyTorch
/// reference kernels) take the same checks: their sequences have no special token in front and [SEP] at the end. ESM3-open (#1852; the esm package's
/// .pth in ~/models/hf/esm3-sm-open-v1, sequence track only) runs against the package's ESM3 with its default tracks. Skipped when a model is missing.
/// </summary>
public class BioSequenceReferenceTests
{
    public static TheoryData<string, string, string> Models => new()
    {
        { "esm2_t6_8M_UR50D", "hf", "cpu" }, { "esm2_t6_8M_UR50D", "hf", "vulkan" }, { "esm2_t6_8M_UR50D", "slm", "cpu" },
        { "esm2_t12_35M_UR50D", "hf", "cpu" }, { "esm2_t12_35M_UR50D", "hf", "vulkan" },
        { "esm2_t30_150M_UR50D", "hf", "cpu" }, { "esm2_t30_150M_UR50D", "hf", "vulkan" }, { "esm2_t30_150M_UR50D", "slm", "cpu" },
        { "esm2_t33_650M_UR50D", "hf", "cpu" }, { "esm2_t33_650M_UR50D", "hf", "vulkan" },
        { "esm1b_t33_650M_UR50S", "hf", "cpu" }, { "esm1b_t33_650M_UR50S", "hf", "vulkan" }, { "esm1b_t33_650M_UR50S", "slm", "cpu" },
        { "esm1v_t33_650M_UR90S_1", "hf", "cpu" }, { "esm1v_t33_650M_UR90S_1", "hf", "vulkan" },
        { "ESMC-300M", "hf", "cpu" }, { "ESMC-300M", "hf", "vulkan" }, { "ESMC-300M", "slm", "cpu" },
        { "ESMC-600M", "hf", "cpu" }, { "ESMC-600M", "hf", "vulkan" },
        { "esm3-sm-open-v1", "pth", "cpu" }, { "esm3-sm-open-v1", "pth", "vulkan" }, { "esm3-sm-open-v1", "slm", "cpu" },
        { "caduceus-ps_seqlen-131k_d_model-256_n_layer-16", "hf", "cpu" }, { "caduceus-ps_seqlen-131k_d_model-256_n_layer-16", "hf", "vulkan" },
        { "caduceus-ps_seqlen-131k_d_model-256_n_layer-16", "slm", "cpu" },
        { "caduceus-ph_seqlen-131k_d_model-256_n_layer-16", "hf", "cpu" }, { "caduceus-ph_seqlen-131k_d_model-256_n_layer-16", "hf", "vulkan" },
    };

    public static TheoryData<string, string> Classifiers => new()
    {
        { "esm2_t12_35M_UR50D-finetuned-localization", "cpu" }, { "esm2_t12_35M_UR50D-finetuned-localization", "vulkan" },
        { "esm2_t12_35M_UR50D-finetuned-secondary-structure", "cpu" }, { "esm2_t12_35M_UR50D-finetuned-secondary-structure", "vulkan" },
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
        Assert.Equal(TokenizerVocabulary(reference), esm.Vocabulary);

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

        // Variant scores.
        string wildType = reference.GetProperty("unmasked").GetString()!;
        var variants = reference.GetProperty("variants").EnumerateArray().Select(v => v.GetString()!).ToList();
        double scoreError = 0;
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

        // Contact maps (fixtures made since #1828).
        double contactError = 0;
        if (reference.TryGetProperty("contacts", out var contacts))
        {
            Assert.True(esm.PredictsContacts);
            var contactSequences = reference.GetProperty("contact_sequences").EnumerateArray().Select(s => s.GetString()!).ToList();
            for (int s = 0; s < contactSequences.Count; s++)
            {
                var expected = contacts[s].EnumerateArray().Select(Env.Floats).ToList();
                using var map = await esm.PredictContactsAsync(contactSequences[s], ct);
                Assert.Equal(expected.Count, map.Length);
                for (int i = 0; i < map.Length; i++)
                {
                    for (int j = 0; j < map.Length; j++)
                    {
                        contactError = Math.Max(contactError, Math.Abs(map[i, j] - expected[i][j]));
                    }
                }
            }
        }

        Env.Summary[$"bio {model} {format} {device}"] = $"minCos={minCos:F6} maskedErr={maskedError:E2} unmaskedErr={unmaskedError:E2} scoreErr={scoreError:E2} contactErr={contactError:F5}";
        Assert.True(minCos > 0.9999, $"min embedding cosine {minCos:F6}");
        // Float32 on the CPU: 1e-4 (35M) to 2.4e-3 (150M) nats, spread over all positions (accumulation order over up to 33 layers).
        double tolerance = device == "cpu" ? 5e-3 : 3e-2;
        Assert.True(maskedError < tolerance, $"max masked log-probability error {maskedError:F5}");
        Assert.True(unmaskedError < tolerance, $"max log-probability error {unmaskedError:F5}");
        Assert.True(scoreError < 2 * tolerance, $"max variant score error {scoreError:F5}");
        Assert.True(contactError < (device == "cpu" ? 2e-3 : 2e-2), $"max contact probability error {contactError:F5}");
    }

    [Theory, MemberData(nameof(Classifiers))]
    public async Task ClassifiersMatchTransformers(string model, string device)
    {
        Env.Init();
        Env.RequireModel(Env.Hf(model));
        _ = Env.Device(device);
        var reference = Env.Reference(model);
        var ct = TestContext.Current.CancellationToken;
        var sequences = reference.GetProperty("sequences").EnumerateArray().Select(s => s.GetString()!).ToList();
        var tokens = reference.GetProperty("tokens").EnumerateArray().Select(Env.Ints).ToList();
        var labels = reference.GetProperty("labels").EnumerateArray().Select(l => l.GetString()!).ToList();
        var logits = reference.GetProperty("logits");
        double maxErr = 0;
        double scale = 0;
        if (reference.GetProperty("architecture").GetString()!.EndsWith("ForSequenceClassification", StringComparison.Ordinal))
        {
            var classifier = LoadClient<ITextClassifier>(model, device);
            Assert.Equal(labels, classifier.Labels);
            var results = await classifier.ClassifyAsync(sequences, new TextClassificationOptions { TopK = labels.Count, Scoring = ClassifierScoring.Softmax }, ct);
            for (int s = 0; s < sequences.Count; s++)
            {
                Assert.Equal(tokens[s].Length, results[s].TokenCount);
                var row = Env.Floats(logits[s]);
                double max = row.Max();
                double sum = row.Sum(x => Math.Exp(x - max));
                foreach (var prediction in results[s].Predictions)
                {
                    double expected = Math.Exp(row[labels.IndexOf(prediction.Label)] - max) / sum;
                    maxErr = Math.Max(maxErr, Math.Abs(prediction.Score - expected));
                }
            }

            scale = 1;
        }
        else
        {
            var classifier = LoadClient<ITokenClassifier>(model, device);
            Assert.Equal(labels, classifier.Labels);
            var tokenizer = (ITokenizer)classifier.GetService(typeof(ITokenizer))!;
            var task = (TaskModel)classifier.GetService(typeof(TaskModel))!;
            using var runner = TextEmbedderClient.Compile(task, WellKnown.TokenClassifyGraph, WellKnown.LogitsOutput);
            var outputs = runner.Run([.. tokens.Select(t => new PackedSequence(t))]);
            for (int s = 0; s < sequences.Count; s++)
            {
                Assert.Equal(tokens[s][1..^1], tokenizer.Encode(sequences[s], addSpecial: false, parseSpecial: false));
                var rows = logits[s].EnumerateArray().Select(Env.Floats).ToList();
                for (int r = 0; r < rows.Count; r++)
                {
                    for (int c = 0; c < labels.Count; c++)
                    {
                        maxErr = Math.Max(maxErr, Math.Abs(outputs[s][r * labels.Count + c] - rows[r][c]));
                        scale = Math.Max(scale, Math.Abs(rows[r][c]));
                    }
                }
            }

            // The client frames the residues like the tokenizer (<cls> ... <eos>) and labels every residue.
            var results = await classifier.ClassifyAsync(sequences, new TokenClassificationOptions { IgnoreLabels = [] }, ct);
            for (int s = 0; s < sequences.Count; s++)
            {
                Assert.Equal(tokens[s].Length, results[s].TokenCount);
                Assert.NotEmpty(results[s].Entities);
            }
        }

        Env.Summary[$"bio classifier {model} {device}"] = $"max err {maxErr:E2} (scale {scale:F2})";
        // Float32 on the CPU: 1.1e-6 on the localization probabilities, 2.2e-3 on secondary-structure logits of scale 3.3 (12 layers; the
        // masked-LM log-probabilities of the same trunk differ by up to 1.5e-4).
        Assert.True(maxErr <= (device == "cpu" ? 1e-3 : 2e-2) * Math.Max(1, scale), $"max error {maxErr:E2} (scale {scale:F2})");
    }

    private static T LoadClient<T>(string model, string device)
        where T : class, ITaskClient
        => LoadedModels.Get($"bio/{model}/{typeof(T).Name}", Env.Device(device),
            () => TestHost.Load<T>(Env.Hf(model), Env.Device(device), maxBatchTokens: 2048)).Client;

    [Fact]
    public async Task ContactsNeedAContactHead()
    {
        Env.Init();
        Env.RequireModel(Env.Hf("esm2_t6_8M_UR50D"));
        var esm = Load("esm2_t6_8M_UR50D", "hf", "cpu");
        var ct = TestContext.Current.CancellationToken;
        Assert.True(esm.PredictsContacts);
        using var map = await esm.PredictContactsAsync("MKTAYIAKQRQISFVKSHFSRQ", ct);
        Assert.Equal(22, map.Length);
        for (int i = 0; i < map.Length; i++)
        {
            for (int j = 0; j < map.Length; j++)
            {
                Assert.InRange(map[i, j], 0f, 1f);
                Assert.Equal(map[i, j], map[j, i], 5);
            }
        }

        await Assert.ThrowsAsync<ArgumentException>(() => esm.PredictContactsAsync(new string('A', esm.MaxSequenceLength), ct));
    }

    private static async Task<double> MaxLogProbError(IBioSequenceModel esm, System.Text.Json.JsonElement reference, string key, CancellationToken ct)
    {
        var expected = reference.GetProperty(key + "_log_probs").EnumerateArray().Select(Env.Floats).ToList();
        using var prediction = await esm.PredictAsync(reference.GetProperty(key).GetString()!, ct);
        Assert.Equal(Residues(reference, Env.Ints(reference.GetProperty(key + "_tokens"))), prediction.TokenIds);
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

    // The residue tokens of a fixture's token ids: ESM frames them with <cls> ... <eos>, Caduceus only appends [SEP].
    // The reference's vocabulary without the "<i>" placeholders some fixtures (Caduceus) list for head rows past the tokenizer's tokens:
    // Vocabulary holds only the tokenizer's tokens (the padded rows still count in the log-softmax).
    private static List<string> TokenizerVocabulary(System.Text.Json.JsonElement reference)
    {
        var vocabulary = reference.GetProperty("vocabulary").EnumerateArray().Select(v => v.GetString()!).ToList();
        while (vocabulary.Count > 0 && vocabulary[^1] == $"<{vocabulary.Count - 1}>")
        {
            vocabulary.RemoveAt(vocabulary.Count - 1);
        }

        return vocabulary;
    }

    private static int[] Residues(System.Text.Json.JsonElement reference, int[] tokens)
    {
        int before = reference.TryGetProperty("special_tokens_before", out var b) ? b.GetInt32() : 1;
        int after = reference.TryGetProperty("special_tokens_after", out var a) ? a.GetInt32() : 1;
        return tokens[before..^after];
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
