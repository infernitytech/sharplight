using System.Text.Json;
using Sharplight.Bio;
using Sharplight.Tests;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// DNA language models through <see cref="IBioSequenceModel"/> against their own modeling code (Fixtures/&lt;model&gt;.json from
/// Fixtures/make_dna_reference.py, float32 on the CPU): the Nucleotide Transformer v2 (ESM with a SwiGLU MLP and 6-mer tokens) and v1 (plain HF
/// esm: absolute positions, GELU MLP, token dropout; against transformers' EsmForMaskedLM), DNABERT-2
/// (MosaicBERT: ALiBi, GeGLU, BPE) and DNABERT (BERT over overlapping 6-mers, which the client writes from the plain sequence). Checks identical
/// token ids, the alphabet, mean residue-token embeddings (cosine) and the masked-LM log-probabilities of a sequence with mask tokens and without
/// (the fixtures keep every row's 32 most likely entries; the vocabularies have 4,096+). No variant scores: these tokens are k-mers or BPE pieces,
/// which <see cref="IBioSequenceModel.ScoreVariantsAsync"/> rejects. Skipped when a model is missing.
/// </summary>
public class DnaSequenceReferenceTests
{
    public static TheoryData<string, string, string> Models => new()
    {
        { "nucleotide-transformer-v2-50m-multi-species", "hf", "cpu" }, { "nucleotide-transformer-v2-50m-multi-species", "hf", "vulkan" },
        { "nucleotide-transformer-v2-50m-multi-species", "slm", "cpu" },
        { "nucleotide-transformer-v2-100m-multi-species", "hf", "cpu" },
        { "nucleotide-transformer-v2-250m-multi-species", "hf", "cpu" },
        { "nucleotide-transformer-v2-500m-multi-species", "hf", "cpu" },
        { "nucleotide-transformer-500m-human-ref", "hf", "cpu" }, { "nucleotide-transformer-500m-human-ref", "slm", "cpu" },
        { "nucleotide-transformer-500m-1000g", "hf", "cpu" },
        { "nucleotide-transformer-2.5b-1000g", "hf", "cpu" },
        { "nucleotide-transformer-2.5b-multi-species", "hf", "cpu" },
        { "DNABERT-2-117M", "hf", "cpu" }, { "DNABERT-2-117M", "hf", "vulkan" }, { "DNABERT-2-117M", "slm", "cpu" },
        { "DNA_bert_6", "hf", "cpu" }, { "DNA_bert_6", "hf", "vulkan" },
    };

    private static IBioSequenceModel Load(string model, string format, string device)
    {
        string? package = format == "slm" ? Path.Combine(Path.GetTempPath(), $"sharplight-dna-{model}.slm") : null;
        return LoadedModels.Get($"dna/{model}/{format}", Env.Device(device), () =>
        {
            if (package is not null && !File.Exists(package))
            {
                TestHost.Packages.Convert(Env.Hf(model), package);
            }

            // The 2.5B models need ~9.5 GiB on the CPU: skip where the host (or the nightly's MemoryMax) has less.
            return HostMemoryFit.OrSkip(() => TestHost.Load<IBioSequenceModel>(package ?? Env.Hf(model), Env.Device(device), maxBatchTokens: 2048),
                Env.Device(device).Device, model);
        }, package).Client;
    }

    [Theory, MemberData(nameof(Models))]
    public async Task MatchesReference(string model, string format, string device)
    {
        Env.Init();
        Env.RequireModel(Env.Hf(model));
        _ = Env.Device(device);
        var reference = Env.Reference(model);
        var dna = Load(model, format, device);
        var ct = TestContext.Current.CancellationToken;
        Assert.Equal("dna", dna.Alphabet);
        Assert.Equal(reference.GetProperty("vocabulary").EnumerateArray().Select(v => v.GetString()!), dna.Vocabulary);

        // Embeddings of the plain sequences (DNABERT: written as overlapping k-mers by the client).
        var sequences = reference.GetProperty("sequences").EnumerateArray().Select(s => s.GetString()!).ToList();
        var tokens = reference.GetProperty("tokens").EnumerateArray().Select(Env.Ints).ToList();
        var embeddings = reference.GetProperty("embeddings").EnumerateArray().Select(Env.Floats).ToList();
        using var embedded = await dna.EmbedAsync(sequences, new BioSequenceEmbeddingOptions { IncludeResidues = true }, ct);
        double minCos = 1;
        for (int i = 0; i < sequences.Count; i++)
        {
            var e = embedded.Embeddings[i];
            Assert.Equal(Residues(reference, tokens[i]), e.TokenIds);
            Assert.Equal(e.TokenIds.Count * e.Dimensions, e.Residues.Length);
            minCos = Math.Min(minCos, Env.Cosine(e.Vector.Span, embeddings[i]));
        }

        double maskedError = await MaxLogProbError(dna, reference, "masked", ct);
        double unmaskedError = await MaxLogProbError(dna, reference, "unmasked", ct);
        Env.Summary[$"dna {model} {format} {device}"] = $"minCos={minCos:F6} maskedErr={maskedError:F5} unmaskedErr={unmaskedError:F5}";
        Assert.True(minCos > 0.9999, $"min embedding cosine {minCos:F6}");
        // Float32 on the CPU: <= 1e-4 nats (2.5b-1000g 2.5e-4; 2.5b-multi-species 1.4e-3, its logits carry a common offset of ~500).
        // The RTX 4090 (Vulkan, f16 activations) gives 0.011-0.025 over these 4,096-entry rows.
        double tolerance = device == "cpu" ? 2e-3 : 5e-2;
        Assert.True(maskedError < tolerance, $"max masked log-probability error {maskedError:F5}");
        Assert.True(unmaskedError < tolerance, $"max log-probability error {unmaskedError:F5}");
    }

    // The residue tokens of a reference tokenization: without the classifier token in front and the end token (BERT's [SEP]; the Nucleotide
    // Transformer writes none).
    private static int[] Residues(JsonElement reference, int[] tokens)
        => reference.GetProperty("vocabulary")[tokens[^1]].GetString() is "<eos>" or "[SEP]" ? tokens[1..^1] : tokens[1..];

    private static async Task<double> MaxLogProbError(IBioSequenceModel dna, JsonElement reference, string key, CancellationToken ct)
    {
        using var prediction = await dna.PredictAsync(reference.GetProperty(key).GetString()!, ct);
        Assert.Equal(Residues(reference, Env.Ints(reference.GetProperty(key + "_tokens"))), prediction.TokenIds);
        var top = reference.GetProperty(key + "_top_log_probs");
        Assert.Equal(top.GetArrayLength(), prediction.Length);
        double error = 0;
        int p = 0;
        foreach (var row in top.EnumerateArray())
        {
            // Per row the 32 most likely [id, log-probability] pairs, the most likely first.
            var predicted = prediction.Position(p++);
            foreach (var entry in row.EnumerateArray())
            {
                error = Math.Max(error, Math.Abs(predicted[entry[0].GetInt32()] - entry[1].GetDouble()));
            }
        }

        return error;
    }

    [Fact]
    public async Task RejectsVariantScoringOfKmerTokens()
    {
        Env.Init();
        Env.RequireModel(Env.Hf("nucleotide-transformer-v2-50m-multi-species"));
        var dna = Load("nucleotide-transformer-v2-50m-multi-species", "hf", "cpu");
        var ct = TestContext.Current.CancellationToken;
        await Assert.ThrowsAsync<ArgumentException>(() => dna.ScoreVariantsAsync("ACGTACGTTAGC", ["A1G"], cancellationToken: ct));
        using var prediction = await dna.PredictAsync("ACGTAC" + dna.MaskToken + "GTTAGC", ct);
        Assert.Equal(3, prediction.Length);
        Assert.Equal("ACGTAC", prediction.MostLikelySequence()[..6]);
    }
}
