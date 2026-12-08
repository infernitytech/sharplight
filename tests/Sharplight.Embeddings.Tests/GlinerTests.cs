using System.Text.Json;
using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// GLiNER zero-shot entity extraction (issue #771) against the <c>gliner</c> package (Fixtures/gliner-*.json from
/// Fixtures/make_gliner_reference.py): the prompt token ids and word rows, the span logits of every (start, width, type) and
/// <c>predict_entities</c>' entities at two thresholds, flat and nested. Models in <c>~/models/hf/gliner</c> (tiny random checkpoints with and
/// without LSTM / projection / <c>embed_ent_token</c>, urchade/gliner_small-v2.1, -medium, -large and gliner_multi-v2.1 with the tokenizers of
/// microsoft/deberta-v3-small / -base / -large / mdeberta-v3-base in the sibling folders named like those repositories); skipped when a
/// model is missing. Token-level models (#831: tiny-random-gliner-token, knowledgator/gliner-multitask-large-v0.5 and, #1017, -v1.0 (DeBERTa-v2-xlarge) with their own tokenizer files)
/// compare the start / end / inside logits of every word and type instead of span logits.
/// Bi-encoders (issue #832): tiny-random-gliner-bi (its label tokenizer in <c>labels_tokenizer</c>) and
/// knowledgator/gliner-bi-small-v1.0 (label encoder sentence-transformers/all-MiniLM-L6-v2 in the sibling folder <c>all-MiniLM-L6-v2</c>), with
/// the label encoder's tokens and the type embeddings checked too; issue #1018: knowledgator/gliner-bi-base-v1.0 and
/// gretelai/gretel-gliner-bi-base-v1.0, Ihor/gliner-biomed-bi-base-v1.0 (BAAI/bge-small-en-v1.5 in <c>bge-small-en-v1.5</c>) and
/// knowledgator/gliner-bi-large-v1.0 (BAAI/bge-base-en-v1.5 in <c>bge-base-en-v1.5</c>), each with its own tokenizer.json; issue #1167: ModernBERT /
/// Ettin text encoders (knowledgator/gliner-bi-edge-, -small-, -base-, -large-v2.0 with all-MiniLM-L6-v2 / all-MiniLM-L12-v2 / bge-small-en-v1.5 /
/// bge-base-en-v1.5, modern-gliner-bi-base- / -large-v1.0 with bge-small-en-v1.5 / bge-base-en-v1.5 as sibling folders).
/// </summary>
public class GlinerTests
{
    public static TheoryData<string, string> Models => new()
    {
        { "tiny-random-gliner", "cpu" }, { "tiny-random-gliner", "vulkan" }, { "tiny-random-gliner.slm", "cpu" },
        { "tiny-random-gliner-noent", "cpu" }, { "tiny-random-gliner-noent", "vulkan" },
        { "gliner_small-v2.1", "cpu" }, { "gliner_small-v2.1", "vulkan" },
        { "gliner_multi-v2.1", "cpu" }, { "gliner_multi-v2.1", "vulkan" },
        { "gliner_medium-v2.1", "cpu" }, { "gliner_medium-v2.1", "vulkan" },
        { "gliner_large-v2.1", "cpu" }, { "gliner_large-v2.1", "vulkan" },
        { "tiny-random-gliner-token", "cpu" }, { "tiny-random-gliner-token", "vulkan" }, { "tiny-random-gliner-token.slm", "cpu" },
        { "gliner-multitask-large-v0.5", "cpu" }, { "gliner-multitask-large-v0.5", "vulkan" },
        { "gliner-multitask-v1.0", "cpu" }, { "gliner-multitask-v1.0", "vulkan" },
        { "tiny-random-gliner-bi", "cpu" }, { "tiny-random-gliner-bi", "vulkan" }, { "tiny-random-gliner-bi.slm", "cpu" },
        { "gliner-bi-small-v1.0", "cpu" }, { "gliner-bi-small-v1.0", "vulkan" },
        { "gliner-bi-base-v1.0", "cpu" }, { "gliner-bi-base-v1.0", "vulkan" },
        { "gliner-bi-large-v1.0", "cpu" }, { "gliner-bi-large-v1.0", "vulkan" },
        { "gliner-biomed-bi-base-v1.0", "cpu" }, { "gliner-biomed-bi-base-v1.0", "vulkan" },
        { "gretel-gliner-bi-base-v1.0", "cpu" }, { "gretel-gliner-bi-base-v1.0", "vulkan" },
        { "gliner-bi-edge-v2.0", "cpu" }, { "gliner-bi-edge-v2.0", "vulkan" }, { "gliner-bi-edge-v2.0.slm", "cpu" },
        { "gliner-bi-small-v2.0", "cpu" }, { "gliner-bi-small-v2.0", "vulkan" },
        { "gliner-bi-base-v2.0", "cpu" }, { "gliner-bi-base-v2.0", "vulkan" },
        { "gliner-bi-large-v2.0", "cpu" }, { "gliner-bi-large-v2.0", "vulkan" },
        { "modern-gliner-bi-base-v1.0", "cpu" }, { "modern-gliner-bi-base-v1.0", "vulkan" },
        { "modern-gliner-bi-large-v1.0", "cpu" }, { "modern-gliner-bi-large-v1.0", "vulkan" },
    };

    public static TheoryData<string, string> BiEncoders => new()
    {
        { "tiny-random-gliner-bi", "cpu" }, { "tiny-random-gliner-bi", "vulkan" }, { "tiny-random-gliner-bi.slm", "cpu" },
        { "gliner-bi-small-v1.0", "cpu" }, { "gliner-bi-small-v1.0", "vulkan" },
        { "gliner-bi-base-v1.0", "cpu" }, { "gliner-bi-base-v1.0", "vulkan" },
        { "gliner-bi-large-v1.0", "cpu" }, { "gliner-bi-large-v1.0", "vulkan" },
        { "gliner-biomed-bi-base-v1.0", "cpu" }, { "gliner-biomed-bi-base-v1.0", "vulkan" },
        { "gretel-gliner-bi-base-v1.0", "cpu" }, { "gretel-gliner-bi-base-v1.0", "vulkan" },
        { "gliner-bi-edge-v2.0", "cpu" }, { "gliner-bi-edge-v2.0", "vulkan" }, { "gliner-bi-edge-v2.0.slm", "cpu" },
        { "gliner-bi-small-v2.0", "cpu" }, { "gliner-bi-small-v2.0", "vulkan" },
        { "gliner-bi-base-v2.0", "cpu" }, { "gliner-bi-base-v2.0", "vulkan" },
        { "gliner-bi-large-v2.0", "cpu" }, { "gliner-bi-large-v2.0", "vulkan" },
        { "modern-gliner-bi-base-v1.0", "cpu" }, { "modern-gliner-bi-base-v1.0", "vulkan" },
        { "modern-gliner-bi-large-v1.0", "cpu" }, { "modern-gliner-bi-large-v1.0", "vulkan" },
    };

    private static string Path(string model) => Env.Hf("gliner/" + (model.EndsWith(".slm", StringComparison.Ordinal) ? model[..^4] : model));

    private static EntityExtractorClient Load(string model, string device)
    {
        // The package keeps the GLiNER head and its settings.
        string? package = model.EndsWith(".slm", StringComparison.Ordinal) ? System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"sharplight-gliner-{model}") : null;
        return (EntityExtractorClient)LoadedModels.Get("gliner/" + model, Env.Device(device), () =>
        {
            if (package is not null && !File.Exists(package))
            {
                TestHost.Packages.Convert(Path(model[..^4]), package);
            }

            return TestHost.Load<IEntityExtractor>(package ?? Path(model), Env.Device(device), maxBatchTokens: 512);
        }, package).Client;
    }

    // The weights and the backbone / label encoder files the importer resolves next to them (sibling folders, the hub cache); a model whose
    // weights are present but whose backbone (e.g. microsoft/deberta-v3-base for gliner_medium-v2.1) is not skips (issue #1475).
    private static void RequireModel(string path)
    {
        Env.RequireModel(path);
        string? missing = Sharplight.Import.HuggingFace.GlinerImporter.MissingDependency(path);
        Assert.SkipWhen(missing is not null, missing ?? "");
    }

    // CPU: f32 throughout; GPUs: f16 GEMM inputs (logits relative to the largest).
    private static float Tolerance(string device) => device == "cpu" ? 2e-4f : 2e-2f;

    [Theory, MemberData(nameof(Models))]
    public void Prompt_tokens_and_span_logits_match_gliner(string model, string device)
    {
        RequireModel(Path(model));
        var reference = Env.Reference("gliner-" + model.Replace(".slm", "", StringComparison.Ordinal));
        var client = Load(model, device);
        if (reference.TryGetProperty("span_mode", out var mode) && mode.GetString() == "token_level")
        {
            TokenLogitsMatch(model, device, reference, client);
            return;
        }

        Assert.Equal(reference.GetProperty("max_width").GetInt32(), client.MaxEntityWords);
        double worst = 0;
        foreach (var c in reference.GetProperty("cases").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            var labels = c.GetProperty("labels").EnumerateArray().Select(l => l.GetString()!).ToList();
            var (tokens, wordRows, logits) = client.Logits(text, labels);
            Assert.Equal(Env.Ints(c.GetProperty("tokens")), tokens);
            Assert.Equal(Env.Ints(c.GetProperty("word_rows")), wordRows);
            var expected = c.GetProperty("logits").EnumerateArray().Select(start => start.EnumerateArray().Select(Env.Floats).ToList()).ToList();
            int words = wordRows.Length;
            float scale = Math.Max(1f, expected.SelectMany(s => s).SelectMany(t => t).Select(MathF.Abs).Max());
            int i = 0;
            for (int s = 0; s < words; s++)
            {
                for (int k = 0; k < client.MaxEntityWords && s + k < words; k++, i++)
                {
                    for (int t = 0; t < labels.Count; t++)
                    {
                        double error = Math.Abs(logits[i * labels.Count + t] - expected[s][k][t]) / scale;
                        worst = Math.Max(worst, error);
                        Assert.True(error <= Tolerance(device), $"{text}: span ({s}, {k}) type {labels[t]}: {logits[i * labels.Count + t]} vs {expected[s][k][t]}");
                    }
                }
            }

            Assert.Equal(i * labels.Count, logits.Length);
        }

        Env.Summary[$"gliner {model} {device} logits"] = $"{worst:E2}";
    }

    // Token-level models: logits [words, types, 3] (start, end, inside).
    private static void TokenLogitsMatch(string model, string device, System.Text.Json.JsonElement reference, EntityExtractorClient client)
    {
        Assert.True(client.TokenLevel);
        Assert.Equal(client.MaxWords, client.MaxEntityWords);
        double worst = 0;
        foreach (var c in reference.GetProperty("cases").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            var labels = c.GetProperty("labels").EnumerateArray().Select(l => l.GetString()!).ToList();
            var (tokens, wordRows, logits) = client.Logits(text, labels);
            Assert.Equal(Env.Ints(c.GetProperty("tokens")), tokens);
            Assert.Equal(Env.Ints(c.GetProperty("word_rows")), wordRows);
            var expected = c.GetProperty("logits").EnumerateArray().Select(w => w.EnumerateArray().Select(Env.Floats).ToList()).ToList();
            Assert.Equal(wordRows.Length, expected.Count);
            Assert.Equal(wordRows.Length * labels.Count * 3, logits.Length);
            float scale = Math.Max(1f, expected.SelectMany(w => w).SelectMany(t => t).Select(MathF.Abs).Max());
            for (int w = 0; w < wordRows.Length; w++)
            {
                for (int t = 0; t < labels.Count; t++)
                {
                    for (int k = 0; k < 3; k++)
                    {
                        float actual = logits[(w * labels.Count + t) * 3 + k];
                        double error = Math.Abs(actual - expected[w][t][k]) / scale;
                        worst = Math.Max(worst, error);
                        Assert.True(error <= Tolerance(device), $"{text}: word {w} type {labels[t]} [{k}]: {actual} vs {expected[w][t][k]}");
                    }
                }
            }
        }

        Env.Summary[$"gliner {model} {device} logits"] = $"{worst:E2}";
    }

    [Theory, MemberData(nameof(Models))]
    public async Task Entities_match_predict_entities(string model, string device)
    {
        RequireModel(Path(model));
        var reference = Env.Reference("gliner-" + model.Replace(".slm", "", StringComparison.Ordinal));
        var client = Load(model, device);
        bool tokenLevel = reference.TryGetProperty("span_mode", out var mode) && mode.GetString() == "token_level";
        foreach (var c in reference.GetProperty("cases").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            var labels = c.GetProperty("labels").EnumerateArray().Select(l => l.GetString()!).ToList();
            foreach (var setting in c.GetProperty("entities").EnumerateObject())
            {
                var parts = setting.Name.Split('/');
                var options = new EntityExtractionOptions { Threshold = float.Parse(parts[0], System.Globalization.CultureInfo.InvariantCulture), Flat = parts[1] == "flat" };
                var result = (await client.ExtractAsync([text], labels, options, TestContext.Current.CancellationToken))[0];
                var expected = setting.Value.EnumerateArray().ToList();
                string Describe(IEnumerable<string> e) => $"{setting.Name} '{text}': " + string.Join("; ", e);
                var actual = result.Entities.Select(e => $"{e.Label} [{e.Start}, {e.End}) {e.Text}").ToList();
                var wanted = expected.Select(e => $"{e.GetProperty("label").GetString()} [{e.GetProperty("start").GetInt32()}, {e.GetProperty("end").GetInt32()}) {e.GetProperty("text").GetString()}").ToList();
                if (device != "cpu" && !actual.SequenceEqual(wanted))
                {
                    // On a GPU a span whose score sits at the threshold may flip, and so may the type of a span whose types score alike (the tiny
                    // random models' types differ by ~1e-4 to 1e-3); everything else must agree.
                    var nearThreshold = expected.Where(e => Math.Abs(e.GetProperty("score").GetSingle() - options.Threshold) < 0.01f).Count();
                    Assert.True(nearThreshold > 0 || TypeTiesOnly(c, text, labels, expected, result.Entities, tokenLevel), Describe(actual) + " vs " + Describe(wanted));
                    continue;
                }

                Assert.True(actual.SequenceEqual(wanted), Describe(actual) + " vs " + Describe(wanted));
                for (int i = 0; i < expected.Count; i++)
                {
                    // GPUs: f16 GEMM inputs put the logits of a 12-layer mDeBERTa-v3-base 2-3e-3 (relative to the largest) off, ~2e-2 absolute,
                    // which is ~5e-3 in a score near 0.5 (gliner_multi-v2.1 on CUDA: 0.5440 vs 0.5494).
                    Assert.Equal(expected[i].GetProperty("score").GetSingle(), result.Entities[i].Score, device == "cpu" ? 1e-4f : 1e-2f);
                }
            }
        }
    }

    /// <summary>
    /// Whether <paramref name="actual"/> has the reference's spans and differs only in types whose reference span scores lie within 5e-3 of each
    /// other (token-level references: the minimum of the start, end and inside probabilities from the recorded [words, types, 3] logits; span
    /// references: the sigmoid of the recorded [start word, width - 1, type] logit).
    /// </summary>
    private static bool TypeTiesOnly(JsonElement c, string text, List<string> labels, List<JsonElement> expected, IReadOnlyList<TextEntity> actual, bool tokenLevel)
    {
        if (!c.TryGetProperty("logits", out var logits) || actual.Count != expected.Count)
        {
            return false;
        }

        var words = EntityExtractorClient.SplitWords(text);
        if (logits.GetArrayLength() != words.Count)
        {
            return false;
        }

        static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));
        float SpanScore(int start, int end, int type)
        {
            int first = words.FindIndex(w => w.Start == start), last = words.FindIndex(w => w.End == end);
            if (first < 0 || last < first)
            {
                return float.NaN;
            }

            if (!tokenLevel)
            {
                return last - first < logits[first].GetArrayLength() ? Sigmoid(logits[first][last - first][type].GetSingle()) : float.NaN;
            }

            float L(int w, int kind) => Sigmoid(logits[w][type][kind].GetSingle());
            float score = MathF.Min(L(first, 0), L(last, 1));
            for (int w = first; w <= last; w++)
            {
                score = MathF.Min(score, L(w, 2));
            }

            return score;
        }

        for (int i = 0; i < expected.Count; i++)
        {
            var e = expected[i];
            var a = actual[i];
            if (a.Start != e.GetProperty("start").GetInt32() || a.End != e.GetProperty("end").GetInt32())
            {
                return false;
            }

            string label = e.GetProperty("label").GetString()!;
            if (a.Label != label
                && !(Math.Abs(SpanScore(a.Start, a.End, labels.IndexOf(a.Label)) - SpanScore(a.Start, a.End, labels.IndexOf(label))) < 5e-3f))
            {
                return false;
            }
        }

        return true;
    }

    [Theory, MemberData(nameof(BiEncoders))]
    public void Bi_encoder_label_tokens_and_type_embeddings_match_gliner(string model, string device)
    {
        RequireModel(Path(model));
        var reference = Env.Reference("gliner-" + model.Replace(".slm", "", StringComparison.Ordinal));
        var client = Load(model, device);
        Assert.True(((IEntityExtractor)client).PrecomputesEntityTypes);
        double worst = 0;
        foreach (var c in reference.GetProperty("cases").EnumerateArray())
        {
            var labels = c.GetProperty("labels").EnumerateArray().Select(l => l.GetString()!).ToList();
            var expectedTokens = c.GetProperty("label_tokens").EnumerateArray().Select(Env.Ints).ToList();
            for (int i = 0; i < labels.Count; i++)
            {
                Assert.Equal(expectedTokens[i], client.LabelTokens(labels[i]));
            }

            var expected = c.GetProperty("label_embeddings").EnumerateArray().Select(Env.Floats).ToList();
            var actual = client.TypeEmbeddings(labels);
            int width = expected[0].Length;
            Assert.Equal(labels.Count * width, actual.Length);
            float scale = Math.Max(1f, expected.SelectMany(e => e).Select(MathF.Abs).Max());
            for (int i = 0; i < labels.Count; i++)
            {
                for (int d = 0; d < width; d++)
                {
                    double error = Math.Abs(actual[i * width + d] - expected[i][d]) / scale;
                    worst = Math.Max(worst, error);
                    Assert.True(error <= Tolerance(device), $"{labels[i]}[{d}]: {actual[i * width + d]} vs {expected[i][d]}");
                }
            }
        }

        Env.Summary[$"gliner {model} {device} type embeddings"] = $"{worst:E2}";
    }

    [Fact]
    public async Task Prepared_entity_types_give_the_same_entities()
    {
        RequireModel(Path("tiny-random-gliner-bi"));
        IEntityExtractor client = Load("tiny-random-gliner-bi", "cpu");
        var ct = TestContext.Current.CancellationToken;
        string[] types = ["person", "organization", "location", "date"];
        var prepared = await client.PrepareEntityTypesAsync(types, ct);
        Assert.True(prepared.HasEmbeddings);
        Assert.Equal(types, prepared.Names);
        string[] texts = ["Apple Inc. hired Tim Cook as CEO in 2011; the company is based in Cupertino, California.", "no entities here at all"];
        var options = new EntityExtractionOptions { Threshold = 0.3f, Flat = false };
        var named = await client.ExtractAsync(texts, types, options, ct);
        var cached = await client.ExtractAsync(texts, prepared, options, ct);
        for (int i = 0; i < texts.Length; i++)
        {
            Assert.Equal(named[i].Entities, cached[i].Entities);
        }

        // Batched with other types (the embedding of a type does not depend on its neighbours) and in another order.
        ((EntityExtractorClient)client).ClearTypeCache();
        var batched = ((EntityExtractorClient)client).TypeEmbeddings(["city", "date", "person", "money"]);
        int width = prepared.Width;
        Assert.Equal(prepared.Embeddings!.AsSpan(3 * width, width).ToArray(), batched.AsSpan(width, width).ToArray(), new ToleranceComparer(1e-5f));
        Assert.Equal(prepared.Embeddings!.AsSpan(0, width).ToArray(), batched.AsSpan(2 * width, width).ToArray(), new ToleranceComparer(1e-5f));

        // Uni-encoder models prepare names only.
        if (File.Exists(System.IO.Path.Combine(Path("tiny-random-gliner"), "gliner_config.json")))
        {
            IEntityExtractor uni = Load("tiny-random-gliner", "cpu");
            Assert.False(uni.PrecomputesEntityTypes);
            var names = await uni.PrepareEntityTypesAsync(types, ct);
            Assert.False(names.HasEmbeddings);
            Assert.Equal((await uni.ExtractAsync(texts, types, options, ct))[0].Entities, (await uni.ExtractAsync(texts, names, options, ct))[0].Entities);
        }
    }

    private sealed class ToleranceComparer(float tolerance) : IEqualityComparer<float>
    {
        public bool Equals(float x, float y) => Math.Abs(x - y) <= tolerance * Math.Max(1f, Math.Abs(y));

        public int GetHashCode(float obj) => 0;
    }

    /// <summary>
    /// The head holds MaxSequencesPerPass short windows of 64 words where its widest activation stays within 128 MB (#1859): gliner_small
    /// (D = 512: 8 KB per span) 512 groups of 32 spans, so 64 texts of ~20 words (5-7 groups each) share one pass; the tiny models 64 short
    /// windows (64 x 8 span groups at max_width 4, 64 x 2 word groups); the token-level scorer of gliner-multitask-large-v0.5 ([words, 64 types,
    /// 2048] f32, 512 KB per word) keeps one full window (508 words).
    /// </summary>
    [Theory]
    [InlineData("gliner_small-v2.1", 512)]
    [InlineData("tiny-random-gliner", 512)]
    [InlineData("tiny-random-gliner-token", 128)]
    [InlineData("gliner-multitask-large-v0.5", 16)]
    public void Head_holds_short_windows_within_its_budget(string model, int groups)
    {
        RequireModel(Path(model));
        Assert.Equal(groups, Load(model, "cpu").HeadGroupCount);
    }

    public static TheoryData<string, string> BatchModels => new()
    {
        { "tiny-random-gliner", "cpu" }, { "tiny-random-gliner", "vulkan" }, { "tiny-random-gliner-noent", "cpu" },
        { "gliner_small-v2.1", "cpu" }, { "gliner_small-v2.1", "vulkan" },
        { "tiny-random-gliner-token", "cpu" }, { "tiny-random-gliner-token", "vulkan" },
        { "tiny-random-gliner-bi", "cpu" }, { "tiny-random-gliner-bi", "vulkan" },
        { "gliner-bi-edge-v2.0", "cpu" }, { "gliner-bi-edge-v2.0", "vulkan" },
    };

    /// <summary>
    /// Several texts (and the word windows of a long one) share the passes of the extraction graph (#1015): every text's entities and scores are
    /// those of the text extracted alone (CPU: equal to 1e-5; GPUs: f16 GEMMs over other row counts, so spans within 0.01 of the threshold
    /// may flip; the tiny random models' near-tied types may swap).
    /// </summary>
    [Theory, MemberData(nameof(BatchModels))]
    public async Task Batched_texts_give_the_entities_of_one_by_one(string model, string device)
    {
        RequireModel(Path(model));
        var client = Load(model, device);
        var ct = TestContext.Current.CancellationToken;
        string[] types = ["person", "organization", "location", "date", "city"];
        string[] texts =
        [
            "Apple Inc. hired Tim Cook as CEO in 2011; the company is based in Cupertino, California.",
            "",
            "no entities here at all",
            string.Concat(Enumerable.Repeat("Cristiano Ronaldo was born in Funchal, Portugal, and played for Manchester United. ", 30)),
            "Angela Merkel met Emmanuel Macron in Berlin on 3 May 2019.",
            "?!",
            .. Enumerable.Range(0, 40).Select(i => $"Report {i}: Marie Curie worked in Paris for the University of Paris in {1900 + i}."),
        ];
        var options = new EntityExtractionOptions { Threshold = 0.3f, Flat = false };
        var batched = await client.ExtractAsync(texts, types, options, ct);
        for (int i = 0; i < texts.Length; i++)
        {
            var alone = (await client.ExtractAsync([texts[i]], types, options, ct))[0];
            Assert.Equal(alone.TokenCount, batched[i].TokenCount);
            var expected = alone.Entities.Where(e => device == "cpu" || Math.Abs(e.Score - options.Threshold) > 0.01f).ToList();
            var actual = batched[i].Entities.Where(e => device == "cpu" || Math.Abs(e.Score - options.Threshold) > 0.01f).ToList();
            Assert.Equal(expected.Select(e => (e.Start, e.End)), actual.Select(e => (e.Start, e.End)));
            for (int k = 0; k < expected.Count; k++)
            {
                Assert.Equal(expected[k].Score, actual[k].Score, device == "cpu" ? 1e-5f : 1e-2f);
                // The tiny random models' types score alike (~1e-4 apart), so the type of a span may flip between two of them.
                Assert.True(expected[k].Label == actual[k].Label || model.StartsWith("tiny-random", StringComparison.Ordinal),
                    $"'{texts[i]}' [{expected[k].Start}, {expected[k].End}): {expected[k].Label} alone, {actual[k].Label} batched");
            }
        }
    }

    [Fact]
    public async Task Long_texts_are_read_in_word_windows()
    {
        RequireModel(Path("gliner_small-v2.1"));
        var client = Load("gliner_small-v2.1", "cpu");
        const string Sentence = "Cristiano Ronaldo was born in Funchal, Portugal, and played for Manchester United. ";
        string text = string.Concat(Enumerable.Repeat(Sentence, 60));   // 900 words: three windows of at most 384
        var result = (await client.ExtractAsync([text], ["person", "city", "country", "organization"], cancellationToken: TestContext.Current.CancellationToken))[0];
        Assert.True(result.TokenCount > 3 * 300, $"{result.TokenCount} tokens");
        int previous = -1;
        foreach (var entity in result.Entities)
        {
            Assert.Equal(text[entity.Start..entity.End], entity.Text);
            Assert.True(entity.Start >= previous, "entities in text order");
            previous = entity.End;
        }

        // Every sentence's country is found, whichever window it is in.
        Assert.True(result.Entities.Count(e => e.Label == "country" && e.Text == "Portugal") >= 58, string.Join("; ", result.Entities.Select(e => $"{e.Label} {e.Text}")));
    }

    [Fact]
    public async Task Precision_variants_beside_the_checkpoint_are_not_read_as_shards()
    {
        // Hub snapshots of knowledgator/gliner-multitask-* hold pytorch_model.bin, model.bf16.safetensors and model.fp16.safetensors, each the
        // whole model: the importer reads one of them (model.safetensors, else pytorch_model.bin, else a variant) instead of merging them.
        RequireModel(Path("tiny-random-gliner-token"));
        string dir = Directory.CreateTempSubdirectory("sharplight-gliner-variants-").FullName;
        try
        {
            foreach (string file in Directory.EnumerateFiles(Path("tiny-random-gliner-token")))
            {
                File.Copy(file, System.IO.Path.Combine(dir, System.IO.Path.GetFileName(file)));
            }

            // The variants repeat a tensor of the checkpoint (with a wrong shape: reading one of them would fail the import).
            WriteSafetensors(System.IO.Path.Combine(dir, "model.bf16.safetensors"), "rnn.lstm.bias_hh_l0");
            WriteSafetensors(System.IO.Path.Combine(dir, "model.fp16.safetensors"), "rnn.lstm.bias_hh_l0");
            var importer = new Sharplight.Import.HuggingFace.GlinerImporter();
            Assert.True(importer.CanOpen(dir));
            string[] labels = ["person", "date", "location"];
            const string Text = "Cristiano Ronaldo was born in Funchal.";
            var h = TestHost.Load<IEntityExtractor>(dir, Env.Device("cpu"), maxBatchTokens: 512);
            try
            {
                var options = new EntityExtractionOptions { Threshold = 0.5f };
                var expected = (await Load("tiny-random-gliner-token", "cpu").ExtractAsync([Text], labels, options, TestContext.Current.CancellationToken))[0];
                var actual = (await h.Client.ExtractAsync([Text], labels, options, TestContext.Current.CancellationToken))[0];
                Assert.Equal(expected.Entities.Select(e => (e.Label, e.Start, e.End, e.Score)), actual.Entities.Select(e => (e.Label, e.Start, e.End, e.Score)));
            }
            finally
            {
                h.Model.Dispose();
            }

            // Without pytorch_model.bin a variant alone is the checkpoint; without any weights the folder is no GLiNER model.
            File.Delete(System.IO.Path.Combine(dir, "pytorch_model.bin"));
            Assert.True(importer.CanOpen(dir));
            File.Delete(System.IO.Path.Combine(dir, "model.bf16.safetensors"));
            File.Delete(System.IO.Path.Combine(dir, "model.fp16.safetensors"));
            Assert.False(importer.CanOpen(dir));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void WriteSafetensors(string path, string tensor)
    {
        byte[] header = System.Text.Encoding.UTF8.GetBytes($"{{\"{tensor}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}}}");
        using var stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((long)header.Length));
        stream.Write(header);
        stream.Write(new byte[4]);
    }

    [Fact]
    public void Words_split_like_gliner()
    {
        var text = "Berlin-based start-up foo_bar raised $3.5 million (2024)… naïve ½ 😀ok";
        var words = EntityExtractorClient.SplitWords(text).Select(w => text[w.Start..w.End]).ToList();
        // Python: re.findall(r"\w+(?:[-_]\w+)*|\S", text)
        Assert.Equal(["Berlin-based", "start-up", "foo_bar", "raised", "$", "3", ".", "5", "million", "(", "2024", ")", "…", "naïve", "½", "😀", "ok"], words);
    }

    [Fact]
    public void Gpu_type_ties_are_accepted_for_span_models()
    {
        // #1027: Vulkan on an RTX 4090 labels the tiny random span model's "Portugal." (words 15-16) location where the reference says date;
        // the three types score 0.77313 / 0.77321 / 0.77320 there, so the GPU branch must accept it, but not a moved span.
        var reference = Env.Reference("gliner-tiny-random-gliner");
        var c = reference.GetProperty("cases").EnumerateArray().First(c => c.GetProperty("text").GetString()!.Contains("Portugal", StringComparison.Ordinal));
        string text = c.GetProperty("text").GetString()!;
        var labels = c.GetProperty("labels").EnumerateArray().Select(l => l.GetString()!).ToList();
        var expected = c.GetProperty("entities").GetProperty("0.5/flat").EnumerateArray().ToList();
        List<TextEntity> Actual(Func<int, TextEntity, TextEntity> change) => expected.Select((e, i) => change(i, new TextEntity(e.GetProperty("label").GetString()!,
            e.GetProperty("score").GetSingle(), e.GetProperty("text").GetString()!, e.GetProperty("start").GetInt32(), e.GetProperty("end").GetInt32()))).ToList();
        int portugal = expected.FindIndex(e => e.GetProperty("text").GetString() == "Portugal.");
        Assert.Equal("date", expected[portugal].GetProperty("label").GetString());

        Assert.True(TypeTiesOnly(c, text, labels, expected, Actual((i, e) => i == portugal ? e with { Label = "location" } : e), tokenLevel: false));
        Assert.False(TypeTiesOnly(c, text, labels, expected, Actual((i, e) => i == portugal ? e with { End = e.End - 1 } : e), tokenLevel: false));
    }

    [Fact]
    public void Greedy_decoding_keeps_the_best_spans_without_overlap()
    {
        // 3 words, widths up to 2, 2 types: spans (0,0) (0,1) (1,1) (1,2) (2,2).
        float[] scores =
        [
            0.9f, 0.1f,   // (0,0)
            0.95f, 0.6f,  // (0,1)
            0.7f, 0.8f,   // (1,1)
            0.2f, 0.3f,   // (1,2)
            0.55f, 0.1f,  // (2,2)
        ];
        var flat = EntityExtractorClient.Decode(scores, 3, 2, 2, new EntityExtractionOptions());
        Assert.Equal([(0, 1, 0), (2, 2, 0)], flat.Select(s => (s.Start, s.End, s.Type)));
        var nested = EntityExtractorClient.Decode(scores, 3, 2, 2, new EntityExtractionOptions { Flat = false });
        Assert.Equal([(0, 1, 0), (0, 0, 0), (1, 1, 1), (2, 2, 0)], nested.Select(s => (s.Start, s.End, s.Type)));
        var multi = EntityExtractorClient.Decode(scores, 3, 2, 2, new EntityExtractionOptions { Flat = false, MultiLabel = true });
        Assert.Contains((0, 1, 1), multi.Select(s => (s.Start, s.End, s.Type)));
    }

    [Fact]
    public void Token_decoding_pairs_starts_and_ends_of_one_type()
    {
        // 4 words, 2 types; [word, type, (start, end, inside)].
        float[] scores =
        [
            0.9f, 0.2f, 0.9f,   0.1f, 0.1f, 0.1f,   // word 0: type 0 starts
            0.1f, 0.8f, 0.7f,   0.6f, 0.7f, 0.9f,   // word 1: type 0 ends; type 1 is a word of its own
            0.1f, 0.1f, 0.4f,   0.1f, 0.1f, 0.1f,   // word 2: nothing
            0.6f, 0.9f, 0.5f,   0.1f, 0.1f, 0.1f,   // word 3: type 0 one word (inside exactly at the threshold counts)
        ];
        var flat = EntityExtractorClient.DecodeTokens(scores, 4, 2, new EntityExtractionOptions());
        // (0, 1, 0) scores min(0.9, 0.8, 0.9, 0.7) = 0.7, (1, 1, 1) 0.6 overlaps it, (0, 3, 0) has inside 0.4 at word 2, (3, 3, 0) 0.5.
        Assert.Equal([(0, 1, 0, 0.7f), (3, 3, 0, 0.5f)], flat.Select(s => (s.Start, s.End, s.Type, s.Score)));
        var nested = EntityExtractorClient.DecodeTokens(scores, 4, 2, new EntityExtractionOptions { Flat = false });
        Assert.Equal([(0, 1, 0), (1, 1, 1), (3, 3, 0)], nested.Select(s => (s.Start, s.End, s.Type)));
    }

    [Fact]
    public void Model_kind_and_graph()
    {
        string path = Path("tiny-random-gliner");
        RequireModel(path);
        var client = Load("tiny-random-gliner", "cpu");
        var taskModel = (TaskModel)client.GetService(typeof(TaskModel))!;
        Assert.True(taskModel.Definition.Graphs.ContainsKey(WellKnown.ExtractEntitiesGraph));
        Assert.Equal(ModelKinds.EntityExtraction, client.Metadata.Kind);
        Assert.Equal(4, client.MaxEntityWords);
    }
}
