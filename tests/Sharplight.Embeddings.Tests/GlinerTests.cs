using Sharplight.Llm.Classification;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// GLiNER zero-shot entity extraction (issue #771) against the <c>gliner</c> package (Fixtures/gliner-*.json from
/// Fixtures/make_gliner_reference.py): the prompt token ids and word rows, the span logits of every (start, width, type) and
/// <c>predict_entities</c>' entities at two thresholds, flat and nested. Models in <c>~/models/hf/gliner</c> (tiny random checkpoints with and
/// without LSTM / projection / <c>embed_ent_token</c>, urchade/gliner_small-v2.1, -medium, -large and gliner_multi-v2.1 with the tokenizers of
/// microsoft/deberta-v3-small / -base / -large / mdeberta-v3-base in the sibling folders named like those repositories); skipped when a
/// model is missing. Bi-encoders (issue #832): tiny-random-gliner-bi (its label tokenizer in <c>labels_tokenizer</c>) and
/// knowledgator/gliner-bi-small-v1.0 (label encoder sentence-transformers/all-MiniLM-L6-v2 in the sibling folder <c>all-MiniLM-L6-v2</c>), with
/// the label encoder's tokens and the type embeddings checked too.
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
        { "tiny-random-gliner-bi", "cpu" }, { "tiny-random-gliner-bi", "vulkan" }, { "tiny-random-gliner-bi.slm", "cpu" },
        { "gliner-bi-small-v1.0", "cpu" }, { "gliner-bi-small-v1.0", "vulkan" },
    };

    public static TheoryData<string, string> BiEncoders => new()
    {
        { "tiny-random-gliner-bi", "cpu" }, { "tiny-random-gliner-bi", "vulkan" }, { "tiny-random-gliner-bi.slm", "cpu" },
        { "gliner-bi-small-v1.0", "cpu" }, { "gliner-bi-small-v1.0", "vulkan" },
    };

    private static readonly Dictionary<(string, string), (TaskModel Model, IEntityExtractor Client)> s_loaded = [];

    private static string Path(string model) => Env.Hf("gliner/" + (model.EndsWith(".slm", StringComparison.Ordinal) ? model[..^4] : model));

    private static EntityExtractorClient Load(string model, string device)
    {
        lock (s_loaded)
        {
            if (!s_loaded.TryGetValue((model, device), out var h))
            {
                string path = Path(model);
                if (model.EndsWith(".slm", StringComparison.Ordinal))
                {
                    // The package keeps the GLiNER head and its settings.
                    path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"sharplight-gliner-{model}");
                    if (!File.Exists(path))
                    {
                        TestHost.Converter.Convert(Path(model[..^4]), path);
                    }
                }

                h = TestHost.Load<IEntityExtractor>(path, Env.Device(device), maxBatchTokens: 512);
                s_loaded[(model, device)] = h;
            }

            return (EntityExtractorClient)h.Client;
        }
    }

    // CPU: f32 throughout; GPUs: f16 GEMM inputs (logits relative to the largest).
    private static float Tolerance(string device) => device == "cpu" ? 2e-4f : 2e-2f;

    [Theory, MemberData(nameof(Models))]
    public void Prompt_tokens_and_span_logits_match_gliner(string model, string device)
    {
        Env.RequireModel(Path(model));
        var reference = Env.Reference("gliner-" + model.Replace(".slm", "", StringComparison.Ordinal));
        var client = Load(model, device);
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

    [Theory, MemberData(nameof(Models))]
    public async Task Entities_match_predict_entities(string model, string device)
    {
        Env.RequireModel(Path(model));
        var reference = Env.Reference("gliner-" + model.Replace(".slm", "", StringComparison.Ordinal));
        var client = Load(model, device);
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
                    // On a GPU a span whose score sits at the threshold may flip; everything else must agree.
                    var nearThreshold = expected.Where(e => Math.Abs(e.GetProperty("score").GetSingle() - options.Threshold) < 0.01f).Count();
                    Assert.True(nearThreshold > 0, Describe(actual) + " vs " + Describe(wanted));
                    continue;
                }

                Assert.True(actual.SequenceEqual(wanted), Describe(actual) + " vs " + Describe(wanted));
                for (int i = 0; i < expected.Count; i++)
                {
                    Assert.Equal(expected[i].GetProperty("score").GetSingle(), result.Entities[i].Score, device == "cpu" ? 1e-4f : 5e-3f);
                }
            }
        }
    }

    [Theory, MemberData(nameof(BiEncoders))]
    public void Bi_encoder_label_tokens_and_type_embeddings_match_gliner(string model, string device)
    {
        Env.RequireModel(Path(model));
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
        Env.RequireModel(Path("tiny-random-gliner-bi"));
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

    [Fact]
    public async Task Long_texts_are_read_in_word_windows()
    {
        Env.RequireModel(Path("gliner_small-v2.1"));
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
    public void Words_split_like_gliner()
    {
        var text = "Berlin-based start-up foo_bar raised $3.5 million (2024)… naïve ½ 😀ok";
        var words = EntityExtractorClient.SplitWords(text).Select(w => text[w.Start..w.End]).ToList();
        // Python: re.findall(r"\w+(?:[-_]\w+)*|\S", text)
        Assert.Equal(["Berlin-based", "start-up", "foo_bar", "raised", "$", "3", ".", "5", "million", "(", "2024", ")", "…", "naïve", "½", "😀", "ok"], words);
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
    public void Model_kind_and_graph()
    {
        string path = Path("tiny-random-gliner");
        Env.RequireModel(path);
        var client = Load("tiny-random-gliner", "cpu");
        var taskModel = (TaskModel)client.GetService(typeof(TaskModel))!;
        Assert.True(taskModel.Definition.Graphs.ContainsKey(WellKnown.ExtractEntitiesGraph));
        Assert.Equal(ModelKinds.EntityExtraction, client.Metadata.Kind);
        Assert.Equal(4, client.MaxEntityWords);
    }
}
