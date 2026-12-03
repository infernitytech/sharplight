using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// The text, zero-shot and token classifiers (issue #274) against transformers (Fixtures/classification-*.json from
/// Fixtures/make_classification_reference.py): token ids, character offsets and per-token logits of tiny BERT / RoBERTa / ModernBERT token
/// classifiers and a real NER model, the token-classification pipeline's entities for every aggregation strategy, the text-classification
/// pipeline's scores (a multi-label RoBERTa) and the zero-shot pipeline's scores (an NLI DeBERTa-v3). Skipped when a model is missing.
/// </summary>
public class ClassificationTests
{
    public static TheoryData<string, string, string> TokenModels => new()
    {
        { "tiny-random-bert-ner", "hf", "cpu" }, { "tiny-random-bert-ner", "slm", "cpu" }, { "tiny-random-bert-ner", "hf", "vulkan" },
        { "tiny-random-roberta-ner", "hf", "cpu" }, { "tiny-random-roberta-ner", "hf", "vulkan" },
        { "tiny-random-modernbert-ner", "hf", "cpu" }, { "tiny-random-modernbert-ner", "slm", "cpu" }, { "tiny-random-modernbert-ner", "hf", "vulkan" },
        { "wikineural-multilingual-ner", "hf", "cpu" }, { "wikineural-multilingual-ner", "hf", "vulkan" },
    };

    public static TheoryData<string, string> Strategies => new()
    {
        { "none", "cpu" }, { "simple", "cpu" }, { "first", "cpu" }, { "average", "cpu" }, { "max", "cpu" },
        { "simple", "vulkan" }, { "first", "vulkan" },
    };

    public static TheoryData<string> Devices => new() { "cpu", "vulkan" };

    private static readonly Dictionary<(string, string, string), (TaskModel Model, object Client)> s_loaded = [];

    private static (TaskModel Model, T Client) Load<T>(string model, string format, string device)
        where T : class, ITaskClient
    {
        lock (s_loaded)
        {
            if (!s_loaded.TryGetValue((model + "/" + format, device, typeof(T).Name), out var h))
            {
                string path = Env.Hf(model);
                Env.RequireModel(path);
                if (format == "slm")
                {
                    string package = Path.Combine(Path.GetTempPath(), $"sharplight-classification-{model}.slm");
                    if (!File.Exists(package))
                    {
                        TestHost.Packages.Convert(path, package);
                    }

                    path = package;
                }

                var loaded = TestHost.Load<T>(path, Env.Device(device), maxBatchTokens: 2048);
                s_loaded[(model + "/" + format, device, typeof(T).Name)] = h = (loaded.Model, loaded.Client);
            }

            return (h.Model, (T)h.Client);
        }
    }

    private static JsonElement Reference(string model) => Env.Reference("classification-" + model);

    [Theory, MemberData(nameof(TokenModels))]
    public void Token_logits_and_offsets_match_transformers(string model, string format, string device)
    {
        Env.RequireModel(Env.Hf(model));
        var reference = Reference(model);
        var (m, client) = Load<ITokenClassifier>(model, format, device);
        Assert.True(m.Definition.Graphs.ContainsKey(WellKnown.TokenClassifyGraph));
        Assert.Equal(reference.GetProperty("labels").EnumerateArray().Select(l => l.GetString()), client.Labels);
        var tokenizer = (ITokenizer)client.GetService(typeof(ITokenizer))!;
        var texts = reference.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToList();
        var tokens = reference.GetProperty("tokens").EnumerateArray().Select(Env.Ints).ToList();
        var offsets = reference.GetProperty("offsets").EnumerateArray().ToList();
        var logits = reference.GetProperty("logits").EnumerateArray().ToList();
        using var runner = TextEmbedderClient.Compile(m, WellKnown.TokenClassifyGraph, WellKnown.LogitsOutput);
        var outputs = runner.Run([.. tokens.Select(t => new PackedSequence(t, new int[t.Length]))]);
        int width = runner.OutputWidth;
        double maxErr = 0;
        double scale = 0;
        for (int s = 0; s < texts.Count; s++)
        {
            var body = tokenizer.Encode(texts[s], addSpecial: false, parseSpecial: false);
            Assert.Equal(tokens[s][1..^1], body);
            var spans = TokenOffsets.Find(texts[s], body, tokenizer);
            // Offsets without the leading space a tokenizer with trim_offsets false (ModernBERT) includes.
            var refOffsets = offsets[s].EnumerateArray().Select(Env.Ints).Select(o => o[0] < o[1] && texts[s][o[0]] == ' ' ? [o[0] + 1, o[1]] : o).ToList();
            for (int i = 0; i < body.Length; i++)
            {
                Assert.True(refOffsets[i + 1][0] == spans[i].Start && refOffsets[i + 1][1] == spans[i].End,
                    $"text {s} token {i} ({tokenizer.TokenString(body[i])}): [{spans[i].Start}, {spans[i].End}), transformers [{refOffsets[i + 1][0]}, {refOffsets[i + 1][1]})");
            }

            var rows = logits[s].EnumerateArray().Select(Env.Floats).ToList();
            for (int r = 0; r < rows.Count; r++)
            {
                for (int c = 0; c < width; c++)
                {
                    maxErr = Math.Max(maxErr, Math.Abs(outputs[s][r * width + c] - rows[r][c]));
                    scale = Math.Max(scale, Math.Abs(rows[r][c]));
                }
            }
        }

        Env.Summary[$"classification {model} {format} {device}"] = $"max logit err {maxErr:E2} (scale {scale:F2})";
        Assert.True(maxErr <= (device == "cpu" ? 2e-4 : 2e-2) * Math.Max(1, scale), $"max logit error {maxErr:E2} (scale {scale:F2})");
    }

    [Theory, MemberData(nameof(Strategies))]
    public async Task Entities_match_the_token_classification_pipeline(string strategy, string device)
    {
        const string model = "wikineural-multilingual-ner";
        Env.RequireModel(Env.Hf(model));
        var reference = Reference(model);
        var (_, client) = Load<ITokenClassifier>(model, "hf", device);
        var texts = reference.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToList();
        var aggregation = Enum.Parse<TokenAggregation>(strategy, ignoreCase: true);
        var results = await client.ClassifyAsync(texts, new TokenClassificationOptions { Aggregation = aggregation }, TestContext.Current.CancellationToken);
        var expected = reference.GetProperty("pipeline").GetProperty(strategy).EnumerateArray().ToList();
        double maxErr = 0;
        for (int s = 0; s < texts.Count; s++)
        {
            var want = expected[s].EnumerateArray().ToList();
            var got = results[s].Entities;
            string Describe() => $"text {s}: got [{string.Join("; ", got.Select(e => $"{e.Label} '{e.Text}' {e.Start}-{e.End} {e.Score:F4}"))}], "
                + $"transformers [{string.Join("; ", want.Select(e => $"{e.GetProperty("label").GetString()} '{e.GetProperty("word").GetString()}' {e.GetProperty("start").GetInt32()}-{e.GetProperty("end").GetInt32()}"))}]";
            Assert.True(want.Count == got.Count, Describe());
            for (int i = 0; i < want.Count; i++)
            {
                Assert.True(want[i].GetProperty("label").GetString() == got[i].Label && want[i].GetProperty("start").GetInt32() == got[i].Start
                    && want[i].GetProperty("end").GetInt32() == got[i].End, Describe());
                Assert.Equal(texts[s][got[i].Start..got[i].End], got[i].Text);
                double err = Math.Abs(want[i].GetProperty("score").GetSingle() - got[i].Score);
                maxErr = Math.Max(maxErr, err);
                Assert.True(err < (device == "cpu" ? 1e-4 : 2e-3), Describe());
            }
        }

        Env.Summary[$"classification {model} entities {strategy} {device}"] = $"max score err {maxErr:E2}";
    }

    [Theory, MemberData(nameof(Devices))]
    public async Task Multi_label_scores_match_the_text_classification_pipeline(string device)
    {
        const string model = "roberta-base-go_emotions";
        Env.RequireModel(Env.Hf(model));
        var reference = Reference(model);
        var (_, client) = Load<ITextClassifier>(model, "hf", device);
        Assert.Equal(reference.GetProperty("labels").EnumerateArray().Select(l => l.GetString()), client.Labels);
        var texts = reference.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToList();
        var results = await client.ClassifyAsync(texts, cancellationToken: TestContext.Current.CancellationToken);
        var expected = reference.GetProperty("results").EnumerateArray().ToList();
        double maxErr = 0;
        for (int s = 0; s < texts.Count; s++)
        {
            var want = expected[s].EnumerateArray().ToDictionary(e => e.GetProperty("label").GetString()!, e => e.GetProperty("score").GetSingle());
            Assert.Equal(want.Count, results[s].Predictions.Count);
            Assert.Equal(want.MaxBy(kv => kv.Value).Key, results[s].Top!.Label);
            foreach (var p in results[s].Predictions)
            {
                maxErr = Math.Max(maxErr, Math.Abs(want[p.Label] - p.Score));
            }
        }

        Env.Summary[$"classification {model} {device}"] = $"max score err {maxErr:E2}";
        Assert.True(maxErr < (device == "cpu" ? 1e-4 : 5e-3), $"max score error {maxErr:E2}");
        var top2 = await client.ClassifyAsync([texts[0]], new TextClassificationOptions { TopK = 2, Scoring = ClassifierScoring.Softmax }, TestContext.Current.CancellationToken);
        Assert.Equal(2, top2[0].Predictions.Count);
        Assert.True(top2[0].Predictions[0].Score >= top2[0].Predictions[1].Score);
    }

    [Theory, MemberData(nameof(Devices))]
    public async Task Zero_shot_scores_match_the_zero_shot_pipeline(string device)
    {
        const string model = "DeBERTa-v3-base-mnli-fever-anli";
        Env.RequireModel(Env.Hf(model));
        var reference = Reference(model);
        var (_, client) = Load<IZeroShotTextClassifier>(model, "hf", device);
        double maxErr = 0;
        foreach (var c in reference.GetProperty("zero_shot").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            var candidates = c.GetProperty("candidates").EnumerateArray().Select(l => l.GetString()!).ToList();
            foreach (var (multi, key) in new[] { (false, "single"), (true, "multi") })
            {
                var want = c.GetProperty(key).EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetSingle());
                var got = (await client.ClassifyAsync([text], candidates, new ZeroShotClassificationOptions { MultiLabel = multi }, TestContext.Current.CancellationToken))[0];
                Assert.Equal(want.MaxBy(kv => kv.Value).Key, got.Top!.Label);
                foreach (var p in got.Predictions)
                {
                    maxErr = Math.Max(maxErr, Math.Abs(want[p.Label] - p.Score));
                }
            }
        }

        Env.Summary[$"zero-shot {model} {device}"] = $"max score err {maxErr:E2}";
        Assert.True(maxErr < (device == "cpu" ? 1e-4 : 5e-3), $"max score error {maxErr:E2}");
    }

    [Fact]
    public void Kinds_resolve_through_the_container()
    {
        const string model = "DeBERTa-v3-base-mnli-fever-anli";
        Env.RequireModel(Env.Hf(model));
        Env.RequireModel(Env.Hf("tiny-random-bert-ner"));
        var services = new ServiceCollection();
        services.AddSharplight();
        services.AddZeroShotTextClassifier(o =>
        {
            o.ModelPath = Env.Hf(model);
            o.Devices = [Env.Device("cpu")];
        });
        services.AddTextClassifier(o =>
        {
            o.ModelPath = Env.Hf(model);
            o.Devices = [Env.Device("cpu")];
        });
        using var provider = services.BuildServiceProvider();
        var zeroShot = provider.GetRequiredService<IZeroShotTextClassifier>();
        Assert.Equal(ModelKinds.ZeroShotClassification, zeroShot.Metadata.Kind);
        var classifier = provider.GetRequiredService<ITextClassifier>();
        Assert.Equal(["entailment", "neutral", "contradiction"], classifier.Labels);
        var tasks = provider.GetRequiredService<TaskClientProvider>();
        using var bert = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Env.Hf("tiny-random-bert-ner"), Devices = [Env.Device("cpu")] }, TestContext.Current.CancellationToken);
        Assert.True(tasks.CanCreate<ITokenClassifier>(bert));
        Assert.False(tasks.CanCreate<ITextClassifier>(bert));
    }
}
