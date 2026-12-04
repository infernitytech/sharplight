using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Scoring;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Tests;
using Sharplight.Vision;

namespace Sharplight.Families.Tests;

/// <summary>
/// Clef with a vision tower (#1204): tiny-random-clef plus a random Qwen3.5 tower as its "mmproj" source. The model then scores on
/// <see cref="WellKnown.ScoreSpansMultimodalGraph"/>: text prompts still give the reference scores, token embedding rows given as image rows
/// give the scores of the tokens, and typed decisions with images lay the image rows out before the state (M-RoPE positions, spans moved).
/// </summary>
public class ClefImageTests
{
    private static readonly string Clef = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-clef");

    private const int Hidden = 64;

    private static readonly VisionParameters Tower = new()
    {
        LayerCount = 2, HiddenSize = 16, FfnHiddenSize = 32, HeadCount = 2, NormEps = 1e-6f, Activation = "gelu_tanh",
        PatchSize = 4, TemporalPatchSize = 2, InChannels = 3, SpatialMergeSize = 2, PositionEmbeddingCount = 16, RopeBase = 10000f,
        OutHiddenSize = Hidden, MergerActivation = "gelu", ImageMean = [0.5f, 0.4f, 0.3f], ImageStd = [0.5f, 0.6f, 0.7f],
        MinPixels = 16 * 16 * 4, MaxPixels = 64 * 64 * 4,
    };

    private static (TaskModel Model, SpanScorerClient Scorer, IComputeDevice Device) Load()
    {
        Assert.SkipUnless(Directory.Exists(Clef), $"{Clef} not present");
        var cpu = new CpuProvider();
        var device = cpu.OpenDevice(cpu.GetDevices()[0]);
        var sources = TestHost.Loader.Open(Clef);
        sources = new ModelSourceSet
        {
            Primary = sources.Primary,
            Auxiliary = new Dictionary<string, ModelSource>(sources.Auxiliary) { [AuxiliaryRoles.Mmproj] = TowerSource(sources.Primary.Architecture) },
        };
        var options = TaskLoadOptions.ForKind(ModelKinds.SpanScoring);
        options.Devices = [new DeviceSlot { Device = device }];
        options.MaxBatchTokens = 512;
        var model = TaskModel.Load(TestHost.Loader, sources, options, TestContext.Current.CancellationToken);
        var scorer = (SpanScorerClient)TestHost.Services.GetRequiredService<TaskClientProvider>().Create<ISpanScorer>(model);
        return (model, scorer, device);
    }

    [Fact]
    public async Task TextPromptsOnTheMultimodalGraphMatchTheReference()
    {
        var (model, scorer, device) = Load();
        using var _ = device;
        using var __ = model;
        using var ___ = scorer;
        Assert.Contains(WellKnown.ScoreSpansMultimodalGraph, model.Definition.Graphs.Keys);
        Assert.True(scorer.SupportsImages);
        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(Clef, "reference_scores.json")));
        foreach (var p in json.RootElement.GetProperty("prompts").EnumerateArray())
        {
            var expected = p.GetProperty("scores").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            var result = await scorer.ScoreAsync(Segments(p), cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(expected.Length, result.Scores.Count);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - result.Scores[i]) <= 2e-3f * Math.Max(1f, Math.Abs(expected[i])), $"option {i}: expected {expected[i]}, got {result.Scores[i]}");
            }
        }
    }

    [Fact]
    public void TokenEmbeddingRowsAsImageRowsGiveTheTokensScores()
    {
        var (model, scorer, device) = Load();
        using var _ = device;
        using var __ = model;
        using var ___ = scorer;
        var table = model.Definition.Weights["token_embedding.weight"];
        Assert.SkipUnless(table.Type == DataType.F32, "token embedding is not f32");
        var rows = MemoryMarshal.Cast<byte, float>(table.ReadArray()).ToArray();
        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(Clef, "reference_scores.json")));
        var prompt = scorer.Encode(Segments(json.RootElement.GetProperty("prompts")[0]));
        int n = prompt.Tokens.Length;
        var tokens = prompt.Tokens.ToArray();
        var embeddings = new float[n * Hidden];
        var mask = new float[n];
        var positions = new int[n * 4];
        for (int t = 0; t < n; t++)
        {
            rows.AsSpan(tokens[t] * Hidden, Hidden).CopyTo(embeddings.AsSpan(t * Hidden));
            mask[t] = t % 2;   // every other row from the embeddings input
            positions[t * 4] = positions[t * 4 + 1] = positions[t * 4 + 2] = t;
        }

        var text = scorer.Score(prompt).Scores;
        var mixed = scorer.Score(prompt with { Media = new SpanPromptMedia(positions, embeddings, mask) }).Scores;
        for (int i = 0; i < text.Count; i++)
        {
            Assert.True(Math.Abs(text[i] - mixed[i]) <= 1e-4f * Math.Max(1f, Math.Abs(text[i])), $"option {i}: {text[i]} vs {mixed[i]}");
        }
    }

    [Fact]
    public async Task DecisionsWithImagesLayTheImageRowsOutBeforeTheState()
    {
        var (model, scorer, device) = Load();
        using var _ = device;
        using var __ = model;
        using var ___ = scorer;
        var questions = new[]
        {
            DecisionQuestion.Choice("route", JsonValue.Create("Which team?"), [new DecisionOption("billing", JsonValue.Create("payments")), new DecisionOption("shipping")]),
            DecisionQuestion.Binary("angry", JsonValue.Create("Is the customer angry?"), []),
        };
        var state = JsonValue.Create("Customer message: I was charged twice.");
        RgbImage[] images = [Image(48, 24, 1), Image(32, 32, 2)];
        var request = new DecisionRequest(state, questions, images);
        var ct = TestContext.Current.CancellationToken;

        // The rendered prompt: one marker per image and a newline right after "STATE:\n".
        var segments = Assert.Single(DecisionPrompts.Render(DecisionPromptFormat.Clef, request)).Segments;
        Assert.Equal(new PromptSegment(DecisionPrompts.ClefImageMarker + DecisionPrompts.ClefImageMarker + "\n", PromptSegmentRole.Media), segments[1]);

        // The rows: every placeholder becomes its image's rows; the spans keep their text.
        var text = scorer.Encode(segments, parseSpecial: false);
        using var vision = Sharplight.Embeddings.VisualDocumentEmbedderClient.CompileVision(model);
        var preprocessed = images.Select(vision.Preprocess).ToList();
        var assembled = scorer.Assemble(text, preprocessed, i => vision.EncodeToArray(preprocessed[i]), vision.EmbeddingSize);
        int imageRows = preprocessed.Sum(p => p.TokenCount);
        Assert.Equal(text.Tokens.Length - 2 + imageRows, assembled.Tokens.Length);
        Assert.Equal(imageRows, (int)assembled.Media!.Mask.Sum());
        for (int i = 0; i < text.Questions.Count; i++)
        {
            Assert.Equal(text.Questions[i].Length, assembled.Questions[i].Length);
            Assert.Equal(text.Tokens.Slice(text.Questions[i].Start, text.Questions[i].Length).ToArray(),
                assembled.Tokens.Slice(assembled.Questions[i].Start, assembled.Questions[i].Length).ToArray());
        }

        for (int i = 0; i < text.Options.Count; i++)
        {
            Assert.Equal(text.Tokens.Slice(text.Options[i].Start, text.Options[i].Length).ToArray(),
                assembled.Tokens.Slice(assembled.Options[i].Start, assembled.Options[i].Length).ToArray());
        }

        // M-RoPE: the first image (12×6 patches → 6×3 tokens, wide 6) starts at the placeholder's position p and the text after both images
        // continues at p + max(6, 3) + max(4, 4) + the <|vision_end|><|vision_start|> rows between them.
        int first = Array.IndexOf(assembled.Media.Mask, 1f);
        int p = assembled.Media.Positions[first * 4];
        Assert.Equal(p - 1, assembled.Media.Positions[(first - 1) * 4]);
        Assert.Equal((p, p + 1, p + 2), (assembled.Media.Positions[(first + 8) * 4], assembled.Media.Positions[(first + 8) * 4 + 1], assembled.Media.Positions[(first + 8) * 4 + 2]));
        int afterImages = Array.LastIndexOf(assembled.Media.Mask, 1f) + 1;
        Assert.Equal(p + 6 + 2 + 4, assembled.Media.Positions[afterImages * 4]);

        // Decisions: the image rows count as input tokens and change the answers; the same request answers the same.
        var withImages = await scorer.DecideAsync(request, cancellationToken: ct);
        var again = await scorer.DecideAsync(request, cancellationToken: ct);
        var withoutImages = await scorer.DecideAsync(request with { Images = null }, cancellationToken: ct);
        // Without images the prompt has no media segment: 2 markers of 3 tokens and a newline fewer.
        Assert.Equal(withoutImages.InputTokens + 2 * 3 + 1 - 2 + imageRows, withImages.InputTokens);
        Assert.Equal(withImages.Answers.Select(a => a.Probabilities.Select(kv => kv.Value)).SelectMany(x => x), again.Answers.SelectMany(a => a.Probabilities.Select(kv => kv.Value)));
        Assert.All(withImages.Answers.SelectMany(a => a.Probabilities), kv => Assert.True(double.IsFinite(kv.Value)));
        Assert.NotEqual(withImages.Answers[0].Probabilities[0].Value, withoutImages.Answers[0].Probabilities[0].Value);
    }

    [Fact]
    public async Task PlaceholdersAndImagesMustAgree()
    {
        var (model, scorer, device) = Load();
        using var _ = device;
        using var __ = model;
        using var ___ = scorer;
        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(Clef, "reference_scores.json")));
        var segments = Segments(json.RootElement.GetProperty("prompts")[0]);
        await Assert.ThrowsAsync<ArgumentException>(() => scorer.ScoreWithImagesAsync(segments, [Image(32, 32, 1)], cancellationToken: TestContext.Current.CancellationToken));
    }

    private static List<PromptSegment> Segments(JsonElement p) => [.. p.GetProperty("segments").EnumerateArray().Select(s => new PromptSegment(
        s.GetProperty("text").GetString()!,
        s.GetProperty("role").GetString() switch { "question" => PromptSegmentRole.Question, "option" => PromptSegmentRole.Option, _ => PromptSegmentRole.Text },
        s.TryGetProperty("kind", out var k) ? (QuestionKind)k.GetInt32() : QuestionKind.Choice))];

    private static RgbImage Image(int w, int h, int seed)
    {
        var rng = new Random(seed);
        var rgb = new byte[w * h * 3];
        rng.NextBytes(rgb);
        return new RgbImage(w, h, rgb);
    }

    /// <summary>A random tower in canonical names, as an "mmproj" source of <paramref name="arch"/>.</summary>
    private static ModelSource TowerSource(string arch)
    {
        var p = Tower;
        var rng = new Random(3);
        var w = new Dictionary<string, WeightInfo>();
        long h = p.HiddenSize, f = p.FfnHiddenSize, m = p.MergeUnit * h;
        void Add(string name, float scale, params long[] dims)
        {
            var data = new float[dims.Aggregate(1L, (a, b) => a * b)];
            for (int i = 0; i < data.Length; i++)
            {
                data[i] = name.EndsWith("norm.weight", StringComparison.Ordinal) ? 1f : (float)((rng.NextDouble() * 2 - 1) * scale);
            }

            w[name] = new WeightInfo { Name = name, Type = DataType.F32, Shape = new Shape(dims.Select(d => (Dim)d)), Source = new MemSource(MemoryMarshal.AsBytes(data.AsSpan()).ToArray()) };
        }

        void Norm(string n)
        {
            Add(n + ".weight", 0, h);
            Add(n + ".bias", 0.1f, h);
        }

        Add("vision.patch_embed.weight", 0.2f, h, p.PatchDim);
        Add("vision.patch_embed.bias", 0.1f, h);
        Add("vision.position_embedding.weight", 0.5f, p.PositionEmbeddingCount, h);
        for (int i = 0; i < p.LayerCount; i++)
        {
            string l = $"vision.layers.{i}.";
            Norm(l + "input_norm");
            Norm(l + "post_attention_norm");
            Add(l + "attention.qkv.weight", 0.3f, 3 * h, h);
            Add(l + "attention.qkv.bias", 0.1f, 3 * h);
            Add(l + "attention.o.weight", 0.3f, h, h);
            Add(l + "attention.o.bias", 0.1f, h);
            Add(l + "mlp.up.weight", 0.3f, f, h);
            Add(l + "mlp.up.bias", 0.1f, f);
            Add(l + "mlp.down.weight", 0.3f, h, f);
            Add(l + "mlp.down.bias", 0.1f, h);
        }

        Norm("vision.merger.norm");
        Add("vision.merger.up.weight", 0.2f, m, m);
        Add("vision.merger.up.bias", 0.1f, m);
        Add("vision.merger.down.weight", 0.2f, p.OutHiddenSize, m);
        Add("vision.merger.down.bias", 0.1f, p.OutHiddenSize);
        var props = new Dictionary<string, object>();
        p.WriteProperties(props);
        return new ModelSource { Format = "test", Architecture = arch, Metadata = props.ToDictionary(kv => $"{arch}.{kv.Key}", kv => kv.Value), Weights = w };
    }
}
