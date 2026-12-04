using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Scoring;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Families.Tests;

/// <summary>
/// Numeric reference of Clef decisions with images (#1249): tiny-random-clef-vl (a Qwen3_5ForConditionalGeneration with a 2-layer vision
/// tower, Clef-Flash's release layout) from <c>tools/mk_tiny_clef_vl.py</c>, whose <c>reference_scores.json</c> holds records with 1-2 PNG
/// images scored by cloudflare/clef-flash's <c>joint_schema_model.py</c> (<c>encode_record</c> with the processor, i.e. <c>_encode_media</c>).
/// The checkpoint's own tower and processor config are loaded (no test tower), so this covers the HF import of the tower and preprocessing,
/// the image layout and M-RoPE positions of the scored prompt, and the scores.
/// </summary>
public class ClefImageReferenceTests
{
    private static readonly string Clef = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-clef-vl");

    private const int ImagePadToken = 248056;

    private static (TaskModel Model, SpanScorerClient Scorer, IComputeDevice Device) Load()
    {
        Assert.SkipUnless(File.Exists(Path.Combine(Clef, "reference_scores.json")), $"{Clef} not present (tools/mk_tiny_clef_vl.py)");
        var cpu = new CpuProvider();
        var device = cpu.OpenDevice(cpu.GetDevices()[0]);
        var options = TaskLoadOptions.ForKind(ModelKinds.SpanScoring);
        options.Devices = [new DeviceSlot { Device = device }];
        options.MaxBatchTokens = 512;
        var model = TaskModel.Load(TestHost.Loader, TestHost.Loader.Open(Clef), options, TestContext.Current.CancellationToken);
        var scorer = (SpanScorerClient)TestHost.Services.GetRequiredService<TaskClientProvider>().Create<ISpanScorer>(model);
        return (model, scorer, device);
    }

    private static IEnumerable<JsonElement> Prompts(JsonDocument json) => json.RootElement.GetProperty("prompts").EnumerateArray();

    private static JsonDocument Reference() => JsonDocument.Parse(File.ReadAllText(Path.Combine(Clef, "reference_scores.json")));

    [Fact]
    public async Task ScoresOfImageRecordsMatchTheReference()
    {
        var (model, scorer, device) = Load();
        using var _ = device;
        using var __ = model;
        using var ___ = scorer;
        Assert.True(scorer.SupportsImages);
        using var json = Reference();
        foreach (var p in Prompts(json))
        {
            var segments = Segments(p);
            var images = Images(p);

            // The text part: Sharplight's token ids of the segments (each image's marker once) are encode_record's with the pad runs collapsed.
            var text = scorer.Encode(segments);
            Assert.Equal(p.GetProperty("token_ids").EnumerateArray().Select(e => e.GetInt32()), text.Tokens.ToArray());

            // The assembled rows: as many as the processor's expanded input ids, the same ids on the text rows, pads where the images go.
            using var vision = Sharplight.Embeddings.VisualDocumentEmbedderClient.CompileVision(model);
            var preprocessed = images.Select(vision.Preprocess).ToList();
            var grids = p.GetProperty("image_grid_thw").EnumerateArray().Select(g => g.EnumerateArray().Select(e => e.GetInt32()).ToArray()).ToList();
            Assert.Equal(grids.Select(g => g[1] * g[2] / 4), preprocessed.Select(x => x.TokenCount));
            var assembled = scorer.Assemble(text, preprocessed, i => vision.EncodeToArray(preprocessed[i]), vision.EmbeddingSize);
            var inputIds = p.GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            Assert.Equal(inputIds.Length, assembled.Tokens.Length);
            for (int t = 0; t < inputIds.Length; t++)
            {
                if (assembled.Media!.Mask[t] == 0f)
                {
                    Assert.Equal(inputIds[t], assembled.Tokens.Span[t]);
                }
                else
                {
                    Assert.Equal(ImagePadToken, inputIds[t]);
                }
            }

            var expected = p.GetProperty("scores").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            var result = await scorer.ScoreWithImagesAsync(segments, images, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(inputIds.Length, result.TokenCount);
            AssertClose(expected, [.. result.Scores], 2e-3f, p.GetProperty("record").GetProperty("id").GetString()!);
        }
    }

    [Fact]
    public async Task DecisionsWithImagesMatchTheReference()
    {
        var (model, scorer, device) = Load();
        using var _ = device;
        using var __ = model;
        using var ___ = scorer;
        using var json = Reference();
        foreach (var p in Prompts(json))
        {
            var record = p.GetProperty("record");
            var request = new DecisionRequest(JsonNode.Parse(record.GetProperty("state").GetRawText()), Questions(record.GetProperty("questions")), Images(p));

            // DecisionPrompts renders the reference's segments (the media segment: one marker per image and "\n").
            var rendered = Assert.Single(DecisionPrompts.Render(DecisionPromptFormat.Clef, request)).Segments;
            Assert.Equal(Segments(p), rendered);

            var result = await scorer.DecideAsync(request, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(p.GetProperty("input_ids").GetArrayLength(), result.InputTokens);
            var scores = p.GetProperty("scores").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            var optionIds = p.GetProperty("option_ids").EnumerateArray().Select(q => q.EnumerateArray().Select(e => e.GetString()!).ToArray()).ToArray();
            Assert.Equal(optionIds.Length, result.Answers.Count);
            int offset = 0;
            for (int q = 0; q < optionIds.Length; q++)
            {
                // The tiny model has no calibration: probabilities are the softmax of the reference logits.
                var logits = scores.AsSpan(offset, optionIds[q].Length).ToArray();
                offset += logits.Length;
                double max = logits.Max();
                double sum = logits.Sum(l => Math.Exp(l - max));
                var probabilities = result.Answers[q].Probabilities.ToDictionary(kv => kv.Key, kv => kv.Value);
                for (int o = 0; o < logits.Length; o++)
                {
                    double expected = Math.Exp(logits[o] - max) / sum;
                    Assert.True(Math.Abs(expected - probabilities[optionIds[q][o]]) <= 1e-3,
                        $"{result.Answers[q].Id}.{optionIds[q][o]}: expected {expected}, got {probabilities[optionIds[q][o]]}");
                }
            }
        }
    }

    private static void AssertClose(float[] expected, float[] actual, float tol, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol * Math.Max(1f, Math.Abs(expected[i])), $"{what} option {i}: expected {expected[i]}, got {actual[i]}");
        }
    }

    private static List<RgbImage> Images(JsonElement p)
        => [.. p.GetProperty("record").GetProperty("images").EnumerateArray().Select(e => PngCodec.Read(Path.Combine(Clef, e.GetString()!)))];

    private static List<DecisionQuestion> Questions(JsonElement questions)
    {
        var list = new List<DecisionQuestion>();
        foreach (var q in questions.EnumerateObject())
        {
            var instructions = JsonNode.Parse(q.Value.GetProperty("instructions").GetRawText());
            list.Add(q.Value.GetProperty("type").GetString() switch
            {
                "choice" => DecisionQuestion.Choice(q.Name, instructions,
                    q.Value.GetProperty("criteria").EnumerateObject().Select(c => new DecisionOption(c.Name, JsonNode.Parse(c.Value.GetRawText())))),
                "score" => DecisionQuestion.Score(q.Name, instructions, q.Value.GetProperty("criteria").EnumerateArray().Select(c => JsonNode.Parse(c.GetRawText()))),
                _ => DecisionQuestion.Binary(q.Name, instructions),
            });
        }

        return list;
    }

    private static List<PromptSegment> Segments(JsonElement p) => [.. p.GetProperty("segments").EnumerateArray().Select(s => new PromptSegment(
        s.GetProperty("text").GetString()!,
        s.GetProperty("role").GetString() switch
        {
            "question" => PromptSegmentRole.Question,
            "option" => PromptSegmentRole.Option,
            "media" => PromptSegmentRole.Media,
            _ => PromptSegmentRole.Text,
        },
        s.TryGetProperty("kind", out var k) ? (QuestionKind)k.GetInt32() : QuestionKind.Choice))];
}
