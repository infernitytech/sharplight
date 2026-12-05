using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Gemma 3's image rows attend to each other (mmproj <c>image_attention</c> = bidirectional, the multimodal graph's
/// <see cref="InputRole.AttentionLookahead"/> input; issue #98), Gemma 4's (12B / 26B-A4B / 31B) in the sliding-window layers only
/// (bidirectional_sliding, issue #104): the batch decoder (multi-sequence graph) gives the logits of transformers' <c>token_type_ids</c> /
/// <c>mm_token_type_ids</c> mask (reference_image.json of siglip_vl_reference.py) when the image prompt is prefilled in one step next to a text
/// sequence, and when a text-only first chunk (the plain kernels) precedes the chunk with the image. The single-session path is covered by
/// <see cref="TinyQwenVlImageTests"/>.
/// </summary>
public class BidirectionalImageRowsTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    [InlineData("tiny-random-gemma3-vl", VisionParameters.BidirectionalImageAttention, false, 0)]
    [InlineData("tiny-random-gemma3-vl", VisionParameters.BidirectionalImageAttention, true, 0)]
    [InlineData("tiny-random-gemma3-vl", VisionParameters.BidirectionalImageAttention, false, 3)]
    [InlineData("tiny-random-gemma3-vl", VisionParameters.BidirectionalImageAttention, true, 3)]
    [InlineData("tiny-random-gemma4-vl", VisionParameters.SlidingBidirectionalImageAttention, false, 0)]
    [InlineData("tiny-random-gemma4-vl", VisionParameters.SlidingBidirectionalImageAttention, true, 0)]
    [InlineData("tiny-random-gemma4-vl", VisionParameters.SlidingBidirectionalImageAttention, false, 3)]
    [InlineData("tiny-random-gemma4-vl", VisionParameters.SlidingBidirectionalImageAttention, true, 3)]
    public void Batch_decoder_image_rows_match_the_token_type_mask(string name, string attention, bool gpu, int firstChunk)
    {
        string refPath = Path.Combine(Home, "models/hf", name, "reference_image.json");
        string gguf = Path.Combine(Home, "models/gguf", $"{name}-f32.gguf");
        string mmproj = Path.Combine(Home, "models/gguf", $"mmproj-{name}-f32.gguf");
        Assert.SkipUnless(File.Exists(refPath) && File.Exists(gguf) && File.Exists(mmproj), $"{name}: reference_image.json, GGUF or mmproj not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 256, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj }, ImageTokens = new ImageTokenLimits(null, 128),
        }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal(attention, VisionParameters.Of(model.Definition)!.ImageAttention);

        using var doc = JsonDocument.Parse(File.ReadAllBytes(refPath));
        var r = doc.RootElement;
        int width = r.GetProperty("width").GetInt32();
        int height = r.GetProperty("height").GetInt32();
        using var vision = model.CreateVisionEncoder();
        var image = vision.Preprocessor.Patchify(TinyQwenVlImageTests.SineImage(width, height), width, height);
        var embeddings = vision.EncodeToArray(image);
        var promptIds = r.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        Assert.True(model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal));
        var mm = multimodal.Assemble(new MultimodalContext(model.Definition, t => Single(model, t)), promptIds, [image], 0);
        int imageStart = Array.IndexOf(mm.ImageIndex, 0);
        int imageRows = mm.ImageIndex.Count(i => i == 0);
        Assert.True(imageRows > 1 && firstChunk <= imageStart);

        using var decoder = model.CreateBatchDecoder(slots: 2, mediaInput: true);
        Assert.True(decoder.BidirectionalMediaRows);
        int embeddingWidth = decoder.EmbeddingWidth;
        var other = model.Tokenizer.Encode("The capital of France is", addSpecial: true, parseSpecial: false);
        if (firstChunk > 0)
        {
            // A text-only first chunk of the image prompt next to a text sequence: no row looks ahead.
            decoder.Step([new SequenceInput(0, mm.Tokens.AsMemory(0, firstChunk), WantLogits: false), new SequenceInput(1, other, WantLogits: false)]);
        }

        // The rest of the image prompt (all image rows in this input) and a decode-like row of the text sequence in the same step.
        var rest = new SequenceInput(0, mm.Tokens.AsMemory(firstChunk))
        {
            Embeddings = [new EmbeddingRun(imageStart - firstChunk, embeddings.AsMemory(0, imageRows * embeddingWidth))],
        };
        var text = firstChunk > 0 ? new SequenceInput(1, new[] { other[^1] }) : new SequenceInput(1, other);
        var logits = decoder.Step([rest, text])[0].ToArray();

        var topIds = r.GetProperty("top_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var topLogits = r.GetProperty("top_logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < 5; i++)
        {
            Assert.True(Math.Abs(logits[topIds[i]] - topLogits[i]) < (gpu ? 2e-2f : 1e-2f), $"logit {topIds[i]}: {logits[topIds[i]]} vs {topLogits[i]}");
        }

        // The next decode step (no row looks ahead) continues the transformers greedy sequence.
        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int next = Enumerable.Range(0, logits.Length).MaxBy(i => logits[i]);
        Assert.Equal(greedy[0], next);
        var step = decoder.Step([new SequenceInput(0, new[] { next })])[0].ToArray();
        Assert.Equal(greedy[1], Enumerable.Range(0, step.Length).MaxBy(i => step[i]));
    }

    private static int? Single(LlmModel model, string text)
    {
        var ids = model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
        return ids.Length == 1 ? ids[0] : null;
    }
}
