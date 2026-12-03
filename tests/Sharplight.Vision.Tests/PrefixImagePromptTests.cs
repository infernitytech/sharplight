using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// PaliGemma's prefix-LM image prompts (issue #105; <see cref="VisionParameters.PrefixImageAttention"/>): the prompt assembly puts the images
/// first and makes the whole prompt one bidirectional block (<see cref="MultimodalPrompt.Lookahead"/>); the batch decoder gives transformers'
/// <c>token_type_ids</c> logits with an explicit <see cref="SequenceInput.Lookahead"/> next to a text sequence; the engine
/// (<see cref="GenerationRequest.PromptLookahead"/>) matches the single-session path and never reuses a cached prefix for a prompt whose text
/// differs, since every row of the prefix depends on it. The tiny checkpoints come from mk_tiny_paligemma.py (paligemma-vl, paligemma2-vl and
/// paligemma2-vl-window, whose sliding window of 8 is shorter than the prefix: its rows see the whole prefix there, #148), the
/// references from siglip_vl_reference.py; the single-session parity is in <see cref="TinyQwenVlImageTests"/>. The whole prefix goes into one pass
/// (#148): the model's rows per pass hold an image and <see cref="LlmModel.PrefixTextRows"/>, the engine takes a block longer than its prefill
/// chunk whole, and a prefix longer than a pass fails instead of being split.
/// </summary>
public class PrefixImagePromptTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    private static LlmModel Load(string name, bool gpu, int context = 256, int maxBatchTokens = 128)
    {
        string dir = Path.Combine(Home, "models/hf", name);
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "reference_image.json")), $"{name} or its reference_image.json not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = dir,
            Devices = [slot!], ContextLength = context, MaxBatchTokens = maxBatchTokens, ImageTokens = new ImageTokenLimits(null, 128),
        }));
    }

    private static int? Single(LlmModel model, string text)
        => model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: true) is [var id] ? id : null;

    [Fact]
    public void Assembly_puts_the_images_first_and_makes_the_prompt_one_block()
    {
        using var model = Load("tiny-random-paligemma-vl", gpu: false);
        var vision = VisionParameters.Of(model.Definition)!;
        Assert.Equal(VisionParameters.PrefixImageAttention, vision.ImageAttention);
        Assert.Equal(56, vision.ImageSize);
        using var encoder = model.CreateVisionEncoder();
        var image = encoder.Preprocessor.Patchify(TinyQwenVlImageTests.SineImage(56, 56), 56, 56);
        int placeholder = Single(model, "<image>")!.Value;
        // The placeholder after <bos> (as a template renders it): the image's 16 rows still come first.
        var tokens = model.Tokenizer.Encode("<bos><image>caption en\n", addSpecial: false, parseSpecial: true);
        Assert.Equal(placeholder, tokens[1]);
        Assert.True(model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal));
        var mm = multimodal.Assemble(new MultimodalContext(model.Definition, t => Single(model, t)), tokens, [image], 0);
        Assert.Equal(16 + tokens.Length - 1, mm.Length);
        Assert.All(Enumerable.Range(0, 16), i => Assert.Equal(0, mm.ImageIndex[i]));
        Assert.Equal(tokens.Where(t => t != placeholder), mm.Tokens.Skip(16));
        Assert.Equal(Enumerable.Range(0, mm.Length).Reverse(), mm.Lookahead!);
        Assert.Equal(Enumerable.Range(0, mm.Length), mm.Positions);
    }

    [Fact]
    public void Default_template_renders_the_processor_prompt()
    {
        using var model = Load("tiny-random-paligemma-vl", gpu: false);
        Assert.NotNull(model.ChatTemplate);
        var template = new ChatTemplate(model.ChatTemplate!, "<bos>", "<eos>");
        string rendered = template.Render([new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("caption en")])], addGenerationPrompt: true);
        Assert.Equal("<bos><image>caption en\n", rendered);
        Assert.Equal("<bos>answer en what is this?\n", template.Render([new ChatMessage("user", "answer en what is this?")], addGenerationPrompt: true));
    }

    [Theory]
    [InlineData("tiny-random-paligemma-vl", false)]
    [InlineData("tiny-random-paligemma-vl", true)]
    [InlineData("tiny-random-paligemma2-vl", false)]
    [InlineData("tiny-random-paligemma2-vl", true)]
    [InlineData("tiny-random-paligemma2-vl-window", false)]
    [InlineData("tiny-random-paligemma2-vl-window", true)]
    public void Batch_decoder_prefix_matches_the_token_type_mask(string name, bool gpu)
    {
        using var model = Load(name, gpu);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Home, "models/hf", name, "reference_image.json")));
        var r = doc.RootElement;
        int side = r.GetProperty("width").GetInt32();
        using var vision = model.CreateVisionEncoder();
        var image = vision.Preprocessor.Patchify(TinyQwenVlImageTests.SineImage(side, side), side, side);
        var embeddings = vision.Encode(image);
        var promptIds = r.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        Assert.True(model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal));
        var mm = multimodal.Assemble(new MultimodalContext(model.Definition, t => Single(model, t)), promptIds, [image], 0);
        int imageRows = mm.ImageIndex.Count(i => i == 0);

        using var decoder = model.CreateBatchDecoder(slots: 2, mediaInput: true);
        Assert.True(decoder.BidirectionalMediaRows);
        var other = model.Tokenizer.Encode("The capital of France is", addSpecial: true, parseSpecial: false);
        var prefix = new SequenceInput(0, mm.Tokens)
        {
            Embeddings = [new EmbeddingRun(0, embeddings.AsMemory(0, imageRows * decoder.EmbeddingWidth))], Lookahead = mm.Lookahead,
        };
        var logits = decoder.Step([new SequenceInput(1, other), prefix])[1].ToArray();
        var topIds = r.GetProperty("top_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var topLogits = r.GetProperty("top_logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < 5; i++)
        {
            Assert.True(Math.Abs(logits[topIds[i]] - topLogits[i]) < (gpu ? 5e-2f : 1e-2f), $"logit {topIds[i]}: {logits[topIds[i]]} vs {topLogits[i]}");
        }

        // The generated rows are causal: the next decode steps continue the transformers greedy sequence.
        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int next = Enumerable.Range(0, logits.Length).MaxBy(i => logits[i]);
        for (int k = 0; k < 4; k++)
        {
            Assert.Equal(greedy[k], next);
            var step = decoder.Step([new SequenceInput(0, new[] { next })])[0].ToArray();
            next = Enumerable.Range(0, step.Length).MaxBy(i => step[i]);
        }
    }

    [Theory]
    [InlineData("tiny-random-paligemma-vl", false)]
    [InlineData("tiny-random-paligemma-vl", true)]
    [InlineData("tiny-random-paligemma2-vl", false)]
    [InlineData("tiny-random-paligemma2-vl", true)]
    public async Task Engine_matches_the_session_and_keys_the_cache_by_the_whole_prefix(string name, bool gpu)
    {
        const int Tokens = 12;
        var ct = TestContext.Current.CancellationToken;
        using var model = Load(name, gpu, context: 512);
        using var vision = model.CreateVisionEncoder();
        var shapes = Env.Shapes();
        // The same image with two prompts whose first 16 rows (the image's, one KV block) are equal: the second must not reuse the first's
        // cached block, whose rows saw the first prompt's text.
        string[] prompts = ["<image>caption en\n", "<image>describe the image in detail\n"];
        var expected = prompts.Select(p => BatchedMultimodalTests.SessionGreedy(model, vision, p, shapes, Tokens)).ToArray();
        Assert.NotEqual(expected[0], expected[1]);

        using var images = new ImagePrompts(vision, model.Tokenizer);
        using var engine = new InferenceEngine(model.CreateBatchDecoder(slots: 2, mediaInput: true), model.Tokenizer);
        var requests = prompts.Select(p => BatchedMultimodalTests.Request(model, images, p, shapes, Tokens)).ToArray();
        Assert.NotNull(requests[0].PromptLookahead);
        var first = await BatchedMultimodalTests.Run(engine, [requests[0]], ct);
        Assert.Equal(expected[0], first[0].Ids);
        var second = await BatchedMultimodalTests.Run(engine, [requests[1]], ct);
        Assert.Equal(expected[1], second[0].Ids);
        Assert.Equal(0, second[0].Usage.CachedTokens);

        // The first prompt again comes from the cache (its whole blocks) and gives the same tokens; both together batched as well.
        var again = await BatchedMultimodalTests.Run(engine, [requests[0]], ct);
        Assert.Equal(expected[0], again[0].Ids);
        Assert.True(again[0].Usage.CachedTokens >= MultiSequenceDecoder.DefaultKvBlockSize, $"cached {again[0].Usage.CachedTokens}");
        var both = await BatchedMultimodalTests.Run(engine, requests, ct);
        Assert.Equal(expected[0], both[0].Ids);
        Assert.Equal(expected[1], both[1].Ids);
    }

    [Fact]
    public void Rows_per_pass_hold_the_image_and_the_prompt_margin()
    {
        using var model = Load("tiny-random-paligemma-vl", gpu: false, maxBatchTokens: 8);
        Assert.Equal(16 + LlmModel.PrefixTextRows, model.PrefixPassRows);
        Assert.Equal(model.PrefixPassRows, model.BatchTokens);
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        Assert.Equal(model.PrefixPassRows, session.MaxBatchTokens);
    }

    [Theory]
    [InlineData("tiny-random-paligemma-vl", false)]
    [InlineData("tiny-random-paligemma2-vl", true)]
    [InlineData("tiny-random-paligemma2-vl-window", true)]
    public async Task Engine_takes_a_prefix_longer_than_the_prefill_chunk_whole(string name, bool gpu)
    {
        const int Tokens = 8;
        var ct = TestContext.Current.CancellationToken;
        using var model = Load(name, gpu);
        using var vision = model.CreateVisionEncoder();
        var shapes = Env.Shapes();
        const string Prompt = "<image>describe the image in detail\n";
        var expected = BatchedMultimodalTests.SessionGreedy(model, vision, Prompt, shapes, Tokens);
        using var images = new ImagePrompts(vision, model.Tokenizer);
        // Prefill chunks of 8 rows: the 16 image rows and the prompt (one block) still go into one step.
        using var engine = new InferenceEngine(model.CreateBatchDecoder(slots: 2, mediaInput: true), model.Tokenizer, new EngineOptions { PrefillChunk = 8 });
        var request = BatchedMultimodalTests.Request(model, images, Prompt, shapes, Tokens);
        var text = BatchedMultimodalTests.Request(model, images, "The capital of France is", null, Tokens);
        var results = await BatchedMultimodalTests.Run(engine, [request, text], ct);
        Assert.Equal(expected, results[0].Ids);
    }

    [Fact]
    public void A_prefix_longer_than_a_pass_fails_instead_of_being_split()
    {
        using var model = Load("tiny-random-paligemma-vl", gpu: false, context: 1024);
        using var vision = model.CreateVisionEncoder();
        var shapes = Env.Shapes();
        string prompt = "<image>" + string.Concat(Enumerable.Repeat("caption en ", 300)) + "\n";
        Assert.True(model.Tokenizer.Encode(prompt, addSpecial: true, parseSpecial: true).Length > model.BatchTokens);
        var error = Assert.Throws<InvalidOperationException>(() => BatchedMultimodalTests.SessionGreedy(model, vision, prompt, shapes, 2));
        Assert.Contains("MaxBatchTokens", error.Message);

        using var images = new ImagePrompts(vision, model.Tokenizer);
        using var engine = new InferenceEngine(model.CreateBatchDecoder(slots: 2, mediaInput: true), model.Tokenizer);
        var rejected = Assert.Throws<EngineException>(() => engine.Submit(BatchedMultimodalTests.Request(model, images, prompt, shapes, 2), TestContext.Current.CancellationToken));
        Assert.Equal("invalid_request", rejected.Code);
    }
}
