using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// PaliGemma's prefix-LM image prompts (issue #105; <see cref="VisionParameters.PrefixImageAttention"/>): the prompt assembly puts the images
/// first and makes the whole prompt one bidirectional block (<see cref="MultimodalPrompt.Lookahead"/>). The batch decoder's and the
/// continuous-batching engine's prefix handling (<see cref="SequenceInput.Lookahead"/>, <see cref="GenerationRequest.PromptLookahead"/>, a
/// prefix cache keyed by the whole prefix) are Sharplight Server's tests (#1947). The tiny checkpoints come from mk_tiny_paligemma.py (paligemma-vl, paligemma2-vl and
/// paligemma2-vl-window, whose sliding window of 8 is shorter than the prefix: its rows see the whole prefix there, #148), the
/// references from siglip_vl_reference.py; the single-session parity is in <see cref="TinyQwenVlImageTests"/>. The whole prefix goes into one pass
/// (#148): the model's rows per pass hold an image and <see cref="LlmModel.PrefixTextRows"/>, and a prefix longer than a pass fails instead of
/// being split.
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

    [Fact]
    public void Rows_per_pass_hold_the_image_and_the_prompt_margin()
    {
        using var model = Load("tiny-random-paligemma-vl", gpu: false, maxBatchTokens: 8);
        Assert.Equal(16 + LlmModel.PrefixTextRows, model.PrefixPassRows);
        Assert.Equal(model.PrefixPassRows, model.BatchTokens);
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        Assert.Equal(model.PrefixPassRows, session.MaxBatchTokens);
    }

    [Fact]
    public void A_prefix_longer_than_a_pass_fails_instead_of_being_split()
    {
        using var model = Load("tiny-random-paligemma-vl", gpu: false, context: 1024);
        using var vision = model.CreateVisionEncoder();
        var shapes = Env.Shapes();
        string prompt = "<image>" + string.Concat(Enumerable.Repeat("caption en ", 300)) + "\n";
        Assert.True(model.Tokenizer.Encode(prompt, addSpecial: true, parseSpecial: true).Length > model.BatchTokens);
        var error = Assert.Throws<InvalidOperationException>(() => MultimodalRequests.SessionGreedy(model, vision, prompt, shapes, 2));
        Assert.Contains("MaxBatchTokens", error.Message);

        using var images = new ImagePrompts(vision, model.Tokenizer);
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var rejected = Assert.Throws<EngineException>(() => engine.Submit(MultimodalRequests.Request(model, images, prompt, shapes, 2), TestContext.Current.CancellationToken));
        Assert.Equal("invalid_request", rejected.Code);
    }
}
