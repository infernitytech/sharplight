using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Kimi K3.1's image prompt (issue #167; <see cref="VisionParameters.KimiK31ImagePrompt"/>): the chat template's plain-text
/// <c>&lt;|kimi_image_placeholder|&gt;</c> becomes <c>&lt;|media_begin|&gt;image WxH&lt;|media_content|&gt;</c>, the image rows, <c>&lt;|media_end|&gt;</c>
/// with the original image size, as kimi_k3_processor.py's <c>make_image_prompt</c> and llama.cpp's libmtmd do. The tiny K3.1 tower
/// (mk_tiny_kimi_vl.py, artifact <c>models/tiny-kimi-vl-assets-issue-131.tar.gz</c>) with the tiny K2.5 text GGUF (its vocabulary has the media
/// tokens); the expected layouts are libmtmd's chunks for the same prompts with <c>&lt;__media__&gt;</c> markers (mtmd_prompt_ids.c, llama.cpp HEAD
/// 15fcfc735; image rows as -1).
/// </summary>
public class KimiK31PromptTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");
    private static readonly string Images = Path.Combine(Models, "hf/tiny-random-kimi-k25-vl");

    // "Look:<__media__>What is it?" with kimi-130x75.png (15 rows).
    private static readonly int[] OneImage = [45, 744, 27, 1028, 337, 555, 309, 20, 17, 89, 24, 22, 1025, .. Rows(15), 1027, 56, 73, 272, 365, 386, 32];

    // "A<__media__>B<__media__>C" with kimi-300x200.png (88 rows) and kimi-112x112.png (16 rows).
    private static readonly int[] TwoImages =
    [
        34, 1028, 337, 555, 492, 396, 89, 19, 396, 1025, .. Rows(88), 1027, 35, 1028, 337, 555, 984, 19, 89, 18, 18, 19, 1025, .. Rows(16), 1027, 36,
    ];

    private static int[] Rows(int count) => Enumerable.Repeat(-1, count).ToArray();

    // A minimal template that renders image parts the way Kimi K3's does without image_prompts (llama.cpp models/templates/Kimi-K3.jinja).
    private const string Template =
        "{%- for m in messages -%}{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for p in m.content -%}"
        + "{%- if p.type in ['image', 'image_url'] -%}<|kimi_image_placeholder|>{%- else -%}{{ p.text }}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}";

    private static LlmModel Load()
    {
        string gguf = Path.Combine(Models, "gguf/tiny-random-kimi-k25-vl-f32.gguf");
        string mmproj = Path.Combine(Models, "gguf/mmproj-tiny-random-kimi-k31-vl-f32.gguf");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(Path.Combine(Images, "kimi-300x200.png")),
            "tiny Kimi GGUF, K3.1 mmproj or test images not available");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [Env.Cpu()], ContextLength = 256, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }));
    }

    private static RgbImage Png(string size) => PngCodec.Read(Path.Combine(Images, $"kimi-{size}.png"));

    /// <summary>The prompt's ids with every image row as -1, checking that the media start where the rows are.</summary>
    private static int[] Layout(GenerationRequest request)
    {
        var ids = request.PromptTokens.ToArray();
        foreach (var media in request.PromptMedia)
        {
            ids.AsSpan(media.Start, media.Content.Rows).Fill(-1);
        }

        return ids;
    }

    [Fact]
    public void Parameters_carry_the_kimi_k31_prompt()
    {
        using var model = Load();
        var vision = VisionParameters.Of(model.Definition)!;
        Assert.Equal(VisionParameters.KimiK31ImagePrompt, vision.ImagePrompt);
        Assert.Equal("<|kimi_image_placeholder|>", vision.ImagePlaceholder);
        Assert.Equal("<|media_pad|>", vision.ImageToken);
        Assert.Equal("A<|media_pad|>B", vision.WithImageTokens("A<|kimi_image_placeholder|>B"));
        var image = new VisionPreprocessor(vision).Process(Png("300x200"));
        Assert.Equal((300, 200), (image.OriginalWidth, image.OriginalHeight));
        Assert.NotEqual(300, image.Width);
    }

    [Fact]
    public void Chat_prompt_matches_libmtmd()
    {
        using var model = Load();
        using var vision = model.CreateVisionEncoder();
        using var images = new ImagePrompts(vision, model.Tokenizer);
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, Template, new ModelServiceOptions { ModelName = "kimi-k31" }, images);
        byte[] png = File.ReadAllBytes(Path.Combine(Images, "kimi-130x75.png"));
        var chat = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: [new ChatPart("text", "Look:"), new ChatPart("image", Image: new ImageData(png, "image/png", null)), new ChatPart("text", "What is it?")])],
            Sampling = SamplingOptions.Greedy, MaxTokens = 4,
        };
        var prompt = service.BuildPrompt(chat);
        Assert.Equal("Look:<|media_pad|>What is it?", prompt.Text);
        var request = images.WithImages(new GenerationRequest { PromptTokens = prompt.Tokens }, prompt.Images);
        Assert.Equal(OneImage, Layout(request));
        Assert.Equal(OneImage.Length, service.CountTokens(chat));
    }

    [Theory]
    [InlineData("A<|kimi_image_placeholder|>B<|kimi_image_placeholder|>C")]
    [InlineData("A<|media_pad|>B<|media_pad|>C")]
    // A prompt that already frames the placeholders (the processor's own text, or a K2.5-style template) gets its frames replaced.
    [InlineData("A<|media_begin|>image<|media_content|><|media_pad|><|media_end|>B<|media_begin|>image 1x1<|media_content|><|media_pad|><|media_end|>C")]
    public void Two_images_match_libmtmd(string text)
    {
        using var model = Load();
        using var vision = model.CreateVisionEncoder();
        using var images = new ImagePrompts(vision, model.Tokenizer);
        var tokens = model.Tokenizer.Encode(vision.Parameters.WithImageTokens(text), addSpecial: false, parseSpecial: true);
        var request = images.WithImages(new GenerationRequest { PromptTokens = tokens }, [Png("300x200"), Png("112x112")]);
        Assert.Equal(TwoImages, Layout(request));
        Assert.Equal(Enumerable.Range(0, TwoImages.Length), request.PromptPositions.ToArray()!);
    }

    /// <summary>
    /// The prompt through <see cref="Generator"/> (the template's placeholder text in the prompt string): greedy ids equal libmtmd's on the same
    /// files (mtmd_greedy.c with "Look:&lt;__media__&gt;What is it?", 12 tokens, CPU, llama.cpp HEAD 15fcfc735).
    /// </summary>
    [Theory]
    [InlineData("130x75", new[] { 651, 97, 176, 244, 888, 289, 750, 90, 147, 132, 659, 731 })]
    [InlineData("300x200", new[] { 358, 283, 220, 1009, 852, 404, 263, 761, 761, 761, 761, 761 })]
    public void Greedy_ids_match_libmtmd(string size, int[] expected)
    {
        using var model = Load();
        using var vision = model.CreateVisionEncoder();
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var ids = new Generator(session, model.Tokenizer, vision)
            .Generate("Look:<|kimi_image_placeholder|>What is it?", [Png(size)], new TextGenerationOptions { MaxTokens = expected.Length, Sampling = SamplingOptions.Greedy })
            .Select(t => t.Id).ToArray();
        Assert.Equal(expected, ids);
    }
}
