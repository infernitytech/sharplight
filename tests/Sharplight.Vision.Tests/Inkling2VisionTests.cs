using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Inkling-2-Small's vision tower (unsloth/Inkling-2-Small-GGUF's <c>inkling2v</c> mmproj, F16 and BF16) on llama.cpp's moon-landing test image resized
/// to 640×480 (whole merge units of 40 pixels) and to 630×470 (padded on the right and bottom), from the PNG through the preprocessing: against
/// transformers 5.24's Inkling2VisionModel and Inkling2ImageProcessor in float32 on exactly the mmproj's weights
/// (tests/Sharplight.Families.Tests/tools/inkling2_vision_reference.py, <c>hf-moon-{size}-{F16,BF16}.bin</c>), and against libmtmd on the CPU
/// (tools/mtmd_image_embeddings.c, llama.cpp HEAD ed2153e, <c>reference-moon-{size}-{F16,BF16}.bin</c>), which rounds the activations of its f16 / bf16
/// matmuls and differs from transformers by 3e-3 (F16) and 1.3e-2 (BF16) relative rms itself. The text model only supplies the vocabulary and width:
/// the 12-layer cut <c>Inkling-2-Small-Q8_0-L12-E16.gguf</c> of #85. Skipped without the files in <c>~/models/gguf/Inkling-2-Small-GGUF</c>
/// (docs/model-support.md 8.3).
/// </summary>
public class Inkling2VisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/Inkling-2-Small-GGUF");

    [Theory]
    [InlineData("640x480", "F16", false)]
    [InlineData("640x480", "F16", true)]
    [InlineData("630x470", "F16", false)]
    [InlineData("630x470", "BF16", false)]
    [InlineData("630x470", "BF16", true)]
    public void Inkling_2_small_image_embeddings_match_transformers_and_llama_cpp(string size, string precision, bool gpu)
    {
        string gguf = Path.Combine(Dir, "Inkling-2-Small-Q8_0-L12-E16.gguf");
        string mmproj = Path.Combine(Dir, $"mmproj-{precision}.gguf");
        string png = Path.Combine(Dir, $"moon-{size}.png");
        string transformers = Path.Combine(Dir, $"hf-moon-{size}-{precision}.bin");
        string llamaCpp = Path.Combine(Dir, $"reference-moon-{size}-{precision}.bin");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png) && File.Exists(transformers) && File.Exists(llamaCpp),
            "Inkling-2-Small cut GGUF, mmproj, test image or references not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.True(model.Definition.Graphs.ContainsKey(WellKnown.DecodeMultimodalGraph));
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocess(PngCodec.Read(png));
        // 16 × 12 merged tokens of 40 × 40 pixels (630 × 470 is padded to 640 × 480).
        Assert.Equal((16, 12, 192), (pre.MergedWidth, pre.MergedHeight, pre.TokenCount));
        var embeddings = vision.EncodeToArray(pre);
        // The GPU's reduced-precision accumulation leaves 1-2e-3 relative rms after the 23 layers (the CPU 1e-5).
        foreach (var (reference, name, bound) in new[] { (transformers, "transformers", gpu ? 5e-3 : 2e-4), (llamaCpp, "llama.cpp", 2.5e-2) })
        {
            var expected = Read(reference, vision.EmbeddingSize);
            var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
            Console.Error.WriteLine($"Inkling 2 Small {size} {precision} ({(gpu ? "Vulkan" : "CPU")}) vs {name}: max |diff| {maxAbs:E2} of range {expected.Max(MathF.Abs):F2}, relative rms {rms:E2}");
            Assert.True(rms < bound, $"{name}: relative rms {rms}");
        }
    }

    /// <summary>
    /// The release's chat template writes <c>&lt;|content_image|&gt;&lt;|unused_200054|&gt;&lt;|end_message|&gt;</c> for an image part; the placeholder
    /// expands to the image's rows and the multimodal decode graph runs the prompt (the cut's continuation is not meaningful text, so only its length
    /// is checked).
    /// </summary>
    [Fact]
    public void Inkling_2_small_chat_prompt_with_an_image_decodes()
    {
        string gguf = Path.Combine(Dir, "Inkling-2-Small-Q8_0-L12-E16.gguf");
        string mmproj = Path.Combine(Dir, "mmproj-F16.gguf");
        string png = Path.Combine(Dir, "moon-630x470.png");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), "Inkling-2-Small cut GGUF, mmproj or test image not available");
        var slot = Env.Vulkan() ?? Env.Cpu();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Describe this image.")])], addGenerationPrompt: true);
        Assert.Contains("<|content_image|><|unused_200054|><|end_message|>", prompt);

        var tokens = model.Tokenizer.Encode(prompt, addSpecial: false, parseSpecial: true);
        var mm = model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal) ? multimodal : throw new InvalidOperationException();
        var assembled = mm.Assemble(new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [var id] ? id : null),
            tokens, [vision.Preprocess(image)], 0);
        Assert.Equal(tokens.Length - 1 + 192, assembled.Length);
        int first = Array.FindIndex(assembled.ImageIndex, i => i >= 0);
        Assert.Equal(model.Tokenizer.Encode("<|content_image|>", addSpecial: false, parseSpecial: true).Single(), assembled.Tokens[first - 1]);

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var generated = new Generator(session, model.Tokenizer, vision)
            .Generate(prompt, [image], new TextGenerationOptions { MaxTokens = 4, Sampling = SamplingOptions.Greedy }).ToList();
        Assert.Equal(4, generated.Count);
    }

    // int32 rows, int32 width, rows × width float32.
    private static float[] Read(string path, int width)
    {
        using var file = File.OpenRead(path);
        using var reader = new BinaryReader(file);
        int rows = reader.ReadInt32();
        Assert.Equal((192, width), (rows, reader.ReadInt32()));
        var values = new float[rows * width];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = reader.ReadSingle();
        }

        return values;
    }
}
