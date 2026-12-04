using System.Text;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// GOT-OCR 2.0 (<c>stepfun-ai/GOT-OCR-2.0-hf</c>: SAM ViT-B tower, two stride-2 convolutions and a linear projector, Qwen2 decoder) against
/// transformers (<c>tools/got-ocr2-reference.py</c> writes <c>sharplight-sample.png</c>, <c>sharplight-reference.json</c> and
/// <c>sharplight-image-features.f32</c> next to the checkpoint in <c>~/models/vision/GOT-OCR-2.0-hf</c>): the prompt the synthesized chat template
/// renders, the projected image rows, and the greedy text of plain OCR and of <c>format=True</c>, which must be exactly the reference's.
/// Skipped when the checkpoint or its reference is not present. "GPU" is <see cref="Env.Vulkan"/>, i.e. <c>SHARPLIGHT_TEST_PROVIDER</c>.
/// </summary>
public class GotOcr2Tests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/vision/GOT-OCR-2.0-hf");
    private static readonly string RefPath = Path.Combine(Dir, "sharplight-reference.json");
    private const int ImagePad = 151859;

    private static JsonElement Reference()
    {
        Assert.SkipUnless(File.Exists(RefPath) && File.Exists(Path.Combine(Dir, "model.safetensors")), "GOT-OCR 2.0 or its reference is not available");
        return JsonDocument.Parse(File.ReadAllText(RefPath)).RootElement;
    }

    private static DeviceSlot Slot(bool gpu)
    {
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        return slot!;
    }

    /// <summary>
    /// Without assets: a <c>linear</c> two-stage tower that stretches its global view is never tiled and lays out the feature map's rows alone
    /// (no newline, no separator), whatever the image's size and aspect.
    /// </summary>
    [Theory]
    [InlineData(1024, 1024)]
    [InlineData(1700, 900)]
    [InlineData(300, 500)]
    public void Linear_tower_takes_one_stretched_view(int width, int height)
    {
        const string a = "vision.";
        var md = new Dictionary<string, object>
        {
            [a + "layer_count"] = 0, [a + "hidden_size"] = 1024, [a + "head_count"] = 1, [a + "patch_size"] = 16, [a + "out_hidden_size"] = 1024,
            [a + "sam.layer_count"] = 12, [a + "sam.hidden_size"] = 768, [a + "sam.head_count"] = 12, [a + "sam.ffn_hidden_size"] = 3072,
            [a + "sam.window"] = 14, [a + "sam.global_layers"] = new[] { 2, 5, 8, 11 }, [a + "sam.position_grid"] = 64, [a + "sam.neck_channels"] = 256,
            [a + "sam.downsample_channels"] = new[] { 512, 1024 }, [a + "sam.encoder"] = "linear", [a + "sam.global_view"] = "stretch",
            [a + "sam.min_tiles"] = 0, [a + "sam.max_tiles"] = 0, [a + "sam.global_size"] = 1024, [a + "sam.tile_size"] = 1024,
        };
        var p = VisionParameters.FromMetadata(md, a)!;
        Assert.False(p.Sam!.Tiles);
        Assert.False(p.Sam.Separator);
        Assert.False(p.Sam.Newlines);
        var rgb = new byte[3 * width * height];
        new Random(1).NextBytes(rgb);
        var image = ViewPreprocessor.Process(p, new RgbImage(width, height, rgb));
        Assert.Equal(0, image.TileColumns * image.TileRows);
        Assert.Equal(256, image.TokenCount);
        Assert.Equal(3 * 1024 * 1024, image.Patches.Length);
    }

    /// <summary>The template renders GotOcr2Processor's prompt: its ids equal the reference's with the 256 image rows as one placeholder.</summary>
    [Fact]
    public void Prompt_matches_the_processor()
    {
        var reference = Reference();
        var expected = reference.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToList();
        int first = expected.IndexOf(ImagePad);
        Assert.Equal(256, expected.Count(i => i == ImagePad));
        expected.RemoveRange(first + 1, 255);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Dir, Devices = [Env.Cpu()], ContextLength = 1024 }, TestContext.Current.CancellationToken));
        var template = new ChatTemplate(model.ChatTemplate!, "", "");
        string prompt = template.Render([new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText(" OCR: ")])], addGenerationPrompt: true,
            new Dictionary<string, object?>());
        Assert.Equal(expected, model.Tokenizer.Encode(prompt, addSpecial: false));
    }

    /// <summary>The tower's 256 projected rows of the sample page against transformers' <c>get_image_features</c> (float32 on the bf16 weights).</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Image_features_match_transformers(bool gpu)
    {
        var reference = Reference();
        var slot = Slot(gpu);
        var expected = Env.ReadFloats(Path.Combine(Dir, "sharplight-image-features.f32"));
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Dir, Devices = [slot], ContextLength = 1024 }, TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(Path.Combine(Dir, "sharplight-sample.png"));
        var pre = vision.Preprocess(image);
        Assert.Equal(256, pre.TokenCount);
        var sample = reference.GetProperty("pixel_sample").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < sample.Length; i++)
        {
            Assert.Equal(sample[i], pre.Patches[i], 1e-5f);
        }

        var actual = vision.EncodeToArray(pre);
        Assert.Equal(expected.Length, actual.Length);
        var (maxAbs, maxRel, rms) = Env.Compare(actual, expected);
        double refRms = Math.Sqrt(expected.Average(v => (double)v * v));
        TestContext.Current.SendDiagnosticMessage($"{(gpu ? "GPU" : "CPU")}: max abs {maxAbs:g3}, max rel {maxRel:g3}, rms {rms:g3} (reference rms {refRms:g3})");
        Assert.True(rms < (gpu ? 2e-3 : 1e-4) * refRms, $"rms {rms} vs reference rms {refRms}");
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void Greedy_text_matches_transformers(bool gpu, bool package)
    {
        var reference = Reference();
        var slot = Slot(gpu);
        var task = reference.GetProperty("tasks").GetProperty("text");
        var expectedIds = task.GetProperty("token_ids").EnumerateArray().Select(e => e.GetInt32()).ToList();
        var image = PngCodec.Read(Path.Combine(Dir, "sharplight-sample.png"));
        string scratch = Path.Combine(Path.GetTempPath(), "sl-slm-" + Guid.NewGuid().ToString("N"));
        try
        {
            string path = Dir;
            if (package)
            {
                Directory.CreateDirectory(scratch);
                path = Path.Combine(scratch, "model.slm");
                TestHost.Packages.Convert(Dir, path, cancellationToken: TestContext.Current.CancellationToken);
            }

            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [slot], ContextLength = 1024 }, TestContext.Current.CancellationToken));
            using var vision = model.CreateVisionEncoder();
            using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
            var gen = new Generator(session, model.Tokenizer, vision);
            var template = new ChatTemplate(model.ChatTemplate!, "", "");
            var prompt = template.Render([new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText(" OCR: ")])], addGenerationPrompt: true,
                new Dictionary<string, object?>());
            var sb = new StringBuilder();
            var ids = new List<int>();
            foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = 160, Sampling = SamplingOptions.Greedy }))
            {
                sb.Append(t.Text);
                ids.Add(t.Id);
            }

            TestContext.Current.SendDiagnosticMessage($"{(gpu ? "GPU" : "CPU")}{(package ? " (.slm)" : "")}: '{sb}'");
            // The reference ends with <|im_end|>, which the generator consumes as the end of the turn.
            Assert.Equal(expectedIds.Take(ids.Count), ids);
            Assert.Equal(task.GetProperty("text").GetString()!.Trim(), sb.ToString().Trim());
        }
        finally
        {
            if (Directory.Exists(scratch))
            {
                Directory.Delete(scratch, recursive: true);
            }
        }
    }

    /// <summary>The same model behind <see cref="ITextRecognizer"/>: "text" (the default) is plain OCR, "format" the markdown / LaTeX answer.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Recognizer_tasks_match_transformers(bool gpu)
    {
        var reference = Reference();
        var slot = Slot(gpu);
        var tasks = reference.GetProperty("tasks");
        var image = PngCodec.Read(Path.Combine(Dir, "sharplight-sample.png"));
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Dir, Devices = [slot], ContextLength = 1024 }, TestContext.Current.CancellationToken);
        using var recognizer = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
        Assert.Equal(["text", "format"], recognizer.Modes);
        var options = new TextRecognitionOptions { MaxTokens = 160 };
        var plain = await recognizer.RecognizeAsync(image, options, TestContext.Current.CancellationToken);
        Assert.Equal(tasks.GetProperty("text").GetProperty("text").GetString()!.Trim(), plain.Text);
        var formatted = await recognizer.RecognizeAsync(image, options with { Mode = "format" }, TestContext.Current.CancellationToken);
        Assert.Equal(tasks.GetProperty("format").GetProperty("text").GetString()!.Trim(), formatted.Text);
    }
}
