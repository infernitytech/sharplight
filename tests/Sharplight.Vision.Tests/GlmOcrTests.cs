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
/// GLM-OCR (<c>zai-org/GLM-OCR</c>: CogViT-style tower with query / key norms and a GLM decoder; its multi-token-prediction layer is the draft head of Sharplight Server's speculative decoding) as an image-to-text model,
/// against transformers (<c>tools/glm-ocr-reference.py</c> writes <c>sharplight-sample.png</c> and <c>sharplight-reference.json</c> next to the checkpoint): the
/// greedy text of "Text Recognition:" must be exactly the reference's. Skipped when the checkpoint or its reference is not present.
/// </summary>
public class GlmOcrTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/vision-r10/glm-ocr");

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void Greedy_text_matches_transformers(bool gpu, bool package)
    {
        string refPath = Path.Combine(Dir, "sharplight-reference.json");
        Assert.SkipUnless(File.Exists(refPath) && File.Exists(Path.Combine(Dir, "model.safetensors")), "GLM-OCR or its reference is not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        var reference = JsonDocument.Parse(File.ReadAllText(refPath)).RootElement;
        string expected = reference.GetProperty("text").GetString()!;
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

            Check(path, slot!, gpu, package, expected, image);
        }
        finally
        {
            if (Directory.Exists(scratch))
            {
                Directory.Delete(scratch, recursive: true);
            }
        }
    }

    /// <summary>The same model behind <see cref="ITextRecognizer"/>: "text" (the default) is the reference's greedy text, "formula" and "table" its answers to the other prompts.</summary>
    [Theory]
    [InlineData(false, 64)]
    [InlineData(true, 64)]
    public async Task Recognizer_tasks_match_transformers(bool gpu, int maxTokens)
    {
        string refPath = Path.Combine(Dir, "sharplight-reference.json");
        Assert.SkipUnless(File.Exists(refPath) && File.Exists(Path.Combine(Dir, "model.safetensors")), "GLM-OCR or its reference is not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        var reference = JsonDocument.Parse(File.ReadAllText(refPath)).RootElement;
        Assert.SkipUnless(reference.TryGetProperty("tasks", out var tasks), "the reference has no other tasks (rerun tools/glm-ocr-reference.py)");
        var image = PngCodec.Read(Path.Combine(Dir, "sharplight-sample.png"));
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Dir, Devices = [slot!], ContextLength = 1024 }, TestContext.Current.CancellationToken);
        using var recognizer = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
        Assert.Equal(["text", "formula", "table"], recognizer.Modes);
        var options = new TextRecognitionOptions { MaxTokens = maxTokens };
        var plain = await recognizer.RecognizeAsync(image, options, TestContext.Current.CancellationToken);
        Assert.Equal(reference.GetProperty("text").GetString()!.Trim(), plain.Text);
        foreach (var name in new[] { "formula", "table" })
        {
            var result = await recognizer.RecognizeAsync(image, options with { Mode = name }, TestContext.Current.CancellationToken);
            Assert.Equal(tasks.GetProperty(name).GetString()!.Trim(), result.Text);
        }
    }

    /// <summary>ggml-org/GLM-OCR-GGUF's text file and mmproj (#969), the references beside them or in the HF checkpoint's folder.</summary>
    private static readonly string GgufDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/GLM-OCR-GGUF");

    /// <summary>
    /// #969: the GGUF pair (Q8_0) loads with its <c>glm4v</c> mmproj found beside the text file and reads the reference image: the same greedy text as transformers
    /// (the GGUF's chat template ends the prompt at <c>&lt;|assistant|&gt;</c> without the HF template's newline, which the model then writes itself), and its recognizer
    /// has GLM-OCR's tasks, whose "formula" and "table" answers are the reference's as well (#1050; when the reference has <c>tasks</c>).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Gguf_pair_reads_the_reference_text(bool gpu)
    {
        string gguf = Path.Combine(GgufDir, "GLM-OCR-Q8_0.gguf");
        string refDir = File.Exists(Path.Combine(GgufDir, "sharplight-reference.json")) ? GgufDir : Dir;
        string refPath = Path.Combine(refDir, "sharplight-reference.json");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(Path.Combine(GgufDir, "mmproj-GLM-OCR-Q8_0.gguf")) && File.Exists(refPath),
            "GLM-OCR-GGUF or the GLM-OCR reference is not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        var reference = JsonDocument.Parse(File.ReadAllText(refPath)).RootElement;
        var image = PngCodec.Read(Path.Combine(refDir, "sharplight-sample.png"));
        Check(gguf, slot!, gpu, package: false, reference.GetProperty("text").GetString()!.Trim(), image);

        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = gguf, Devices = [slot!], ContextLength = 1024 }, TestContext.Current.CancellationToken);
        using var recognizer = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
        Assert.Equal(["text", "formula", "table"], recognizer.Modes);
        var plain = await recognizer.RecognizeAsync(image, new TextRecognitionOptions { MaxTokens = 64 }, TestContext.Current.CancellationToken);
        Assert.Equal(reference.GetProperty("text").GetString()!.Trim(), plain.Text);
        // #1050: the Q8_0 pair's "formula" / "table" answers are the reference's (transformers, 64 new tokens) too. 65 tokens here: the newline after
        // <|assistant|> that the HF template puts into the prompt is the GGUF's first generated token, so 64 would stop one token short of the
        // reference's truncated formula.
        if (reference.TryGetProperty("tasks", out var tasks))
        {
            foreach (var name in new[] { "formula", "table" })
            {
                var result = await recognizer.RecognizeAsync(image, new TextRecognitionOptions { MaxTokens = 65, Mode = name }, TestContext.Current.CancellationToken);
                Assert.Equal(tasks.GetProperty(name).GetString()!.Trim(), result.Text);
            }
        }
    }

    private static void Check(string path, DeviceSlot slot, bool gpu, bool package, string expected, RgbImage image)
    {
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [slot], ContextLength = 1024 }));
        using var vision = model.CreateVisionEncoder();
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        var template = new ChatTemplate(model.ChatTemplate!, "", "");
        var prompt = template.Render([new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Text Recognition:")])], addGenerationPrompt: true,
            new Dictionary<string, object?>());
        var sb = new StringBuilder();
        var ids = new List<int>();
        foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = 64, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
            ids.Add(t.Id);
        }

        TestContext.Current.SendDiagnosticMessage($"{(gpu ? "Vulkan" : "CPU")}{(package ? " (.slm)" : "")}: '{sb}' (reference '{expected}')");
        Assert.Equal(expected, sb.ToString().Trim());
    }
}
