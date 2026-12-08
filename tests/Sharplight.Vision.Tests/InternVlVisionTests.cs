using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// InternVL3-1B-Instruct (ggml-org/InternVL3-1B-Instruct-GGUF: the f16 Qwen2 text model and the f16 <c>internvl</c> mmproj, InternViT-300M) on llama.cpp's
/// moon-landing test image resized with Pillow bicubic to 448×448 (one view) and 896×448 (a 2×1 tile grid plus the thumbnail; the tiling of
/// llama.cpp and the model agree there), through the model's chat template with its default system prompt: 64 greedy tokens against
/// llama-mtmd-cli (llama.cpp HEAD a07831a, CPU, <c>--temp 0 -n 64 --jinja</c>). Skipped without the files (moon-448x448.png and moon-896x448.png
/// next to the GGUFs; see docs/model-support.md section 7). llama.cpp, transformers on the files' weights and the engine give the same 64 tokens there;
/// with the Q8_0 text model llama.cpp's 8-bit activations move a near-tie after ~15 tokens, so the Q8_0 file is not compared token for token.
/// </summary>
public class InternVlVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/InternVL3-1B-Instruct");

    // llama-mtmd-cli's 64 tokens per image (f16 text model and mmproj).
    private const string Single = "The image is a vintage newspaper clipping from The New York Times. It features the headline \"MEN WALK ON MOON\" in bold, capital letters. Below the headline, there is a subheading that reads \"Astronauts land on plain; collect rocks, plant flag.\" The article includes a black and";
    private const string Tiled = "The image shows a vintage newspaper clipping from The New York Times. The headline reads, \"MEN WALK ON MOON,\" followed by a subheadline, \"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG.\" The article discusses the discovery of rocks and a plant flag on the";

    /// <summary>
    /// The f16 text GGUF and f16 mmproj (the release's bf16 weights, exact in f16) against transformers in float32 (internvl_reference.py on
    /// OpenGVLab/InternVL3-1B-hf with the GGUF files' own weights loaded, <c>--gguf</c> / <c>--mmproj</c>; reference-moon-*.json next to the GGUFs):
    /// the image embeddings of every view, the prompt's top logits and the 64-token greedy continuation.
    /// </summary>
    [Theory]
    [InlineData("448x448", false)]
    [InlineData("448x448", true)]
    [InlineData("896x448", false)]
    [InlineData("896x448", true)]
    public void InternVl3_1b_f16_matches_transformers(string size, bool gpu)
    {
        string gguf = Path.Combine(Dir, "InternVL3-1B-Instruct-f16.gguf");
        string mmproj = Path.Combine(Dir, "mmproj-InternVL3-1B-Instruct-f16.gguf");
        string png = Path.Combine(Dir, $"moon-{size}.png");
        string refPath = Path.Combine(Dir, $"reference-moon-{size}.json");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png) && File.Exists(refPath), $"InternVL3-1B-Instruct f16 GGUF, mmproj, moon-{size}.png or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        CheckAgainstReference(model, png, refPath, $"InternVL3 1B f16 {size}", gpu);
    }

    /// <summary>
    /// OpenGVLab/InternVL3-1B-hf read from its safetensors (<c>InternVLForConditionalGeneration</c>, bf16, #137; its own untied <c>lm_head</c>) against
    /// transformers in float32 on the same checkpoint (internvl_reference.py without <c>--gguf</c> / <c>--mmproj</c>, the model's tiling; moon-*.png
    /// and reference-moon-*.json in the checkpoint directory): the image embeddings, the prompt's top logits and 64 greedy tokens.
    /// </summary>
    [Theory]
    [InlineData("448x448", false)]
    [InlineData("448x448", true)]
    [InlineData("896x448", false)]
    [InlineData("896x448", true)]
    public void InternVl3_1b_hf_safetensors_match_transformers(string size, bool gpu)
    {
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/InternVL3-1B-hf");
        string png = Path.Combine(dir, $"moon-{size}.png");
        string refPath = Path.Combine(dir, $"reference-moon-{size}.json");
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "model.safetensors")) && File.Exists(png) && File.Exists(refPath), $"InternVL3-1B-hf, moon-{size}.png or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [slot!], ContextLength = 2048 }, cancellationToken: TestContext.Current.CancellationToken));
        CheckAgainstReference(model, png, refPath, $"InternVL3 1B hf {size}", gpu);
    }

    // The image embeddings of every view, the top logits of the prompt (the Qwen2 template with its default system prompt) and the greedy
    // continuation against an internvl_reference.py file.
    private static void CheckAgainstReference(LlmModel model, string png, string refPath, string label, bool gpu)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
        var r = doc.RootElement;
        using var vision = model.CreateVisionEncoder();
        var image = vision.Preprocess(PngCodec.Read(png));
        Assert.Equal(r.GetProperty("image_tokens").GetInt32(), image.TokenCount);
        var embeddings = vision.EncodeToArray(image);
        var expected = r.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"{label} ({(gpu ? "Vulkan" : "CPU")}): embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < (gpu ? 5e-3 : 1e-3), $"embeddings relative rms {rms}");

        string text = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            + vision.Parameters.ImageToken + "Describe this image.<|im_end|>\n<|im_start|>assistant\n";
        var ids = model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
        var mm = model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal) ? multimodal : throw new InvalidOperationException("no multimodal assembly");
        var prompt = mm.Assemble(new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [int one] ? (int?)one : null),
            ids, [image], 0);
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var logits = session.Process(prompt, [embeddings]);
        var topIds = r.GetProperty("top_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var topLogits = r.GetProperty("top_logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < 5; i++)
        {
            Console.Error.WriteLine($"  logit {topIds[i]}: {logits[topIds[i]]:F4} vs {topLogits[i]:F4}");
            Assert.True(Math.Abs(logits[topIds[i]] - topLogits[i]) < 0.15f, $"logit {topIds[i]}: {logits[topIds[i]]} vs {topLogits[i]}");
        }

        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var ours = new List<int>();
        int next = Enumerable.Range(0, logits.Length).MaxBy(i => logits[i]);
        while (ours.Count < greedy.Length)
        {
            ours.Add(next);
            var l = session.Process([next]);
            next = Enumerable.Range(0, l.Length).MaxBy(i => l[i]);
        }

        Console.Error.WriteLine($"  greedy: {model.Tokenizer.Decode([.. ours])}");
        Assert.Equal(greedy, ours.ToArray());
    }

    [Theory]
    [InlineData("moon-448x448.png", false)]
    [InlineData("moon-448x448.png", true)]
    [InlineData("moon-896x448.png", false)]
    [InlineData("moon-896x448.png", true)]
    public void InternVl3_1b_describes_the_test_image_like_llama_cpp(string file, bool gpu)
    {
        string gguf = Path.Combine(Dir, "InternVL3-1B-Instruct-f16.gguf");
        string mmproj = Path.Combine(Dir, "mmproj-InternVL3-1B-Instruct-f16.gguf");
        string png = Path.Combine(Dir, file);
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), $"InternVL3-1B-Instruct GGUF, mmproj or {file} not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        var pre = vision.Preprocess(image);
        bool tiled = image.Width > image.Height;
        // 256 tokens per 448-pixel view: one view, or two tiles and the thumbnail.
        Assert.Equal(tiled ? 3 * 256 : 256, pre.TokenCount);
        Assert.Equal(tiled ? 2 : 0, pre.TileColumns);

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // The GGUF's template (Qwen2's) takes text content only: the image token goes right before the text, where llama-mtmd-cli puts its marker.
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = 64, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"InternVL3 1B {file} ({(gpu ? "Vulkan" : "CPU")}): {text.ReplaceLineEndings(" ")}");
        Assert.Equal(tiled ? Tiled : Single, text);
    }
    /// <summary>
    /// The serving path (<see cref="ModelService"/>, as the OpenAI / Anthropic APIs and Studio use it) with an image part and a text part: the
    /// GGUF's chatml template takes string content only, so the parts are flattened with the image token before the text (#136) and the
    /// answer equals llama-mtmd-cli's.
    /// </summary>
    [Fact]
    public async Task InternVl3_1b_image_parts_through_the_chat_service_match_llama_cpp()
    {
        string gguf = Path.Combine(Dir, "InternVL3-1B-Instruct-f16.gguf");
        string mmproj = Path.Combine(Dir, "mmproj-InternVL3-1B-Instruct-f16.gguf");
        string png = Path.Combine(Dir, "moon-448x448.png");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), "InternVL3-1B-Instruct GGUF, mmproj or moon-448x448.png not available");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [Env.Cpu()], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.False(new ChatTemplate(model.ChatTemplate!, "", "").TakesImageParts);
        using var vision = model.CreateVisionEncoder();
        using var images = new ImagePrompts(vision, model.Tokenizer);
        using var engine = new SequentialEngine([model.CreateBatchDecoder(mediaInput: true)], model.Tokenizer, new ChatModelOptions());
        var service = new ModelService(engine, model.ChatTemplate, new ModelServiceOptions { ModelName = "internvl3" }, images);
        var request = new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: [new ChatPart("image", Image: new ImageData(File.ReadAllBytes(png), "image/png", null)), new ChatPart("text", "Describe this image.")])],
            Sampling = SamplingOptions.Greedy, MaxTokens = 64,
        };
        var result = await service.Submit(request, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(Single, result.Choices[0].Text);
    }
}
