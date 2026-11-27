using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// MiniCPM-V 4.6 (openbmb/MiniCPM-V-4.6-gguf: the F16 Qwen3.5 text model and the f16 <c>minicpmv4_6</c> mmproj, SigLIP-400M with the ViT merger) on
/// llama.cpp's moon-landing test image resized with Pillow bicubic to 448×448 (the overview alone, 64 tokens) and 896×448 (a 616×336 overview and
/// a 1×2 slice grid of 448-pixel slices, 66 + 2·64 tokens; and, against transformers only, 700×448: a resized overview and slices), through the model's chat template with thinking off (its default; the empty
/// <c>&lt;think&gt;</c> block): 64 greedy tokens against llama-mtmd-cli (llama.cpp HEAD a07831a, CPU, <c>--temp 0 -n 64 --jinja</c> with the
/// template's <c>enable_thinking</c> forced off, as llama.cpp turns it on) and against transformers in float32 on the mmproj's own weights
/// (minicpmv_reference.py <c>--mmproj</c>; reference-moon-*.json next to the GGUFs). llama.cpp, transformers and the engine give the same 64
/// tokens. Skipped without the files (moon-448x448.png and moon-896x448.png next to the GGUFs in ~/models/gguf/MiniCPM-V-4.6; see
/// docs/model-support.md section 7).
/// </summary>
public class MiniCpmVVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/MiniCPM-V-4.6");

    // llama-mtmd-cli's 64 tokens per image (F16 text model and f16 mmproj).
    private const string Single = "The image is of a newspaper front page titled \"The New York Times.\" The main headline reads \"MEN WALK ON MOON,\" with a sub-headline stating \"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG.\" Below the headlines, there's a large photograph showing what";
    private const string Tiled = "The image shows the front page of *The New York Times*, dated New York, Monday, July 21, 1969. The headline reads **\"MEN WALK ON MOON\"**, followed by the subheading **\"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PL";

    private static LlmModel Load(bool gpu)
    {
        string gguf = Path.Combine(Dir, "MiniCPM-V-4_6-F16.gguf");
        string mmproj = Path.Combine(Dir, "mmproj-model-f16.gguf");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj), "MiniCPM-V 4.6 F16 GGUF or mmproj not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return LlmModel.Load(TestHost.Loader, gguf, new LlmLoadOptions
        {
            Devices = [slot!], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        });
    }

    /// <summary>
    /// The image embeddings of every view, the prompt layout (the processor's expanded ids), the prompt's top logits and the 64-token greedy continuation
    /// against transformers.
    /// </summary>
    [Theory]
    [InlineData("448x448", false)]
    [InlineData("448x448", true)]
    [InlineData("896x448", false)]
    [InlineData("896x448", true)]
    [InlineData("700x448", false)]
    [InlineData("700x448", true)]
    public void MiniCpmV_4_6_f16_matches_transformers(string size, bool gpu)
    {
        string png = Path.Combine(Dir, $"moon-{size}.png");
        string refPath = Path.Combine(Dir, $"reference-moon-{size}.json");
        Assert.SkipUnless(File.Exists(png) && File.Exists(refPath), $"moon-{size}.png or its reference not available");
        using var model = Load(gpu);
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
        var r = doc.RootElement;
        using var vision = model.CreateVisionEncoder();
        var image = vision.Preprocess(PngCodec.Read(png));
        Assert.Equal(r.GetProperty("image_tokens").GetInt32(), image.TokenCount);
        var embeddings = vision.Encode(image);
        var expected = r.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"MiniCPM-V 4.6 f16 {size} ({(gpu ? "Vulkan" : "CPU")}): embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        // Unresized views match to ~2e-5 on the CPU. A resized view differs from Pillow in a few rounding ties (one 8-bit step on ~0.1 % of the
        // values), which the SigLIP tower turns into ~2e-3 (transformers itself moves by 3e-3 on such pixels); the GPU's reduced-precision
        // accumulation adds ~3e-3 per view.
        Assert.True(rms < (gpu ? 1.5e-2 : 5e-3), $"embeddings relative rms {rms}");

        string text = "<|im_start|>user\n" + vision.Parameters.ImageToken + "Describe this image.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        var ids = model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
        var mm = model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal) ? multimodal : throw new InvalidOperationException("no multimodal assembly");
        var prompt = mm.Assemble(new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [int one] ? (int?)one : null),
            ids, [image], 0);
        var hf = r.GetProperty("expanded_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int imagePad = model.Tokenizer.Encode(vision.Parameters.ImageToken, addSpecial: false, parseSpecial: true)[0];
        Assert.Equal(hf, prompt.Tokens.Select((t, i) => prompt.ImageIndex[i] >= 0 ? imagePad : t).ToArray());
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
    public void MiniCpmV_4_6_describes_the_test_image_like_llama_cpp(string file, bool gpu)
    {
        string png = Path.Combine(Dir, file);
        Assert.SkipUnless(File.Exists(png), $"{file} not available");
        using var model = Load(gpu);
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        var pre = vision.Preprocess(image);
        bool sliced = image.Width > image.Height;
        // 64 tokens per 448-pixel view; the wide image's overview is 616×336 (11×6 tokens), then two slices.
        Assert.Equal(sliced ? 66 + 2 * 64 : 64, pre.TokenCount);
        Assert.Equal(sliced ? 2 : 0, pre.TileColumns);

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // The GGUF's template takes the image marker in the text: right before it, where llama-mtmd-cli puts its marker; thinking off.
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new GenerationOptions { MaxNewTokens = 64, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"MiniCPM-V 4.6 {file} ({(gpu ? "Vulkan" : "CPU")}): {text.ReplaceLineEndings(" ")}");
        Assert.Equal(sliced ? Tiled : Single, text);
    }
}
