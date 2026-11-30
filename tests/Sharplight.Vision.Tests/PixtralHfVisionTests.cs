using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Real Pixtral-tower checkpoints in Hugging Face format (#206) against transformers: mistral-community/pixtral-12b (<c>llava</c>, BF16, patch 16,
/// no merger, the biased LLaVA projector) on llama.cpp's moon image at 512×384 and Ministral-3-3B-Instruct-2512-BF16 (<c>mistral3</c>, patch 14,
/// 2×2 merger) on test-1.jpeg resized to 644×476; neither size is resized by the processor. The references come from
/// tests/Sharplight.Families.Tests/tools/pixtral_hf_reference.py (float32 activations on the checkpoint's bf16 weights): the image rows the
/// language model receives ([IMG_BREAK] rows included), the rendered prompt and the greedy continuation. Skipped without the checkpoint, its
/// image and reference files in ~/models/hf/&lt;model&gt; (docs/model-support.md section 7).
/// </summary>
public class PixtralHfVisionTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    [InlineData("pixtral-12b", "moon-512x384", 32 * 24 + 23, false)]
    [InlineData("pixtral-12b", "moon-512x384", 32 * 24 + 23, true)]
    [InlineData("Ministral-3-3B-Instruct-2512-BF16", "moon-644x476", 23 * 17 + 16, false)]
    [InlineData("Ministral-3-3B-Instruct-2512-BF16", "moon-644x476", 23 * 17 + 16, true)]
    public void Pixtral_hf_checkpoint_matches_transformers(string name, string image, int tokens, bool gpu)
    {
        string dir = Path.Combine(Home, "models/hf", name);
        string png = Path.Combine(dir, image + ".png");
        string refJson = Path.Combine(dir, $"reference-{image}.json");
        string refBin = Path.Combine(dir, $"reference-{image}.bin");
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "config.json")) && File.Exists(png) && File.Exists(refJson) && File.Exists(refBin),
            $"{name}, {image}.png or its references not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(refJson));
        var r = doc.RootElement;

        using var model = LlmModel.Load(TestHost.Loader, dir, new LlmLoadOptions { Devices = [slot!], ContextLength = 2048 });
        using var vision = model.CreateVisionEncoder();
        var img = PngCodec.Read(png);
        var pre = vision.Preprocess(img);
        Assert.Equal(tokens, pre.TokenCount);
        Assert.Equal(r.GetProperty("image_tokens").GetInt32(), pre.TokenCount);
        var embeddings = vision.Encode(pre);
        var expected = Read(refBin, pre.TokenCount, vision.EmbeddingSize);
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        float range = expected.Max(MathF.Abs);
        Console.Error.WriteLine($"{name} ({(gpu ? "Vulkan" : "CPU")}): embeddings max |diff| {maxAbs:E2} of range {range:F2}, relative rms {rms:E2}");
        Assert.True(rms < (gpu ? 2e-2 : 1e-3), $"embeddings relative rms {rms}");

        // The processor's chat template text (one [IMG] placeholder), rendered with the tokenizer's BOS as the serving path does.
        string prompt = new ChatTemplate(model.ChatTemplate!, "<s>", "</s>").Render(
            [new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Describe this image.")])], addGenerationPrompt: true);
        Assert.Equal(r.GetProperty("prompt_text").GetString(), prompt);

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var margins = r.GetProperty("greedy_margins").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var runnerUp = r.GetProperty("greedy_runner_up").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var ids = gen.Generate(prompt, [img], new TextGenerationOptions { MaxNewTokens = greedy.Length, Sampling = SamplingOptions.Greedy })
            .Select(t => t.Id).ToArray();
        Console.Error.WriteLine($"{name} ({(gpu ? "Vulkan" : "CPU")}): {model.Tokenizer.Decode(ids).ReplaceLineEndings(" ")}");

        // A near tie of the reference (bf16 weights, but float32 sums in another order) may flip; the continuations part there.
        int k = Enumerable.Range(0, greedy.Length).FirstOrDefault(i => i >= ids.Length || ids[i] != greedy[i], greedy.Length);
        if (k < greedy.Length && k < ids.Length && margins[k] < (gpu ? 0.3f : 0.05f) && ids[k] == runnerUp[k])
        {
            Console.Error.WriteLine($"{name}: greedy step {k} takes the runner-up {ids[k]} of a near tie (margin {margins[k]})");
        }
        else
        {
            Assert.Equal(greedy, ids);
        }

        // On the CPU the continuation has to reach that tie: the first tokens must agree.
        Assert.True(k >= (gpu ? 8 : 16), $"greedy differs at step {k}");
    }

    // int32 rows, int32 width, rows × width float32.
    private static float[] Read(string path, int rows, int width)
    {
        using var file = File.OpenRead(path);
        using var reader = new BinaryReader(file);
        Assert.Equal((rows, width), (reader.ReadInt32(), reader.ReadInt32()));
        var values = new float[rows * width];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = reader.ReadSingle();
        }

        return values;
    }
}
