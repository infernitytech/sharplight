using System.Text;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// LiquidAI/LFM3-VL-2B read from its Hugging Face safetensors (bf16, <c>lfm3_vl</c>, #155) against <c>reference_moon.json</c>
/// (tools/lfm3vl_reference.py: the release's remote code in float32 on the same weights; see <see cref="Lfm3VlVisionTests"/> for the GGUF
/// side): the tower's embeddings of llama.cpp's moon-landing image and the greedy description of the chat prompt. Skipped without
/// ~/models/hf/LFM3-VL-2B/model.safetensors, reference_moon.json or ~/models/gguf/LFM3-VL-2B/moon-640x480.png.
/// </summary>
public class Lfm3VlCheckpointTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string Dir = Path.Combine(Home, "models/hf/LFM3-VL-2B");
    private static readonly string RefPath = Path.Combine(Dir, "reference_moon.json");
    private static readonly string ImagePath = Path.Combine(Home, "models/gguf/LFM3-VL-2B/moon-640x480.png");

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Lfm3_vl_2b_safetensors_tower_matches_transformers(bool gpu)
    {
        using var model = Load(gpu);
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocess(PngCodec.Read(ImagePath));
        Assert.Equal(20 * 15, pre.TokenCount);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(RefPath));
        var expected = doc.RootElement.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var (maxAbs, _, rms) = Env.Compare(vision.EncodeToArray(pre), expected);
        Console.Error.WriteLine($"LFM3-VL-2B safetensors tower ({(gpu ? "Vulkan" : "CPU")}): embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < (gpu ? 5e-3 : 1e-3), $"embeddings relative rms {rms}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Lfm3_vl_2b_safetensors_describe_the_test_image_like_the_reference(bool gpu)
    {
        using var model = Load(gpu);
        using var vision = model.CreateVisionEncoder();
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // The template writes <|startoftext|> itself (bos_token), as transformers' processor renders it.
        var prompt = new ChatTemplate(model.ChatTemplate!, model.Tokenizer.TokenString(model.Tokenizer.BosId!.Value), "").Render(
            [new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Describe this image.")])], addGenerationPrompt: true);
        var ids = new List<int>();
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [PngCodec.Read(ImagePath)], new TextGenerationOptions { MaxTokens = 64, Sampling = SamplingOptions.Greedy }))
        {
            ids.Add(t.Id);
            sb.Append(t.Text);
        }

        Console.Error.WriteLine($"LFM3-VL-2B safetensors ({(gpu ? "Vulkan" : "CPU")}): {sb.ToString().ReplaceLineEndings(" ")}");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(RefPath));
        Assert.Equal(doc.RootElement.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()), ids);
    }

    private static LlmModel Load(bool gpu)
    {
        Assert.SkipUnless(File.Exists(Path.Combine(Dir, "model.safetensors")) && File.Exists(RefPath) && File.Exists(ImagePath),
            "LFM3-VL-2B safetensors, reference_moon.json or moon-640x480.png not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Dir, Devices = [slot!], ContextLength = 2048 }));
    }
}
