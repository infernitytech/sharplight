using System.Text;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;
using Sharplight.Tensors;

namespace Sharplight.Vision.Tests;

/// <summary>
/// LFM3-VL-2B (LiquidAI/LFM3-VL-2B-GGUF: the F16 and Q8_0 text models and the F16 <c>lfm3vl</c> mmproj) on llama.cpp's moon-landing test image
/// resized to 640×480 (a multiple of patch 16 · merge 2 within the processor's pixel bounds, so the smart resize keeps it; 20 × 15 = 300 image rows):
/// the tower's embeddings, the logits of text-only prompts (one longer than the 256-row sliding window), of the image prompt and of 64 teacher-forced
/// steps (f32 KV cache) against the release's own transformers code in fp32 on the released safetensors, and 64 greedy tokens of the chat prompt (the
/// model's template with its defaults: BOS, the image, "Describe this image.", thinking on; default f16 KV cache) equal to that reference for the F16
/// and the Q8_0 file, plus llama-mtmd-cli's prefix (llama.cpp HEAD ed2153e70, CPU, <c>--temp 0 -n 64 --jinja</c>). The reference is
/// <c>reference_moon.json</c> from tools/lfm3vl_reference.py in ~/models/hf/LFM3-VL-2B; skipped without the files (moon-640x480.png next to the
/// GGUFs; see docs/model-support.md section 7).
/// </summary>
public class Lfm3VlVisionTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string Dir = Path.Combine(Home, "models/gguf/LFM3-VL-2B");
    private static readonly string RefPath = Path.Combine(Home, "models/hf/LFM3-VL-2B/reference_moon.json");

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Lfm3_vl_2b_tower_matches_transformers(bool gpu)
    {
        using var model = Load("LFM3-VL-2B-Q8_0.gguf", gpu);
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocess(PngCodec.Read(Path.Combine(Dir, "moon-640x480.png")));
        Assert.Equal(20 * 15, pre.TokenCount);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(RefPath));
        var expected = doc.RootElement.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var (maxAbs, _, rms) = Env.Compare(vision.EncodeToArray(pre), expected);
        Console.Error.WriteLine($"LFM3-VL-2B tower ({(gpu ? "Vulkan" : "CPU")}): embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < (gpu ? 5e-3 : 1e-3), $"embeddings relative rms {rms}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Lfm3_vl_2b_prompt_and_steps_match_transformers(bool gpu)
    {
        using var model = Load("LFM3-VL-2B-F16.gguf", gpu, DataType.F32);
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocess(PngCodec.Read(Path.Combine(Dir, "moon-640x480.png")));
        using var doc = JsonDocument.Parse(File.ReadAllBytes(RefPath));
        var r = doc.RootElement;
        foreach (var textOnly in new[] { r.GetProperty("text_only"), r.GetProperty("text_long") })
        {
            using var plain = model.CreateSession();
            // The text model alone, on a text-only chat prompt.
            var plainLogits = plain.Process(textOnly.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray());
            var plainIds = textOnly.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var plainValues = textOnly.GetProperty("logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            Console.Error.WriteLine($"LFM3-VL-2B ({(gpu ? "Vulkan" : "CPU")}) text only ({textOnly.GetProperty("prompt_ids").GetArrayLength()} tokens): top-10 logits max |diff| {plainIds.Select((id, i) => Math.Abs(plainLogits[id] - plainValues[i])).Max():F4} [{string.Join(", ", plainIds.Take(5).Select(id => plainLogits[id].ToString("F4")))}]");
        }

        // The processor's prompt with one placeholder per image (the runtime expands it).
        int imageId = model.Tokenizer.Encode("<|image|>", addSpecial: false, parseSpecial: true).Single();
        var expanded = r.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var promptIds = expanded.Where((t, i) => t != imageId || i == 0 || expanded[i - 1] != imageId).ToArray();
        Assert.True(model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal));
        var mm = multimodal.Assemble(new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [var id] ? id : null),
            promptIds, [pre], 0);
        Assert.Equal(expanded.Length, mm.Length);
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var logits = session.Process(mm, [vision.EncodeToArray(pre)]);
        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var steps = r.GetProperty("steps").EnumerateArray().ToArray();
        float worst = 0;
        for (int k = 0; k < steps.Length; k++)
        {
            // Teacher-forced: the prompt's last row, then the reference's greedy tokens one by one.
            var ids = steps[k].GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var values = steps[k].GetProperty("logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            float diff = ids.Select((id, i) => Math.Abs(logits[id] - values[i])).Max();
            worst = Math.Max(worst, diff);
            Console.Error.WriteLine($"LFM3-VL-2B ({(gpu ? "Vulkan" : "CPU")}) step {k}: top-10 logits max |diff| {diff:F4}");
            if (k < greedy.Length)
            {
                logits = session.Process([greedy[k]]);
            }
        }

        Assert.True(worst < (gpu ? 0.15f : 0.05f), $"logits differ by {worst}");
    }

    [Theory]
    [InlineData("LFM3-VL-2B-F16.gguf", false)]
    [InlineData("LFM3-VL-2B-F16.gguf", true)]
    [InlineData("LFM3-VL-2B-Q8_0.gguf", false)]
    [InlineData("LFM3-VL-2B-Q8_0.gguf", true)]
    public void Lfm3_vl_2b_describes_the_test_image_like_the_references(string file, bool gpu)
    {
        using var model = Load(file, gpu);
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(Path.Combine(Dir, "moon-640x480.png"));
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // The template writes <|startoftext|> itself (bos_token), as transformers' processor and llama.cpp render it; the serving path passes it too.
        var prompt = new ChatTemplate(model.ChatTemplate!, model.Tokenizer.TokenString(model.Tokenizer.BosId!.Value), "").Render(
            [new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Describe this image.")])], addGenerationPrompt: true);
        var ids = new List<int>();
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = 64, Sampling = SamplingOptions.Greedy }))
        {
            ids.Add(t.Id);
            sb.Append(t.Text);
        }

        Console.Error.WriteLine($"LFM3-VL-2B {file} ({(gpu ? "Vulkan" : "CPU")}): {sb.ToString().ReplaceLineEndings(" ")}");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(RefPath));
        Assert.Equal(doc.RootElement.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()), ids);
        Assert.StartsWith(LlamaCppPrefix, sb.ToString(), StringComparison.Ordinal);
    }

    // llama-mtmd-cli's output (Q8_0 and F16; without the newline it prints first) up to where it leaves the release code's greedy path: it goes on with
    // ", laid flat against a white background" where the reference prefers "." by more than 0.6 logits.
    private const string LlamaCppPrefix = "The user wants a description of this image. Let me look carefully and reduce uncertainty about what's actually present.\n\n"
        + "It's a photograph of a newspaper front page";

    private static LlmModel Load(string file, bool gpu, DataType? kvCache = null)
    {
        string gguf = Path.Combine(Dir, file);
        string mmproj = Path.Combine(Dir, "mmproj-LFM3-VL-2B-F16.gguf");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(Path.Combine(Dir, "moon-640x480.png")) && File.Exists(RefPath),
            $"LFM3-VL-2B {file}, the mmproj, moon-640x480.png or reference_moon.json not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = gguf, Devices = [slot!], ContextLength = 2048, KvCacheType = kvCache, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj } }));
    }
}
