using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;
using Sharplight.Tests;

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
        Assert.SkipWhen(slot is null, "no GPU device");
        string where = gpu ? TestGpu.ProviderName : "CPU";
        using var doc = JsonDocument.Parse(File.ReadAllBytes(refJson));
        var r = doc.RootElement;

        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [slot!], ContextLength = 2048 }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        var img = PngCodec.Read(png);
        var pre = vision.Preprocess(img);
        Assert.Equal(tokens, pre.TokenCount);
        Assert.Equal(r.GetProperty("image_tokens").GetInt32(), pre.TokenCount);
        var embeddings = vision.Encode(pre);
        var expected = Read(refBin, pre.TokenCount, vision.EmbeddingSize);
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        float range = expected.Max(MathF.Abs);
        Console.Error.WriteLine($"{name} ({where}): embeddings max |diff| {maxAbs:E2} of range {range:F2}, relative rms {rms:E2}");
        // Measured on the RTX 4090 (#286): 4.9e-3 (Vulkan) and 2.7e-3 (CUDA) at most; on the RTX PRO 6000 (#498) 6.3e-3 and 4.2e-3; the CPU 1.3e-5.
        Assert.True(rms < (gpu ? 1e-2 : 1e-3), $"embeddings relative rms {rms}");

        // The processor's chat template text (one [IMG] placeholder), rendered with the tokenizer's BOS as the serving path does. Ministral's
        // default system prompt names today and yesterday (strftime_now): the clock is the day the reference was made.
        string expectedPrompt = r.GetProperty("prompt_text").GetString()!;
        var environment = ChatTemplate.CreateDefaultEnvironment();
        if (Regex.Match(expectedPrompt, @"The current date is (\d{4}-\d{2}-\d{2})") is { Success: true } date)
        {
            var day = DateTime.Parse(date.Groups[1].Value, CultureInfo.InvariantCulture);
            environment.Clock = () => day;
        }

        string prompt = new ChatTemplate(model.ChatTemplate!, "<s>", "</s>", environment).Render(
            [new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Describe this image.")])], addGenerationPrompt: true);
        Assert.Equal(expectedPrompt, prompt);

        // The whole model runs on the GPU if it fits (pixtral-12b needs 23 GiB plus the tower: not on a 24 GB card). Only then the layers
        // without room go to the CPU; the first attempt has no fallback, so that an operator the GPU lacks is an error, not a CPU segment.
        LlmModel? offloaded = null;
        InferenceSession session;
        try
        {
            session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        }
        catch (InsufficientMemoryException error) when (!gpu)
        {
            // The CPU reads the mapped weights in place, but they still have to fit the host's physical memory, which a control group's limit
            // bounds: the nightly runs this suite under MemoryMax=24G (tools/nightly/run.py), less than pixtral-12b's 23 GiB plus reserve (#1129).
            const double GiB = 1024.0 * 1024 * 1024;
            Assert.Skip($"{name} (CPU): {error.Message} Host memory for this process: {slot!.Device.Info.TotalMemory / GiB:F1} GiB total, "
                + $"{slot.Device.AvailableMemory / GiB:F1} GiB available (a cgroup limit bounds both).");
            return;
        }
        catch (InsufficientMemoryException error) when (gpu)
        {
            Console.Error.WriteLine($"{name} ({where}): {error.Message} Offloading the rest to the CPU.");
            offloaded = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [slot!], Fallback = Env.Cpu(), ContextLength = 2048 }, cancellationToken: TestContext.Current.CancellationToken));
            try
            {
                session = offloaded.CreateSession(WellKnown.DecodeMultimodalGraph);
                Console.Error.WriteLine($"{name} ({where}): {session.Compiled.Plan.Describe()}");
            }
            catch
            {
                offloaded.Dispose();
                throw;
            }
        }

        using var owner = offloaded;
        using var ownedSession = session;
        var gen = new Generator(session, model.Tokenizer, vision);
        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var margins = r.GetProperty("greedy_margins").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var runnerUp = r.GetProperty("greedy_runner_up").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var ids = gen.Generate(prompt, [img], new TextGenerationOptions { MaxTokens = greedy.Length, Sampling = SamplingOptions.Greedy })
            .Select(t => t.Id).ToArray();
        Console.Error.WriteLine($"{name} ({where}): {model.Tokenizer.Decode(ids).ReplaceLineEndings(" ")}");

        // A near tie of the reference (bf16 weights, but float32 sums in another order) may flip; the continuations part there.
        int k = Enumerable.Range(0, greedy.Length).FirstOrDefault(i => i >= ids.Length || ids[i] != greedy[i], greedy.Length);
        if (k < greedy.Length && k < ids.Length && margins[k] < (gpu ? 0.1f : 0.05f) && ids[k] == runnerUp[k])
        {
            Console.Error.WriteLine($"{name}: greedy step {k} takes the runner-up {ids[k]} of a near tie (margin {margins[k]})");
        }
        else
        {
            Assert.Equal(greedy, ids);
        }

        Console.Error.WriteLine($"{name} ({where}): {k} of {greedy.Length} greedy tokens equal{(k < greedy.Length ? $", margin {margins[k]} at step {k}" : "")}");

        // The references' margins below 0.1 are all at step 29 or later (0.006 at pixtral-12b's step 44), and no provider flipped one (#286).
        Assert.True(k >= 16, $"greedy differs at step {k}");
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
