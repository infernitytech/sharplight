using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Google's gemma-4-E4B-it-qat-q4_0-gguf (<c>gemma-4-E4B_q4_0-it.gguf</c> with <c>gemma-4-E4B-it-mmproj.gguf</c>, the catalog variant and its
/// mmproj companion since #2080): Google's mmproj is a BF16 <c>gemma4v</c> tower (with a <c>gemma4a</c> audio half) like unsloth's F16 one
/// (<see cref="Gemma4E4bVisionTests"/>), not the encoder-free <c>gemma4uv</c> of the 12B QAT file. On llama.cpp's moon-landing image at 912×672
/// (266 rows), 48 greedy tokens of the chat-template prompt against libmtmd's (tests/Sharplight.Families.Tests/tools/mtmd_greedy.c, llama.cpp
/// ed2153e70, CPU, on <c>&lt;|turn&gt;user\n&lt;__media__&gt;Describe this image.&lt;turn|&gt;\n&lt;|turn&gt;model\n</c>): teacher-forced on
/// libmtmd's ids (each step's reference token within <see cref="TieBound"/> of the best logit), and the free-running text up to its first
/// divergence, which must be such a near tie. Skipped without the files in models/gguf/gemma-4-E4B-it-qat-q4_0 (with <c>moon-912x672.png</c>).
/// </summary>
public class Gemma4E4bQatVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/gemma-4-E4B-it-qat-q4_0");
    private static readonly string Gguf = Path.Combine(Dir, "gemma-4-E4B_q4_0-it.gguf");
    private static readonly string Mmproj = Path.Combine(Dir, "gemma-4-E4B-it-mmproj.gguf");
    private static readonly string Png = Path.Combine(Dir, "moon-912x672.png");

    // mtmd_greedy's 48 tokens (llama.cpp ed2153e70, CPU).
    private const string Expected = "This is a photograph of the front page of **The New York Times** newspaper from **Monday, July 21, 1969**.\n\nThe dominant headline across the top reads: **\"MEN WALK ON MOON\"";

    // Their ids.
    private static readonly int[] ExpectedIds =
    [
        2094, 563, 496, 10807, 529, 506, 3645, 3104, 529, 5213, 818, 1799, 3773, 11922, 1018, 16985, 699, 5213, 49381, 236764, 5505, 236743, 236778,
        236770, 236764, 236743, 236770, 236819, 236825, 236819, 84750, 108, 818, 19659, 50196, 3418, 506, 1903, 20838, 236787, 5213, 236775, 44180,
        234436, 8203, 17231, 1140, 236775,
    ];

    // Largest logit deficit of a reference token allowed (a quantized-matmul flip below ~0.3 is a near tie, docs/notes/cpu-kernels.md).
    private const float TieBound = 0.3f;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_e4b_qat_describes_the_test_image_like_llama_cpp(bool gpu)
    {
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(Png), "gemma-4-E4B-it-qat-q4_0 GGUF, mmproj or moon-912x672.png not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        var device = slot!.Device.Info;
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = Gguf, Devices = [slot], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        Assert.Equal(VisionParameters.CausalImageAttention, vision.Parameters.ImageAttention);
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        Assert.Equal(Expected, model.Tokenizer.Decode(ExpectedIds));
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        Assert.EndsWith("<|turn>user\n<|image|>Describe this image.<turn|>\n<|turn>model\n", prompt);
        var image = PngCodec.Read(Png);

        // Free-running greedy through the Generator.
        var gen = new Generator(session, model.Tokenizer, vision);
        var ids = gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = ExpectedIds.Length, Sampling = SamplingOptions.Greedy }).Select(t => t.Id).ToArray();
        string text = model.Tokenizer.Decode(ids);
        Console.Error.WriteLine($"Gemma 4 E4B QAT ({device.Provider}): {text.ReplaceLineEndings(" ")}");
        int diverge = 0;
        while (diverge < ids.Length && diverge < ExpectedIds.Length && ids[diverge] == ExpectedIds[diverge])
        {
            diverge++;
        }

        Assert.True(diverge == ExpectedIds.Length || diverge < ids.Length, $"greedy text stopped after {ids.Length} tokens: {text}");

        // Teacher-forced on libmtmd's ids.
        session.Reset();
        var tokens = model.Tokenizer.Encode(vision.Parameters.WithImageTokens(prompt), addSpecial: true, parseSpecial: true);
        var pre = vision.Preprocess(image);
        Assert.Equal(266, pre.TokenCount);
        var context = new MultimodalContext(vision.Definition,
            t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [var id] ? id : null)
        {
            EncodeText = t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: false),
        };
        var assembled = vision.Multimodal!.Assemble(context, tokens, [pre], 0);
        Assert.Equal(PromptRows, assembled.Length);
        float[] logits = session.Process(assembled, [vision.EncodeToArray(pre)]);
        var deficits = new float[ExpectedIds.Length];
        var best = new int[ExpectedIds.Length];
        float divergeGap = 0;
        for (int step = 0; step < ExpectedIds.Length; step++)
        {
            best[step] = ArgMax(logits);
            deficits[step] = logits[best[step]] - logits[ExpectedIds[step]];
            if (step == diverge)
            {
                divergeGap = logits[ids[step]] - logits[ExpectedIds[step]];
            }

            if (step + 1 < ExpectedIds.Length)
            {
                logits = session.Process([ExpectedIds[step]]);
            }
        }

        int worst = Array.IndexOf(deficits, deficits.Max());
        Console.Error.WriteLine($"Gemma 4 E4B QAT ({device.Provider}) teacher-forced: {deficits.Count(d => d > 0)} of {deficits.Length} steps prefer "
            + $"another token, largest deficit {deficits[worst]:F4} at step {worst} ({model.Tokenizer.Decode([best[worst]])} over {model.Tokenizer.Decode([ExpectedIds[worst]])})");
        Assert.True(deficits[worst] <= TieBound, $"step {worst}: the reference token is {deficits[worst]} below the best logit");
        if (diverge < ExpectedIds.Length)
        {
            Console.Error.WriteLine($"  greedy diverges at step {diverge}: {model.Tokenizer.Decode([ids[diverge]])} for {model.Tokenizer.Decode([ExpectedIds[diverge]])}, "
                + $"teacher-forced logit gap {divergeGap:F4}");
            Assert.True(Math.Abs(divergeGap) <= TieBound, $"step {diverge}: greedy token {ids[diverge]} is {divergeGap} from the reference's logit");
        }
    }

    // libmtmd's prompt row count for the same prompt.
    private const int PromptRows = 281;

    private static int ArgMax(float[] logits)
    {
        int best = 0;
        for (int v = 1; v < logits.Length; v++)
        {
            if (logits[v] > logits[best])
            {
                best = v;
            }
        }

        return best;
    }
}
