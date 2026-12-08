using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Google's gemma-4-12B-it-qat-q4_0-gguf (<c>gemma-4-12b-it-qat-q4_0.gguf</c> and <c>mmproj-gemma-4-12b-it-qat-q4_0.gguf</c>, the encoder-free
/// <c>gemma4uv</c> projector, issue #867) on llama.cpp's moon-landing test image resized with Pillow bicubic to 912×672 (19×14 = 266 patches of 48
/// pixels, a fixed point of the 280-token fit). The tower's embeddings against a float64 numpy port of llama.cpp's graph on the mmproj's weights
/// (tools/gemma4uv_reference.py: <c>numpy-moon-912x672.bin</c>) and against libmtmd (tests/Sharplight.Families.Tests/tools/mtmd_image_embeddings.c,
/// llama.cpp b11177, CPU: <c>reference-moon-912x672.bin</c>; its bf16 projection rounds the activations, 1.2e-3 relative rms from the numpy
/// reference), and 48 greedy tokens of the chat-template prompt against libmtmd's (mtmd_greedy.c on <c>&lt;|turn&gt;user\n&lt;__media__&gt;Describe
/// this image.&lt;turn|&gt;\n&lt;|turn&gt;model\n&lt;|channel&gt;thought\n&lt;channel|&gt;</c>, 285 prompt rows on both). Skipped without the files in
/// models/gguf/gemma-4-12b-it-qat-q4_0 (see docs/model-support.md section 8.3).
/// The greedy text has near ties (#894): step 10 ("The" / "a") is 0.19 logits apart with f32 activations, 0.12 with the AVX2 int-dot rows and
/// -0.0016 with the AVX-512 VNNI ones on the Ryzen 9950X (the text goes on with "a newspaper"; bit-identical in every process, #897) and +0.062 on
/// the AVX-512 tier without VNNI (<c>SHARPLIGHT_CPU_ISA=avx512</c>, which earlier runs mistook for process-to-process drift); steps 7, 14, 28,
/// 40 and 43 are 0.02-0.2 apart too. So the text is checked
/// teacher-forced on libmtmd's ids (each step's reference token within <see cref="TieBound"/> of the best logit), and the free-running greedy
/// text only up to its first divergence, which must be such a step.
/// </summary>
public class Gemma4UnifiedVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/gemma-4-12b-it-qat-q4_0");
    private static readonly string Gguf = Path.Combine(Dir, "gemma-4-12b-it-qat-q4_0.gguf");
    private static readonly string Mmproj = Path.Combine(Dir, "mmproj-gemma-4-12b-it-qat-q4_0.gguf");
    private static readonly string Png = Path.Combine(Dir, "moon-912x672.png");

    // mtmd_greedy's 48 tokens (llama.cpp b11177, CPU).
    private const string Expected = "A black and white photograph shows a front page of The New York Times from July 21, 1969. The headline reads \"MEN WALK ON MOON\" in large, bold letters. Below that, a subheadline";

    // Their ids (also Sharplight CPU's greedy ids with f32 activations and with the AVX2 int-dot rows).
    private static readonly int[] ExpectedIds =
    [
        236776, 2764, 532, 2173, 10807, 3831, 496, 3645, 3104, 529, 669, 1799, 3773, 11922, 699, 5505, 236743, 236778, 236770, 236764, 236743, 236770,
        236819, 236825, 236819, 236761, 669, 50196, 20838, 623, 44180, 234436, 8203, 17231, 1140, 236775, 528, 2455, 236764, 16627, 11739, 236761,
        30791, 600, 236764, 496, 1159, 94156,
    ];

    // Largest logit deficit of a reference token allowed (a CPU-only flip below ~0.3 is a near tie, CLAUDE.md "CPU quantized matmuls").
    private const float TieBound = 0.3f;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_12b_qat_tower_matches_libmtmd(bool gpu)
    {
        string numpy = Path.Combine(Dir, "numpy-moon-912x672.bin");
        string llamaCpp = Path.Combine(Dir, "reference-moon-912x672.bin");
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(Png) && File.Exists(numpy) && File.Exists(llamaCpp),
            "gemma-4-12b-it-qat-q4_0 GGUF, mmproj, test image or references not available");
        using var model = Load(gpu, out var device);
        using var vision = model.CreateVisionEncoder();
        Assert.Equal(VisionParameters.SlidingBidirectionalImageAttention, vision.Parameters.ImageAttention);
        var pre = vision.Preprocess(PngCodec.Read(Png));
        Assert.Equal(266, pre.TokenCount);
        var embeddings = vision.EncodeToArray(pre);
        // GPU bounds (#883): measured 1.5e-4 / 1.25e-3 on CUDA and Vulkan (RTX PRO 6000) and on Metal (M6, #881).
        Check(embeddings, pre.TokenCount, vision.EmbeddingSize, numpy, "numpy f64", gpu ? 1e-3 : 1e-4, device.Provider);
        Check(embeddings, pre.TokenCount, vision.EmbeddingSize, llamaCpp, "libmtmd", gpu ? 2.5e-3 : 2e-3, device.Provider);
    }

    private static void Check(float[] embeddings, int tokens, int width, string reference, string name, double bound, string provider)
    {
        using var file = File.OpenRead(reference);
        using var reader = new BinaryReader(file);
        int rows = reader.ReadInt32();
        Assert.Equal((tokens, width), (rows, reader.ReadInt32()));
        var expected = new float[rows * width];
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = reader.ReadSingle();
        }

        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"Gemma 4 12B QAT tower ({provider}) vs {name}: {rows} rows, max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < bound, $"{name}: relative rms {rms}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_12b_qat_describes_the_test_image_like_llama_cpp(bool gpu)
    {
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(Png), "gemma-4-12b-it-qat-q4_0 GGUF, mmproj or moon-912x672.png not available");
        using var model = Load(gpu, out var device);
        using var vision = model.CreateVisionEncoder();
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        Assert.Equal(Expected, model.Tokenizer.Decode(ExpectedIds));
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        Assert.EndsWith("<|turn>user\n<|image|>Describe this image.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", prompt);
        var image = PngCodec.Read(Png);

        // Free-running greedy through the Generator.
        var gen = new Generator(session, model.Tokenizer, vision);
        var ids = gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = 48, Sampling = SamplingOptions.Greedy }).Select(t => t.Id).ToArray();
        string text = model.Tokenizer.Decode(ids);
        // The CPU tier decides the near ties (#897): name it, since SHARPLIGHT_CPU_ISA may cap it below the host's.
        string tier = device.Capabilities.TryGetValue("isa", out var isa) ? $", isa {isa}" : "";
        Console.Error.WriteLine($"Gemma 4 12B QAT ({device.Provider}{tier}): {text.ReplaceLineEndings(" ")}");
        int diverge = 0;
        while (diverge < ids.Length && diverge < ExpectedIds.Length && ids[diverge] == ExpectedIds[diverge])
        {
            diverge++;
        }

        Assert.True(diverge == ExpectedIds.Length || diverge < ids.Length, $"greedy text stopped after {ids.Length} tokens: {text}");

        // Teacher-forced on libmtmd's ids: every step's reference token is the best logit or within TieBound of it, and where the greedy text
        // left the reference (same history up to there) its token and the reference's are within TieBound of each other.
        session.Reset();
        var tokens = model.Tokenizer.Encode(vision.Parameters.WithImageTokens(prompt), addSpecial: true, parseSpecial: true);
        var pre = vision.Preprocess(image);
        var context = new MultimodalContext(vision.Definition,
            t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [var id] ? id : null)
        {
            EncodeText = t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: false),
        };
        var assembled = vision.Multimodal!.Assemble(context, tokens, [pre], 0);
        Assert.Equal(285, assembled.Length);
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
        Console.Error.WriteLine($"Gemma 4 12B QAT ({device.Provider}) teacher-forced: {deficits.Count(d => d > 0)} of {deficits.Length} steps prefer "
            + $"another token, largest deficit {deficits[worst]:F4} at step {worst} ({model.Tokenizer.Decode([best[worst]])} over {model.Tokenizer.Decode([ExpectedIds[worst]])})");
        Assert.True(deficits[worst] <= TieBound, $"step {worst}: the reference token is {deficits[worst]} below the best logit");
        if (diverge < ExpectedIds.Length)
        {
            Console.Error.WriteLine($"  greedy diverges at step {diverge}: {model.Tokenizer.Decode([ids[diverge]])} for {model.Tokenizer.Decode([ExpectedIds[diverge]])}, "
                + $"teacher-forced logit gap {divergeGap:F4}");
            Assert.True(Math.Abs(divergeGap) <= TieBound, $"step {diverge}: greedy token {ids[diverge]} is {divergeGap} from the reference's logit");
        }
    }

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

    private static LlmModel Load(bool gpu, out Runtime.DeviceInfo device)
    {
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        device = slot!.Device.Info;
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = Gguf,
            Devices = [slot!], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
        }));
    }
}
