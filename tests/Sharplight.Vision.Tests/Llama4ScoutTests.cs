using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Templating;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Llama 4 Scout end to end (#166): ggml-org's <c>Llama-4-Scout-17B-16E-Instruct-Q4_K_M</c> (two split files, 65 GB) with the F16 mmproj in
/// <c>~/models/gguf/Llama-4-Scout-17B-16E-Instruct/</c> (the tower alone is <see cref="Llama4VisionTests"/>). llama-mtmd-cli is not a row reference
/// for Llama 4 images (llama.cpp HEAD transposes each view's tokens in its pixel shuffle, uses tanh GELU, writes no tile separators and tiles with
/// llava-uhd; the engine follows transformers), so the image path is checked against transformers in float32 on a cut of the same files
/// (<c>llama4_scout_reference.py</c>: the first four blocks — three chunked-rope layers and one NoPE layer — with the first two experts, written by
/// <c>tools/truncate-gguf-remote.py</c>; docs/model-support.md section 7), and the full model's greedy descriptions are pinned (they read
/// correctly; llama-mtmd-cli's own description of the 336×336 image is quoted next to them). The text decoder alone is checked against llama.cpp
/// HEAD token for token. The text model is larger than the available memory next to other jobs, so it runs on the CPU from the memory-mapped files
/// (a slot budgeted with the physical RAM, like the InternVL3-78B row of <see cref="InternVlReleaseTests"/>). Every case skips without its files, and
/// the full model's cases skip when the host's memory (bounded by a cgroup limit, like the nightly's MemoryMax=24G) is below its 61 GiB (#1414).
/// </summary>
public class Llama4ScoutTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/Llama-4-Scout-17B-16E-Instruct");
    private static readonly string Gguf = Path.Combine(Dir, "Llama-4-Scout-17B-16E-Instruct-Q4_K_M-00001-of-00002.gguf");
    private static readonly string Cut = Path.Combine(Dir, "Llama-4-Scout-17B-16E-Instruct-Q4_K_M-4-blocks-2-experts.gguf");
    private static readonly string Mmproj = Path.Combine(Dir, "mmproj-Llama-4-Scout-17B-16E-Instruct-f16.gguf");

    private static DeviceSlot MappedSlot()
    {
        var cpu = Env.Cpu();
        return new DeviceSlot { Device = cpu.Device, MemoryLimit = cpu.Device.Info.TotalMemory };
    }

    private static LlmModel Load(string gguf, DeviceSlot slot) => new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
    {
        ModelPath = gguf,
        Devices = [slot], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
    }));

    // The template writes bos_token itself (the GGUF does not add BOS), so it gets the tokenizer's BOS string as in serving; the image token goes
    // right before the text, where Llama4Processor's template puts the image part.
    private static string Render(LlmModel model, string content) =>
        new ChatTemplate(model.ChatTemplate!, model.Tokenizer.TokenString(model.Tokenizer.BosId!.Value), "").Render([new ChatMessage("user", content)], addGenerationPrompt: true);

    private static string ImagePrompt(LlmModel model, VisionEncoder vision, string question) => Render(model, vision.Parameters.ImageToken + question);

    // The full model's greedy descriptions (up to 64 tokens, CPU; the single tile ends with <|eot|> earlier). llama-mtmd-cli (HEAD 15fcfc7, CPU,
    // -ngl 0 --temp 0 -n 64) on 336x336 reads the same headline: see SingleTileLlamaCpp.
    public const string Single = "The image depicts the front page of The New York Times newspaper, dated July 21, 1969. The headline reads \"MEN WALK ON MOON\" in large black text, with the subheading \"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG\" below it.";
    public const string Tiled = "The image presents a vintage newspaper, specifically **The New York Times**, dated **Monday, July 21, 1969**. The front page features a prominent headline that reads: \n\n**\"MEN WALK ON MOON\"** \n\nfollowed by \n\n**\"ASTRONAUTS LAND ON PLAIN; COL";

    /// <summary>llama-mtmd-cli's description of the 336×336 image, for comparison only (not row-comparable, see the class notes).</summary>
    public const string SingleTileLlamaCpp = "The image depicts a mock front page of The New York Times, featuring a headline that reads \"MEN WALK ON MOON\" in large black text. The newspaper's name is displayed prominently at the top, with the date and edition information below it.\n\n**Headline and Subheadings:**\n\n* **Main Head";

    [Theory]
    [InlineData("336x336")]
    [InlineData("644x476")]
    public void Scout_describes_the_test_image(string size)
    {
        string png = Path.Combine(Dir, $"moon-{size}.png");
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(png), $"Llama 4 Scout Q4_K_M, its mmproj or moon-{size}.png not available");
        var slot = MappedSlot();
        using var model = Load(Gguf, slot);
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        var pre = vision.Preprocess(image);
        bool tiled = image.Width > image.Height;
        // 144 rows per 336-pixel view: one tile, or a 2x2 canvas plus the global view.
        Assert.Equal(tiled ? 5 * 144 : 144, pre.TokenCount);
        using var session = HostMemoryFit.OrSkip(() => model.CreateSession(WellKnown.DecodeMultimodalGraph), slot.Device, $"Llama 4 Scout {size}");
        var gen = new Generator(session, model.Tokenizer, vision);
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(ImagePrompt(model, vision, "Describe this image."), [image], new TextGenerationOptions { MaxTokens = 64, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"Llama 4 Scout {size}: {text.ReplaceLineEndings(" ")}");
        Assert.Equal(tiled ? Tiled : Single, text.TrimEnd());
    }

    /// <summary>
    /// The cut against transformers in float32 on its own weights (reference-cut-moon-*.json next to the GGUF): the assembled prompt (text ids, image
    /// rows), the top logits after the prompt and the greedy continuation.
    /// </summary>
    [Theory]
    [InlineData("336x336")]
    [InlineData("644x476")]
    public void Scout_cut_matches_transformers_on_the_files_weights(string size)
    {
        string png = Path.Combine(Dir, $"moon-{size}.png");
        string refPath = Path.Combine(Dir, $"reference-cut-moon-{size}.json");
        Assert.SkipUnless(File.Exists(Cut) && File.Exists(Mmproj) && File.Exists(png) && File.Exists(refPath), $"Llama 4 Scout cut, its mmproj, moon-{size}.png or its reference not available");
        using var model = Load(Cut, Env.Cpu());
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
        var root = doc.RootElement;
        using var vision = model.CreateVisionEncoder();
        var image = vision.Preprocess(PngCodec.Read(png));
        var embeddings = vision.EncodeToArray(image);
        var ids = model.Tokenizer.Encode(ImagePrompt(model, vision, "Describe this image."), addSpecial: false, parseSpecial: true);
        var mm = model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal) ? multimodal : throw new InvalidOperationException("no multimodal assembly");
        var prompt = mm.Assemble(new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [int one] ? (int?)one : null),
            ids, [image], 0);
        var expectedIds = root.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        Assert.Equal(expectedIds.Length, prompt.Length);
        for (int i = 0; i < prompt.Length; i++)
        {
            if (prompt.ImageIndex[i] < 0)
            {
                Assert.True(expectedIds[i] == prompt.Tokens[i], $"prompt token {i}: {prompt.Tokens[i]} vs {expectedIds[i]}");
            }
        }

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var logits = session.Process(prompt, [embeddings]);
        var topIds = root.GetProperty("top_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var topLogits = root.GetProperty("top_logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < 5; i++)
        {
            Console.Error.WriteLine($"  logit {topIds[i]}: {logits[topIds[i]]:F4} vs {topLogits[i]:F4}");
            Assert.True(Math.Abs(logits[topIds[i]] - topLogits[i]) < 0.15f, $"logit {topIds[i]}: {logits[topIds[i]]} vs {topLogits[i]}");
        }

        // Teacher-forced on transformers' greedy ids: the cut's text is noise with near ties (0.006 between the first two tokens of the tiled
        // image), so every step's argmax must agree only where transformers' top two are more than 0.05 apart.
        var greedy = root.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var margins = root.GetProperty("margins").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var l = logits;
        for (int step = 0; step < greedy.Length; step++)
        {
            int ours = Enumerable.Range(0, l.Length).MaxBy(i => l[i]);
            Console.Error.WriteLine($"  step {step}: {ours} ({l[ours]:F4}) vs {greedy[step]} ({l[greedy[step]]:F4}), reference margin {margins[step]:F3}");
            Assert.True(ours == greedy[step] || margins[step] < 0.05f, $"step {step}: {ours} vs {greedy[step]}");
            Assert.True(l[ours] - l[greedy[step]] < 0.05f, $"step {step}: reference token {greedy[step]} {l[ours] - l[greedy[step]]} below the top");
            l = session.Process([greedy[step]]);
        }
    }

    // llama.cpp HEAD 15fcfc7's greedy ids (llamacpp_greedy, CPU, LLAMA_GREEDY_REPACK=0) for the chat prompt below; its smallest top-1 / top-2 margin
    // over the 64 tokens is 1.34.
    private static readonly int[] TextIds = [954, 21752, 14774, 10950, 2895, 323, 262, 36061, 4569, 98400, 27960, 24, 310, 1063, 33386, 330, 12913, 21,
        72179, 323, 4725, 583, 62960, 1211, 1648, 9750, 330, 1106, 21, 72179, 618, 290, 30612, 20614, 323, 34971, 310, 290, 71048, 24024, 26, 2188, 262,
        1289, 24, 1435, 66519, 38312, 290, 24024, 24, 290, 10950, 4725, 373, 116904, 310, 806, 22063, 24, 6088, 536, 290, 32341];

    /// <summary>The text decoder alone against llama.cpp: a chat turn without an image, greedy.</summary>
    [Fact]
    public void Scout_answers_a_text_prompt_like_llama_cpp()
    {
        Assert.SkipUnless(File.Exists(Gguf), "Llama 4 Scout Q4_K_M not available");
        var slot = MappedSlot();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Gguf, Devices = [slot], ContextLength = 2048 }, cancellationToken: TestContext.Current.CancellationToken));
        string prompt = Render(model, "Explain in two sentences why the sky is blue.");
        using var session = HostMemoryFit.OrSkip(() => model.CreateSession(WellKnown.DecodeGraph), slot.Device, "Llama 4 Scout text");
        var gen = new Generator(session, model.Tokenizer);
        var toks = gen.Generate(prompt, new TextGenerationOptions { MaxTokens = TextIds.Length, Sampling = SamplingOptions.Greedy }).ToList();
        Console.Error.WriteLine($"Llama 4 Scout text: {string.Concat(toks.Select(t => t.Text)).ReplaceLineEndings(" ")}");
        Assert.Equal(TextIds, toks.Where(t => t.Id >= 0).Select(t => t.Id).ToArray());
    }
}
