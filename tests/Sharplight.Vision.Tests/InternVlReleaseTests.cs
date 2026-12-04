using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// InternVL releases beyond InternVL3-1B (<see cref="InternVlVisionTests"/>) on the same moon-landing images (moon-448x448.png: one view,
/// moon-896x448.png: a 2×1 tile grid plus the thumbnail), each against llama-mtmd-cli (llama.cpp 9fa7a33, CPU, <c>--temp 0 -n 64 --jinja</c>,
/// prompt "Describe this image."; that commit's tools/mtmd matches a07831a used for InternVL3-1B): the InternVL3.5 small models (Qwen3 text,
/// InternViT-300M), InternVL 2.5 (Qwen2.5 text; InternLM2 text in the 2B and 26B, converted with convert_internlm2_internvl.py) and the 6B-ViT
/// InternVL2.5-26B / InternVL3-38B / InternVL3-78B (RMS-norm tower with full-width q/k norms). Files go in
/// <c>~/models/gguf/internvl/&lt;model&gt;/</c> with the two images in <c>~/models/gguf/internvl/</c> (docs/model-support.md section 7);
/// each case skips without its files.
/// </summary>
public class InternVlReleaseTests
{
    private static readonly string Root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/internvl");

    // SingleForced / TiledForced: a prefix of llama.cpp's text put after the generation prompt, through near-ties (margins of a few hundredths of a
    // nat, where llama.cpp itself goes either way between its frontends) on which the engine takes the other token; the engine's greedy output
    // must then continue with the rest of llama.cpp's text.
    public sealed record Release(string Dir, string Gguf, string Mmproj, string Single, string Tiled, string? SingleForced = null, string? TiledForced = null);

    // llama-mtmd-cli's greedy output per release (its leading newline dropped): 448x448, then 896x448. A text ending in "…" is llama.cpp's output
    // up to where it leaves transformers on the files' weights (llama.cpp's CPU bf16 matmuls round the activations to bf16); the engine follows
    // transformers there, which Release_matches_transformers_on_the_files_weights checks token for token. ggml-org's InternVL 2.5 GGUFs carry no
    // tokenizer.ggml.eos_token_id, so llama.cpp falls back to id 11 (",") and stops at the first comma: those outputs come from
    // --override-kv tokenizer.ggml.eos_token_id=int:151645 (<|im_end|>, which the engine takes from the chat template's end of turn).
    public static readonly IReadOnlyDictionary<string, Release> Releases = new Dictionary<string, Release>
    {
        ["InternVL3_5-1B"] = new("InternVL3_5-1B", "OpenGVLab_InternVL3_5-1B-bf16.gguf", "mmproj-OpenGVLab_InternVL3_5-1B-bf16.gguf",
            "The image shows an old newspaper article from The New York Times, dated June 10, 1968. The headline reads \"MEN WALK ON MOON\" and includes subheadings about astronauts landing on a plain and collecting rocks and a plant flag. There is a photograph of an astronaut on",
            "The image shows an old newspaper article from The New York Times, dated Monday, July 4, 1961. The headline reads \"…"),
        ["InternVL3_5-2B"] = new("InternVL3_5-2B", "OpenGVLab_InternVL3_5-2B-bf16.gguf", "mmproj-OpenGVLab_InternVL3_5-2B-bf16.gguf",
            "The image is a scanned page from The New York Times newspaper. The headline reads \"MEN WALK ON MOON\" with a subheading \"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG.\" The page also includes a section titled \"Voice From Moon: 'Eagle Has",
            "The image is a photograph of a page from The New York Times newspaper dated Monday, July 28, 1969. The headline reads \"MEN WALK ON MOON\" with subheadings \"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG…"),
        ["InternVL2_5-1B"] = new("InternVL2_5-1B", "InternVL2_5-1B-f16.gguf", "mmproj-InternVL2_5-1B-f16.gguf",
            "The image is a newspaper clipping from The New York Times dated July 25, 1969. It features a headline that reads \"MEN WALK ON MOON\" and subheadings that mention astronauts landing on the moon, collecting rocks, and planting a flag. The article includes a black and",
            "The image is a newspaper clipping from The New York Times dated July 29, 1969. It features a headline that reads \"MEN WALK ON MOON\" and subheadings that mention astronauts landing on the moon, collecting rocks, and planting a flag. The article includes a black-and"),
        ["InternVL2_5-4B"] = new("InternVL2_5-4B", "InternVL2_5-4B-f16.gguf", "mmproj-InternVL2_5-4B-f16.gguf",
            "This image is a vintage newspaper clipping from The New York Times, dated July 20, 1969. It reports on the historic event of the first moon landing by astronauts Neil Armstrong and Buzz Aldrin. The headline reads 'MEN WALK ON MOON' and the subheadline states 'AST",
            "This image is a scanned page from The New York Times newspaper, dated July 20, 1969. The headline reads 'MEN WALK ON MOON' and details the historic event of astronauts landing on the moon, collecting rocks, and planting a flag. The page also includes a smaller headline"),
        // InternLM2 text (internlm2_5-1_8b-chat): no published GGUF, converted from OpenGVLab's checkpoint with llama.cpp 9fa7a33 (f16, see
        // docs/model-support.md section 7); --vision-only reference (transformers' InternVL has no InternLM2 text model).
        ["InternVL2_5-2B"] = new("InternVL2_5-2B", "InternVL2_5-2B-f16.gguf", "mmproj-InternVL2_5-2B-f16.gguf",
            "The image is a newspaper front page from The New York Times. The headline reads 'MEN WALK ON MOON' with a subheading 'ASTROBATANS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG.' There is a black and white photo in the center showing an astronaut on",
            "The image is a scanned copy of a newspaper article from The New York Times. The headline reads \"MEN WALK ON MOON\" with a subheading stating \"ASTROAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG.\" Below the headline, there is a smaller subheading"),
        // InternViT-6B (45 layers) with InternLM2 text (internlm2_5-20b-chat), converted like the 2B (Q8_0 text, f16 mmproj).
        ["InternVL2_5-26B"] = new("InternVL2_5-26B", "InternVL2_5-26B-Q8_0.gguf", "mmproj-InternVL2_5-26B-f16.gguf",
            "This image is a front page of The New York Times from July 21, 1969. The headline reads \"MEN WALK ON MOON\" with a subheadline stating \"Astronauts Land on Plain; Collect Rocks, Plant Flag.\" The article details the historic moon landing by astronauts",
            // Tiled: the engine follows llama.cpp for 33 tokens, to a near-tie after "with" (the engine's " a" 27.19 vs llama.cpp's " sub" 27.02;
            // llama.cpp goes on with "subheadings \"ASTRONAUTS LAND ON PLAIN…", the engine with "a subheadline stating \"Astronauts Land on…"):
            // the Q8_0 text model under the two engines' 8-bit activations.
            "This image is a front page of The New York Times from July 21, 1969. The headline reads \"MEN WALK ON MOON\" with…"),
        // InternViT-6B (RMS norms, q/k norms) with the Qwen2.5-32B text model; unsloth's Q4_K_M, so the text side is the same quantized file in
        // both engines (the BF16 text model is the next row). Both images sit on near-ties that the references force (#1415; logit margins of
        // the engine, then of llama.cpp b12948's llama-server, whose log-probabilities give the same differences):
        // - single view, after "MEN WALK ON MOON\"": " with" vs " in", engine 25.460 vs 25.466 (" in" by 0.006), llama-server " in" by 0.041
        //   while llama-mtmd-cli (9fa7a33 and b12948) takes " with". Since #138 the engine had taken " with"; by e2a7634e1 it took " in" and
        //   then wrote llama-server's (and the BF16 release's) text, 64 tokens. From " with" on, the engine follows llama-mtmd-cli to the end.
        // - tiled: the first token "This" vs "The" (engine "This" by 0.079, llama.cpp "The" by 0.042), then " from" vs " newspaper" (engine
        //   " from" by 0.021, llama.cpp " newspaper" by 0.020). From there the engine follows llama.cpp for 34 tokens, until llama.cpp's
        //   "Below the main headline, there are subheadings that say 'ASTRONAUTS LAND ON PL" against the engine's "Below the headline, ..."
        //   (" headline" vs " main": engine 0.34, llama.cpp 0.29 the other way): the Q4_K_M text model under the two engines' different 8-bit
        //   activations (no float32 reference for the 32B text model here).
        ["InternVL3-38B"] = new("InternVL3-38B", "InternVL3-38B-Instruct-Q4_K_M.gguf", "mmproj-F16.gguf",
            "The image is a front page of The New York Times newspaper dated July 21, 1969. The headline reads \"MEN WALK ON MOON\" with a subheadline stating \"Astronauts Land on Plain; Collect Rocks, Plant Flag.\" The page includes a photograph of the lunar",
            "The image is a front page of The New York Times newspaper dated Monday, July 21, 1969. The headline reads 'MEN WALK ON MOON' in large, bold letters. Below the …",
            SingleForced: "The image is a front page of The New York Times newspaper dated July 21, 1969. The headline reads \"MEN WALK ON MOON\" with",
            TiledForced: "The image is a front page of The New York Times newspaper"),
        // The same release with unsloth's BF16 text model (65 GB in two split files, BF16/ next to the Q4_K_M; #151): 64 tokens identical on
        // both images, and with these weights both engines take "This" on the tiled image where the Q4_K_M has a near-tie. The text model is
        // larger than the host's available memory next to the other jobs; the CPU uses its mapped weights in place, which the planner counts
        // against the physical RAM (#154). llama-mtmd-cli ran with --no-repack.
        ["InternVL3-38B-BF16"] = new("InternVL3-38B", "BF16/InternVL3-38B-Instruct-BF16-00001-of-00002.gguf", "mmproj-F16.gguf",
            "The image is a front page of The New York Times newspaper dated July 21, 1969. The headline reads \"MEN WALK ON MOON\" in large, bold letters. Below the headline, it states \"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PL",
            "This image is a front page of The New York Times from Monday, July 21, 1969. The headline reads 'MEN WALK ON MOON' with a subheadline 'ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG.' The page includes a"),
        // InternViT-6B with the Qwen2.5-72B text model; unsloth's Q4_K_M (45 GB) + F16 mmproj, like the 38B: 64 tokens identical on both images. llama-mtmd-cli ran with
        // --no-repack (its CPU repack copies the Q4_K weights into anonymous memory, which does not fit next to the other jobs).
        ["InternVL3-78B"] = new("InternVL3-78B", "InternVL3-78B-Instruct-Q4_K_M.gguf", "mmproj-F16.gguf",
            "The image is a front page of The New York Times newspaper dated July 21, 1969. The headline reads \"MEN WALK ON MOON\" in large, bold letters. Below the main headline, there is a subheading that states \"ASTRONAUTS LAND ON PLAIN;",
            "The image is a front page of \"The New York Times\" newspaper dated Monday, July 21, 1969. The headline reads \"MEN WALK ON MOON\" in large, bold letters, indicating a significant historical event. Below the main headline, there is a subheading that states"),
    };

    public static TheoryData<string, string> Cases()
    {
        var data = new TheoryData<string, string>();
        foreach (var name in Releases.Keys)
        {
            data.Add(name, "448x448");
            data.Add(name, "896x448");
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Release_describes_the_test_image_like_llama_cpp(string release, string size)
    {
        var r = Releases[release];
        string gguf = Path.Combine(Root, r.Dir, r.Gguf);
        string mmproj = Path.Combine(Root, r.Dir, r.Mmproj);
        string png = Path.Combine(Root, $"moon-{size}.png");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), $"{release} GGUF, mmproj or moon-{size}.png not available");
        var cpu = Env.Cpu();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [cpu], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        var pre = vision.Preprocess(image);
        bool tiled = image.Width > image.Height;
        // 256 tokens per 448-pixel view: one view, or two tiles and the thumbnail.
        Assert.Equal(tiled ? 3 * 256 : 256, pre.TokenCount);

        // The CPU counts the mapped weights against the host's memory: the 38B BF16 and 78B releases (45-62 GiB) skip under the nightly's MemoryMax=24G (#1414).
        using var session = HostMemoryFit.OrSkip(() => model.CreateSession(WellKnown.DecodeMultimodalGraph), cpu.Device, $"{release} {size}");
        var gen = new Generator(session, model.Tokenizer, vision);
        // The templates take text content only (#136): the image token goes right before the text, where llama-mtmd-cli puts its marker.
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        int maxNewTokens = 64;
        string expected = tiled ? r.Tiled : r.Single;
        if ((tiled ? r.TiledForced : r.SingleForced) is { } forced)
        {
            Assert.StartsWith(forced, expected);
            expected = expected[forced.Length..];
            prompt += forced;
            maxNewTokens -= model.Tokenizer.Encode(forced, addSpecial: false).Length;
        }

        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxTokens = maxNewTokens, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"{release} {size}: {text.ReplaceLineEndings(" ")}");
        if (expected.EndsWith('…'))
        {
            Assert.StartsWith(expected[..^1], text);
        }
        else
        {
            Assert.Equal(expected, text.TrimEnd());
        }
    }

    /// <summary>
    /// The release against transformers in float32 on the GGUF files' own weights (internvl_reference.py <c>--gguf --mmproj</c>, or
    /// <c>--vision-only</c> for the 6B-ViT releases whose text model does not fit in float32; reference-moon-*.json next to the GGUFs): the image
    /// embeddings of every view and, for full references, the prompt's top logits and the greedy continuation.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void Release_matches_transformers_on_the_files_weights(string release, string size)
    {
        var r = Releases[release];
        string gguf = Path.Combine(Root, r.Dir, r.Gguf);
        string mmproj = Path.Combine(Root, r.Dir, r.Mmproj);
        string png = Path.Combine(Root, $"moon-{size}.png");
        string refPath = Path.Combine(Root, r.Dir, $"reference-moon-{size}.json");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png) && File.Exists(refPath), $"{release} GGUF, mmproj, moon-{size}.png or its reference not available");
        var cpu = Env.Cpu();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [cpu], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
        var root = doc.RootElement;
        using var vision = model.CreateVisionEncoder();
        var image = vision.Preprocess(PngCodec.Read(png));
        Assert.Equal(root.GetProperty("image_tokens").GetInt32(), image.TokenCount);
        var embeddings = vision.EncodeToArray(image);
        var expected = root.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"{release} {size}: embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < 2e-3, $"embeddings relative rms {rms}");
        if (!root.TryGetProperty("greedy", out var greedyJson))
        {
            return;
        }

        string text = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        var ids = model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
        var mm = model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal) ? multimodal : throw new InvalidOperationException("no multimodal assembly");
        var prompt = mm.Assemble(new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [int one] ? (int?)one : null),
            ids, [image], 0);
        using var session = HostMemoryFit.OrSkip(() => model.CreateSession(WellKnown.DecodeMultimodalGraph), cpu.Device, $"{release} {size}");
        var logits = session.Process(prompt, [embeddings]);
        var topIds = root.GetProperty("top_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var topLogits = root.GetProperty("top_logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < 5; i++)
        {
            Console.Error.WriteLine($"  logit {topIds[i]}: {logits[topIds[i]]:F4} vs {topLogits[i]:F4}");
            Assert.True(Math.Abs(logits[topIds[i]] - topLogits[i]) < 0.15f, $"logit {topIds[i]}: {logits[topIds[i]]} vs {topLogits[i]}");
        }

        var greedy = greedyJson.EnumerateArray().Select(e => e.GetInt32()).ToArray();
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
}
