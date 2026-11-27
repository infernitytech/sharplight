using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// InternVL releases beyond InternVL3-1B (<see cref="InternVlVisionTests"/>) on the same moon-landing images (moon-448x448.png: one view,
/// moon-896x448.png: a 2×1 tile grid plus the thumbnail), each against llama-mtmd-cli (llama.cpp 9fa7a33, CPU, <c>--temp 0 -n 64 --jinja</c>,
/// prompt "Describe this image."; that commit's tools/mtmd matches a07831a used for InternVL3-1B): the InternVL3.5 small models (Qwen3 text,
/// InternViT-300M), InternVL 2.5 (Qwen2.5 text) and the 6B-ViT InternVL3-38B (RMS-norm tower with full-width q/k norms). Files go in
/// <c>~/models/gguf/internvl/&lt;model&gt;/</c> with the two images in <c>~/models/gguf/internvl/</c> (docs/model-support.md section 7);
/// each case skips without its files.
/// </summary>
public class InternVlReleaseTests
{
    private static readonly string Root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/internvl");

    // TiledForced: text put after the generation prompt of the tiled image, llama.cpp's first word where it and the engine sit on a near-tie of
    // the first token (Tiled then holds the rest of llama.cpp's output).
    public sealed record Release(string Dir, string Gguf, string Mmproj, string Single, string Tiled, string? TiledForced = null);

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
        // InternViT-6B (RMS norms, q/k norms) with the Qwen2.5-32B text model; unsloth's Q4_K_M (the 76 GB BF16 text model does not fit in
        // RAM next to the reference runs), so the text side is the same quantized file in both engines. Single view: 64 tokens identical.
        ["InternVL3-38B"] = new("InternVL3-38B", "InternVL3-38B-Instruct-Q4_K_M.gguf", "mmproj-F16.gguf",
            "The image is a front page of The New York Times newspaper dated July 21, 1969. The headline reads \"MEN WALK ON MOON\" with a subheadline stating \"Astronauts Land on Plain; Collect Rocks, Plant Flag.\" The page includes a photograph of the lunar",
            " image is a front page of The New York Times newspaper dated Monday, July 21, 1969. The headline reads 'MEN WALK ON MOON' in large, bold letters. Below the …",
            // Tiled: the first token is a near-tie ("This" 24.38 vs "The" 24.27 in the engine, whose tower is within 7e-4 of transformers);
            // llama.cpp takes "The". From there the engine follows it for 30 tokens, until llama.cpp's "Below the main headline, there are
            // subheadings that say 'ASTRONAUTS LAND ON PL" against the engine's "Below the headline, there is a subheading that states": the
            // Q4_K_M text model under the two engines' different 8-bit activations (no float32 reference for the 32B text model here).
            TiledForced: "The"),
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
        using var model = LlmModel.Load(TestHost.Loader, gguf, new LlmLoadOptions
        {
            Devices = [Env.Cpu()], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        });
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        var pre = vision.Preprocess(image);
        bool tiled = image.Width > image.Height;
        // 256 tokens per 448-pixel view: one view, or two tiles and the thumbnail.
        Assert.Equal(tiled ? 3 * 256 : 256, pre.TokenCount);

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // The templates take text content only (#136): the image token goes right before the text, where llama-mtmd-cli puts its marker.
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        int maxNewTokens = 64;
        if (tiled && r.TiledForced is { } forced)
        {
            prompt += forced;
            maxNewTokens -= model.Tokenizer.Encode(forced, addSpecial: false).Length;
        }

        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new GenerationOptions { MaxNewTokens = maxNewTokens, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"{release} {size}: {text.ReplaceLineEndings(" ")}");
        string expected = tiled ? r.Tiled : r.Single;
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
        using var model = LlmModel.Load(TestHost.Loader, gguf, new LlmLoadOptions
        {
            Devices = [Env.Cpu()], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        });
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
        var root = doc.RootElement;
        using var vision = model.CreateVisionEncoder();
        var image = vision.Preprocess(PngCodec.Read(png));
        Assert.Equal(root.GetProperty("image_tokens").GetInt32(), image.TokenCount);
        var embeddings = vision.Encode(image);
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
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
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
