using System.Text;
using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Import.Gguf;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The MiniCPM-V perceiver-resampler releases (mmproj projector type <c>resampler</c>, openbmb's GGUFs: the Q8_0 text model and the f16 mmproj of
/// MiniCPM-V 4.5 (Qwen3-8B text), MiniCPM-V 2.6 (Qwen2-7B), MiniCPM-V 4.0 (MiniCPM4-3B, whose embedding scale also applies to the image rows) and
/// MiniCPM-Llama3-V 2.5 (Llama 3 8B, minicpmv_version 2), and MiniCPM-o 2.6 (Qwen2-7B, minicpmv_version 4: Model-7.6B-Q8_0.gguf)) on llama.cpp's moon-landing image resized with Pillow bicubic (448×448: the overview
/// alone, 64 rows; 896×448: an overview and a 2×1 slice grid; 700×448: resized overview and slices). Files in
/// <c>~/models/gguf/minicpmv/&lt;release&gt;/</c> with the images in <c>~/models/gguf/minicpmv/</c> (docs/model-support.md section 7); each case
/// skips without them.
/// The tower (SigLIP-400M with NaViT position buckets, Idefics2 for 2.5) and the resampler against openbmb's remote code in float32 on the mmproj's
/// own weights (minicpmv_resampler_vision_reference.py; vision-moon-*.json next to the GGUFs), every view on its own: 2e-3 relative rms on the CPU,
/// 1e-2 on Vulkan (float16 matmuls over 27 layers). End to end against llama.cpp HEAD's libmtmd (mtmd_greedy.c, CPU) on the same rendered prompt
/// text (the rendered chat template; mtmd_greedy adds the BOS like the engine): the engine writes the processor's <c>&lt;image_id&gt;0&lt;/image_id&gt;</c> before every image of version 3 and later, which llama.cpp
/// leaves out, so the llama.cpp prompt carries it as text in front of the media marker. MiniCPM-Llama3-V 2.5's tower reads every packed view as one
/// row of patches (its position buckets come from that row, <c>bucket_row</c>), where llama.cpp uses the 2-D grid; it is compared with the remote
/// code only.
/// </summary>
public class MiniCpmVResamplerTests
{
    private static readonly string Root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/minicpmv");

    /// <summary>
    /// A release: its folder, the text GGUF and llama.cpp's 48 greedy tokens (448×448, 896×448; null where it is not compared). A text ending in
    /// "…" is llama.cpp's output up to a near-tie where the two engines part (teacher forced with llama.cpp's tokens, the engine takes the same token
    /// at every other step); <paramref name="SingleForced"/> is put after the generation prompt of the 448×448 image when the first such tie comes
    /// within a few tokens (the expected text then holds the rest).
    /// </summary>
    public sealed record Release(string Dir, string Gguf, string? Single, string? Sliced, string? SingleForced = null);

    public static readonly IReadOnlyDictionary<string, Release> Releases = new Dictionary<string, Release>
    {
        // Identical to llama.cpp on both images; the sliced image starts a thinking block (the template does not close one by default).
        ["4.5"] = new("MiniCPM-V-4_5", "MiniCPM-V-4_5-Q8_0.gguf",
            "This image shows the front page of The New York Times newspaper from Monday, July 20, 1969. The headline reads \"MEN WALK ON MOON,\" with subheadings stating \"ASTRONAUTS",
            "<think>\nSo, let's analyze the image. First, it's a front page of The New York Times. The main headline is \"MEN WALK ON MOON\". Subheadline: \"ASTRONAUTS LAND ON PLAIN"),
        // The template's default system prompt. 448×448: " historical" 45.38 vs the engine's " newspaper" 45.52 after five tokens, then 11 more identical
        // when forced; 896×448: 27 tokens identical, then " announcing" 42.94 vs " reporting" 42.97 (the Q8_0 text model under the two engines' 8-bit
        // activations, and llama.cpp's f16 tower within 2e-3 of the remote code).
        ["2.6"] = new("MiniCPM-V-2_6", "ggml-model-Q8_0.gguf",
            " newspaper headline from The New York Times, announcing the historic event of humans landing on the moon. The headline \"MEN WALK ON MOON\" is prominently displayed, indicating the significance of the Apollo 1",
            "The image is a historical newspaper clipping from The New York Times, dated Monday, July 21, 1969, …", SingleForced: "The image is of a historical"),
        // MiniCPM4 text: the embedding scale applies to the image rows too (the mmproj's resampler.proj is divided by scale_emb). Identical.
        ["4.0"] = new("MiniCPM-V-4", "ggml-model-Q8_0.gguf",
            "The image is a front page of \"The New York Times\" newspaper. The headline reads \"MEN WALK ON MOON\" in large, bold letters. Below the headline, there is a subheading that says \"ASTRONA",
            "The image is of a newspaper front page from \"The New York Times.\" The date on the newspaper is Monday, July 21, 1969.\n\nThe main headline reads \"MEN WALK ON MO"),
        // 2.5's tower reads its views as one row of patches (bucket_row), llama.cpp as a 2-D grid: compared with the remote code only.
        ["2.5"] = new("MiniCPM-Llama3-V-2_5", "ggml-model-Q8_0.gguf", null, null),
        // MiniCPM-o 2.6 (openbmb/MiniCPM-o-2_6-gguf, minicpmv_version 4; #779): MiniCPM-V 2.6's tower layout with its own weights and a Qwen2 text
        // GGUF that also lists the audio / TTS special tokens (the placeholder text and ids are V-2.6's; `minicpmo` safetensors #773 skip the
        // speech parts). 448×448: " in" (engine) / " and" / " with" (llama.cpp, margin 0.003) lie within 0.04 logits after 25 tokens, every other
        // step identical when forced; 896×448: 48 tokens identical.
        ["o2.6"] = new("MiniCPM-o-2_6", "Model-7.6B-Q8_0.gguf",
            " a subheading \"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG\".",
            "The image shows a front page of The New York Times newspaper from July 21, 1969. The headline reads \"MEN WALK ON MOON\" in large, bold letters. Below the headline, there are",
            SingleForced: "The image shows a front page of The New York Times newspaper. The headline reads \"MEN WALK ON MOON\" with"),
    };

    public static TheoryData<string, string, bool> TowerCases()
    {
        var data = new TheoryData<string, string, bool>();
        foreach (var name in Releases.Keys)
        {
            foreach (var size in new[] { "448x448", "896x448", "700x448" })
            {
                data.Add(name, size, false);
                data.Add(name, size, true);
            }
        }

        return data;
    }

    public static TheoryData<string, string> EndToEndCases()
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
    [MemberData(nameof(TowerCases))]
    public void Tower_matches_the_remote_code_on_the_mmproj_weights(string release, string size, bool gpu)
    {
        var r = Releases[release];
        string mmproj = Path.Combine(Root, r.Dir, "mmproj-model-f16.gguf");
        string png = Path.Combine(Root, $"moon-{size}.png");
        string refPath = Path.Combine(Root, r.Dir, $"vision-moon-{size}.json");
        Assert.SkipUnless(File.Exists(mmproj) && File.Exists(png) && File.Exists(refPath), $"MiniCPM-V {release} mmproj, moon-{size}.png or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        var src = GgufImporter.Open(mmproj);
        try
        {
            var p = VisionParameters.FromMetadata(src.Metadata, src.Architecture + ".vision.")!;
            var properties = new Dictionary<string, object>(StringComparer.Ordinal);
            p.WriteProperties(properties);
            var def = new ModelDefinition
            {
                Architecture = src.Architecture, Weights = src.Weights, Properties = properties,
                Graphs = new Dictionary<string, Graph.ComputeGraph> { [WellKnown.VisionEncodeGraph] = VisionTowerGraph.Build(p, src.Weight) },
            };
            using var vision = VisionEncoder.Create(def, [slot!]);
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
            var root = doc.RootElement;
            var image = vision.Preprocess(PngCodec.Read(png));
            Assert.Equal(root.GetProperty("tile_columns").GetInt32(), image.TileColumns);
            Assert.Equal(root.GetProperty("tile_rows").GetInt32(), image.TileRows);
            Assert.Equal(root.GetProperty("image_tokens").GetInt32(), image.TokenCount);
            var embeddings = vision.Encode(image);
            var expected = root.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
            Console.Error.WriteLine($"MiniCPM-V {release} tower {size} ({(gpu ? "Vulkan" : "CPU")}): embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}");
            // A resized view (700×448) differs from Pillow in a few rounding ties, which the tower turns into ~4e-3 (as for MiniCPM-V 4.6).
            bool resized = size == "700x448";
            double tolerance = gpu ? (resized ? 1.5e-2 : 1e-2) : (resized ? 6e-3 : 2e-3);
            if (release == "2.5" && size == "896x448")
            {
                // The 23×45 overview is one row of 1035 patches: torch.bucketize puts patches 207, 414, 621 and 828 one bucket higher than
                // ⌊70·i/1035⌋ (exact ties), which moves the overview by 1.8e-2 (the remote code with floor buckets is the engine's within 1e-5).
                // The slices are compared as usual, the overview loosely.
                int q = vision.Parameters.ResamplerQueries * vision.Parameters.OutHiddenSize;
                var (_, _, overview) = Env.Compare(embeddings[..q], expected[..q]);
                var (_, _, slices) = Env.Compare(embeddings[q..], expected[q..]);
                Console.Error.WriteLine($"  overview {overview:E2}, slices {slices:E2}");
                Assert.True(overview < 2.5e-2, $"overview relative rms {overview}");
                Assert.True(slices < tolerance, $"slices relative rms {slices}");
                return;
            }

            Assert.True(rms < tolerance, $"embeddings relative rms {rms}");
        }
        finally
        {
            foreach (var owned in src.OwnedResources)
            {
                owned.Dispose();
            }
        }
    }

    [Theory]
    [MemberData(nameof(EndToEndCases))]
    public void Release_describes_the_test_image_like_llama_cpp(string release, string size)
    {
        var r = Releases[release];
        string gguf = Path.Combine(Root, r.Dir, r.Gguf);
        string mmproj = Path.Combine(Root, r.Dir, "mmproj-model-f16.gguf");
        string png = Path.Combine(Root, $"moon-{size}.png");
        string? expected = size == "448x448" ? r.Single : r.Sliced;
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), $"MiniCPM-V {release} GGUF, mmproj or moon-{size}.png not available");
        using var model = LlmModel.Load(TestHost.Loader, gguf, new LlmLoadOptions
        {
            Devices = [Env.Cpu()], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        });
        DescribeTestImage(model, release, size, expected);
    }

    /// <summary>
    /// openbmb's safetensors release (<c>~/models/hf/&lt;release folder&gt;</c>, bf16, HF import #172) on the CPU against the release's remote code in
    /// float32 on the same weights (<c>hf-reference-moon-&lt;size&gt;.json</c> in that folder, minicpmv_resampler_hf_reference.py): from the processor's
    /// text ids with its image block collapsed to the image token, the assembled prompt equals the processor's ids (image rows as <c>&lt;unk&gt;</c>), and greedy decoding takes the reference's token at every step; where the reference's top-2 margin is
    /// below <see cref="NearTie"/> the engine may prefer the runner-up by as little, and the step is teacher forced with the reference's token.
    /// MiniCPM-V-4 (2026-12-02): the image block equals the processor's, 48 greedy steps identical on both sizes without teacher forcing.
    /// #773: MiniCPM-V-4_5 and MiniCPM-o-2_6 identical on both sizes, MiniCPM-Llama3-V-2_5 on 448×448 and on 896×448 but for one near tie at step 6
    /// (reference margin 0.07, engine deficit 0.003); their own prompt tokenization equals the processor's (the BOS string goes to the template).
    /// </summary>
    [Theory]
    [MemberData(nameof(EndToEndCases))]
    public void Hf_release_matches_the_remote_code(string release, string size)
    {
        var r = Releases[release];
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf", r.Dir);
        string png = Path.Combine(Root, $"moon-{size}.png");
        string refPath = Path.Combine(dir, $"hf-reference-moon-{size}.json");
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "config.json")) && File.Exists(png) && File.Exists(refPath),
            $"MiniCPM-V {release} safetensors, moon-{size}.png or {Path.GetFileName(refPath)} not available");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
        var root = doc.RootElement;
        var refIds = root.GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var greedy = root.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var margins = root.GetProperty("greedy_margins").EnumerateArray().Select(e => e.GetSingle()).ToArray();

        using var model = LlmModel.Load(TestHost.Loader, dir, new LlmLoadOptions { Devices = [Env.Cpu()], ContextLength = 2048 });
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocess(PngCodec.Read(png));
        // The BOS string as the serving path passes it: MiniCPM-Llama3-V 2.5's template writes bos_token itself.
        string bos = model.Tokenizer.BosId is { } bosId ? model.Tokenizer.TokenString(bosId) : "";
        var prompt = new ChatTemplate(model.ChatTemplate!, bos, "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "\nDescribe this image.")], addGenerationPrompt: true);
        int unk = model.Tokenizer.Encode(vision.Parameters.ImageToken, addSpecial: false, parseSpecial: true).Single();
        // The processor's text tokens with its image block (from the first image-layout token to the last image row's closing token) as the one
        // image token the prompt holds: the engine's own tokenization of the text differs for MiniCPM-V 4.0 (#774), the layout is checked below.
        int firstRow = Array.IndexOf(refIds, unk);
        int blockStart = vision.Parameters.ImageId ? Array.LastIndexOf(refIds, model.Tokenizer.TokenId("<image_id>")!.Value, firstRow) : firstRow - 1;
        int blockEnd = Array.FindLastIndex(refIds, t => t == unk) + 2;
        if (blockEnd < refIds.Length && refIds[blockEnd] == model.Tokenizer.TokenId("</slice>"))
        {
            blockEnd++;   // 2.5 frames all slices as <image> … </image> views in one <slice> block, which ends after the last view
        }

        var tokens = refIds[..blockStart].Append(unk).Concat(refIds[blockEnd..]).ToArray();
        var own = model.Tokenizer.Encode(prompt, addSpecial: true, parseSpecial: true);
        if (!own.SequenceEqual(tokens))
        {
            Console.Error.WriteLine($"MiniCPM-V {release}: the engine's tokens of the prompt text differ from the processor's: {string.Join(",", own)} vs {string.Join(",", tokens)}");
        }

        var arch = model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal) ? multimodal : throw new InvalidOperationException("no multimodal assembly");
        var context = new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [int one] ? (int?)one : null)
        {
            EncodeText = t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: false),
        };
        var mm = arch.Assemble(context, tokens, [pre], 0);
        Assert.Equal(refIds, mm.Tokens.Select((t, i) => mm.ImageIndex[i] >= 0 ? unk : t).ToArray());

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var logits = session.Process(mm, [vision.Encode(pre)]);
        var forced = new List<int>();
        for (int step = 0; step < greedy.Length; step++)
        {
            int best = Enumerable.Range(0, logits.Length).MaxBy(i => logits[i]);
            if (best != greedy[step])
            {
                float deficit = logits[best] - logits[greedy[step]];
                Console.Error.WriteLine($"MiniCPM-V {release} {size} step {step}: engine {best} vs reference {greedy[step]} (reference margin {margins[step]}, engine deficit {deficit})");
                Assert.True(margins[step] < NearTie && deficit < NearTie, $"step {step}: engine token {best} vs reference {greedy[step]} (margin {margins[step]}, deficit {deficit})");
                forced.Add(step);
            }

            logits = session.Process([greedy[step]]);
        }

        Console.Error.WriteLine($"MiniCPM-V {release} {size}: {greedy.Length} reference steps, teacher forced at [{string.Join(", ", forced)}]: "
            + System.Text.Json.JsonSerializer.Serialize(model.Tokenizer.Decode(greedy)));
    }

    /// <summary>Reference top-2 margin below which the engine (bf16 weights, its own activation rounding) may take the runner-up.</summary>
    private const float NearTie = 0.1f;

    private static void DescribeTestImage(LlmModel model, string release, string size, string? expected)
    {
        var r = Releases[release];
        string png = Path.Combine(Root, $"moon-{size}.png");
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        string refPath = Path.Combine(Root, r.Dir, $"vision-moon-{size}.json");
        if (File.Exists(refPath))
        {
            // The image's prompt rows against the processor's placeholder text (image rows as <unk>) as the GGUF's tokenizer encodes it.
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
            var placeholder = model.Tokenizer.Encode(doc.RootElement.GetProperty("placeholder").GetString()!, addSpecial: false, parseSpecial: true);
            var pre = vision.Preprocess(image);
            var ids = model.Tokenizer.Encode(vision.Parameters.ImageToken, addSpecial: false, parseSpecial: true);
            var mm = model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal) ? multimodal : throw new InvalidOperationException("no multimodal assembly");
            var context = new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [int one] ? (int?)one : null)
            {
                EncodeText = t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: false),
            };
            var assembled = mm.Assemble(context, ids, [pre], 0);
            Assert.Equal(placeholder, assembled.Tokens.Select((t, i) => assembled.ImageIndex[i] >= 0 ? ids[0] : t).ToArray());
        }

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // The image placeholder and a newline before the text, as the remote code's chat() writes it.
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "\nDescribe this image.")], addGenerationPrompt: true);
        int maxNewTokens = 48;
        if (size == "448x448" && r.SingleForced is { } forced)
        {
            prompt += forced;
            maxNewTokens -= model.Tokenizer.Encode(forced, addSpecial: false).Length;
        }

        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxNewTokens = maxNewTokens, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"MiniCPM-V {release} {size}: {System.Text.Json.JsonSerializer.Serialize(text)}");
        if (expected is null)
        {
            return;
        }

        if (expected.EndsWith('…'))
        {
            Assert.StartsWith(expected[..^1], text);
        }
        else
        {
            Assert.Equal(expected, text);
        }
    }
}
