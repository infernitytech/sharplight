using System.Text;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// MiniCPM-V 4.6 (openbmb/MiniCPM-V-4.6-gguf: the F16 Qwen3.5 text model and the f16 <c>minicpmv4_6</c> mmproj, SigLIP-400M with the ViT merger) on
/// llama.cpp's moon-landing test image resized with Pillow bicubic to 448×448 (the overview alone, 64 tokens) and 896×448 (a 616×336 overview and
/// a 1×2 slice grid of 448-pixel slices, 66 + 2·64 tokens; and, against transformers only, 700×448: a resized overview and slices), through the model's chat template with thinking off (its default; the empty
/// <c>&lt;think&gt;</c> block): 64 greedy tokens against llama-mtmd-cli (llama.cpp HEAD a07831a, CPU, <c>--temp 0 -n 64 --jinja</c> with the
/// template's <c>enable_thinking</c> forced off, as llama.cpp turns it on) and against transformers in float32 on the mmproj's own weights
/// (minicpmv_reference.py <c>--mmproj</c>; reference-moon-*.json next to the GGUFs). llama.cpp, transformers and the engine give the same 64
/// tokens. Skipped without the files (moon-448x448.png and moon-896x448.png next to the GGUFs in ~/models/gguf/MiniCPM-V-4.6; see
/// docs/model-support.md section 7). MiniCPM-V 4.7 (openbmb/MiniCPM-V-4.7-1B-gguf: <c>minicpmv4_7</c>, the same tower; the overview and the slices on one
/// canvas of M-RoPE positions) runs the same cases in ~/models/gguf/MiniCPM-V-4.7-1B: against transformers 5.24 (MiniCPMV4_7ForConditionalGeneration
/// in float32 on the release's bf16 weights, which the bf16 mmproj holds exactly; the reference also writes the canvas positions of every prompt row,
/// which the engine's prompt must equal; the 4x mmproj against transformers with downsample_mode 4x) and against llama-mtmd-cli (HEAD ed2153e, CPU;
/// the GGUF's template has thinking hard-disabled) with the 16x mmproj. llama.cpp's canvas (<c>MTMD_POS_TYPE_CANVAS</c>) places the tiles like
/// transformers but the separator tokens and the text after the image elsewhere (one position per tile and separator): with the 16x mmproj it
/// still gives the transformers text on both images, with the 4x one it leaves it after 41 (448×448) and 5 (896×448) tokens, so 4x is only
/// checked against transformers.
/// </summary>
public class MiniCpmVVisionTests
{
    private static string Dir(string version) => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        version == "4.6" ? "models/gguf/MiniCPM-V-4.6" : "models/gguf/MiniCPM-V-4.7-1B");

    // llama-mtmd-cli's 64 tokens per image (F16 text model and f16 mmproj).
    private const string Single = "The image is of a newspaper front page titled \"The New York Times.\" The main headline reads \"MEN WALK ON MOON,\" with a sub-headline stating \"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG.\" Below the headlines, there's a large photograph showing what";
    private const string Tiled = "The image shows the front page of *The New York Times*, dated New York, Monday, July 21, 1969. The headline reads **\"MEN WALK ON MOON\"**, followed by the subheading **\"ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PL";

    // llama-mtmd-cli's 64 tokens of MiniCPM-V 4.7-1B per image (the f16 16x mmproj).
    private const string Single47 = "This is a black-and-white photograph of the front page of *The New York Times* newspaper, dated “LATE CITY EDITION” (likely referring to a specific issue or distribution).\n\nThe headline dominates the top:  \n**“MEN WALK ON MOON”** — but wait, that’s not accurate.";
    private const string Tiled47 = "This is a historical newspaper clipping from **The New York Times**, dated **Monday, July 31, 1961**. It’s a late-city edition (as noted in the top right), priced at 20 cents.\n\nThe headline dominates the front:\n> **MEN WALK ON MO";

    private static LlmModel Load(string version, bool gpu, string mmprojFile = "mmproj-model-f16.gguf")
    {
        string gguf = Path.Combine(Dir(version), version == "4.6" ? "MiniCPM-V-4_6-F16.gguf" : "MiniCPM-V-4_7-1B-F16.gguf");
        string mmproj = Path.Combine(Dir(version), mmprojFile);
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj), $"MiniCPM-V {version} F16 GGUF or {mmprojFile} not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }));
    }

    /// <summary>
    /// The image embeddings of every view, the prompt layout (the processor's expanded ids), the prompt's top logits and the 64-token greedy continuation
    /// against transformers; for 4.7 also the prompt's canvas positions.
    /// </summary>
    [Theory]
    [InlineData("4.6", "448x448", false)]
    [InlineData("4.6", "448x448", true)]
    [InlineData("4.6", "896x448", false)]
    [InlineData("4.6", "896x448", true)]
    [InlineData("4.6", "700x448", false)]
    [InlineData("4.6", "700x448", true)]
    [InlineData("4.7", "448x448", false)]
    [InlineData("4.7", "448x448", true)]
    [InlineData("4.7", "896x448", false)]
    [InlineData("4.7", "896x448", true)]
    [InlineData("4.7", "700x448", false)]
    [InlineData("4.7", "700x448", true)]
    [InlineData("4.7-4x", "448x448", false)]
    [InlineData("4.7-4x", "448x448", true)]
    [InlineData("4.7-4x", "896x448", false)]
    [InlineData("4.7-4x", "896x448", true)]
    public void MiniCpmV_f16_matches_transformers(string variant, string size, bool gpu)
    {
        // "4.7-4x": the 4x mmproj (no ViT merger) against transformers with downsample_mode 4x (minicpmv_reference.py --4x).
        bool fourX = variant.EndsWith("-4x", StringComparison.Ordinal);
        string version = fourX ? variant[..^3] : variant;
        string png = Path.Combine(Dir(version), $"moon-{size}.png");
        string refPath = Path.Combine(Dir(version), fourX ? $"reference-moon-4x-{size}.json" : $"reference-moon-{size}.json");
        Assert.SkipUnless(File.Exists(png) && File.Exists(refPath), $"moon-{size}.png or its reference not available");
        using var model = Load(version, gpu, fourX ? "mmproj-model-f16-4x.gguf" : "mmproj-model-f16.gguf");
        CheckAgainstReference(model, png, refPath, $"MiniCPM-V {variant} f16 {size}", gpu, GpuBound(size, fourX), GpuTie(version, size, fourX));
    }

    /// <summary>
    /// MiniCPM-V 4.6 and 4.7 read from the release's safetensors (openbmb/MiniCPM-V-4.6 in ~/models/hf/MiniCPM-V-4.6, #142; openbmb/MiniCPM-V-4.7-1B
    /// in ~/models/hf/MiniCPM-V-4.7-1B, #258; bf16) against transformers in float32 on the same weights (minicpmv_reference.py without
    /// <c>--mmproj</c>; reference-moon-*.json and the moon PNGs next to the checkpoint): the same checks as the GGUF run, for 4.7 the canvas positions
    /// too. "-4x" loads a copy of the checkpoint whose config.json sets <c>downsample_mode</c> 4x (no ViT merger) against <c>--4x</c> references.
    /// </summary>
    [Theory]
    [InlineData("4.6", "448x448", false)]
    [InlineData("4.6", "448x448", true)]
    [InlineData("4.6", "896x448", false)]
    [InlineData("4.6", "896x448", true)]
    [InlineData("4.6", "700x448", false)]
    [InlineData("4.6", "700x448", true)]
    [InlineData("4.6-4x", "448x448", false)]
    [InlineData("4.6-4x", "448x448", true)]
    [InlineData("4.6-4x", "896x448", false)]
    [InlineData("4.6-4x", "896x448", true)]
    [InlineData("4.6-4x", "700x448", false)]
    [InlineData("4.6-4x", "700x448", true)]
    [InlineData("4.7", "448x448", false)]
    [InlineData("4.7", "448x448", true)]
    [InlineData("4.7", "896x448", false)]
    [InlineData("4.7", "896x448", true)]
    [InlineData("4.7", "700x448", false)]
    [InlineData("4.7", "700x448", true)]
    [InlineData("4.7-4x", "448x448", false)]
    [InlineData("4.7-4x", "448x448", true)]
    [InlineData("4.7-4x", "896x448", false)]
    [InlineData("4.7-4x", "896x448", true)]
    [InlineData("4.7-4x", "700x448", false)]
    [InlineData("4.7-4x", "700x448", true)]
    public void MiniCpmV_safetensors_match_transformers(string variant, string size, bool gpu)
    {
        bool fourX = variant.EndsWith("-4x", StringComparison.Ordinal);
        string version = fourX ? variant[..^3] : variant;
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), version == "4.6" ? "models/hf/MiniCPM-V-4.6" : "models/hf/MiniCPM-V-4.7-1B");
        string png = Path.Combine(dir, $"moon-{size}.png");
        string refPath = Path.Combine(dir, fourX ? $"reference-moon-4x-{size}.json" : $"reference-moon-{size}.json");
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "model.safetensors")) && File.Exists(png) && File.Exists(refPath),
            $"MiniCPM-V-{version} safetensors, moon-{size}.png or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        string? copy = fourX ? FourXCopy(dir) : null;
        try
        {
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = copy ?? dir, Devices = [slot!], ContextLength = 2048 }, cancellationToken: TestContext.Current.CancellationToken));
            CheckAgainstReference(model, png, refPath, $"MiniCPM-V {variant} safetensors {size}", gpu, GpuBound(size, fourX), GpuTie(version, size, fourX));
        }
        finally
        {
            if (copy is not null)
            {
                Directory.Delete(copy, recursive: true);
            }
        }
    }

    // The checkpoint's files linked into a temporary folder whose config.json sets downsample_mode "4x".
    private static string FourXCopy(string dir)
    {
        string copy = Directory.CreateTempSubdirectory("minicpmv-4x-").FullName;
        foreach (var file in Directory.EnumerateFiles(dir).Where(f => Path.GetFileName(f) != "config.json"))
        {
            File.CreateSymbolicLink(Path.Combine(copy, Path.GetFileName(file)), file);
        }

        var config = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "config.json")))!;
        config["downsample_mode"] = "4x";
        File.WriteAllText(Path.Combine(copy, "config.json"), config.ToJsonString());
        return copy;
    }

    /// <summary>
    /// Bound on the GPU's embeddings relative rms. The GPU's tensor-core GEMMs take f16 copies of the activations (as llama.cpp's GPU backends do),
    /// and the 16x tower amplifies that rounding on the 896×448 image: transformers itself moves by 1.0e-2 with the inputs of every Linear rounded
    /// to f16 and by 1.85e-2 with only the attention projections' inputs rounded (minicpmv_f16_sensitivity.py; 2.5e-3 / 3.1e-3 at 448×448,
    /// 4.4e-3 / 1.6e-3 at 700×448), so the engine's 1.9e-2 (bf16 safetensors) and 8.6e-3 (f16 mmproj) on an RTX 4090 are that noise, not a kernel
    /// error (#260: with f32 GEMMs the GPU matches the CPU to 1.4e-4). The logits and greedy tokens below are the real check there.
    /// </summary>
    private static double GpuBound(string size, bool fourX) => size == "896x448" && !fourX ? 3e-2 : 1.5e-2;

    /// <summary>
    /// The one step of the greedy text at which a GPU may take the other token of a near tie, or null: MiniCPM-V 4.7 16x on 448×448 has 7731 over
    /// 3644 by only 0.027 logits at step 36 in transformers (float32), and the f16 rounding of the GPU's tower (see <see cref="GpuBound"/>; almost
    /// all of it in image token 59) moves that gap to -0.009 on an RTX 4090 (Vulkan). With an f32 tower (<c>matrix_f16</c> off) every language
    /// model keeps the token, and transformers itself flips it for one of 12 seeds of random half-ulp f16 errors on the tower's Linear inputs
    /// (gaps -0.001 to 0.035), so it is noise, not a kernel error (#296). The text test against llama-mtmd-cli has the same step (#503); CUDA and the
    /// Vulkan run on an RTX PRO 6000 Blackwell keep the token.
    /// </summary>
    private static (int Step, int Token, int Other, float Gap)? GpuTie(string version, string size, bool fourX)
        => version == "4.7" && size == "448x448" && !fourX ? (36, 7731, 3644, 0.02f) : null;

    private static void CheckAgainstReference(LlmModel model, string png, string refPath, string label, bool gpu, double gpuBound,
        (int Step, int Token, int Other, float Gap)? gpuTie)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
        var r = doc.RootElement;
        using var vision = model.CreateVisionEncoder();
        var image = vision.Preprocess(PngCodec.Read(png));
        Assert.Equal(r.GetProperty("image_tokens").GetInt32(), image.TokenCount);
        var embeddings = vision.EncodeToArray(image);
        var expected = r.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"{label} ({(gpu ? "Vulkan" : "CPU")}): embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        // Unresized views match to ~2e-5 on the CPU. A resized view differs from Pillow in a few rounding ties (one 8-bit step on ~0.1 % of the
        // values), which the SigLIP tower turns into ~2e-3 (transformers itself moves by 3e-3 on such pixels); the GPU's reduced-precision
        // accumulation adds ~3e-3 per view, more where the tower amplifies f16 rounding (see GpuBound).
        Assert.True(rms < (gpu ? gpuBound : 5e-3), $"embeddings relative rms {rms}");

        string text = "<|im_start|>user\n" + vision.Parameters.ImageToken + "Describe this image.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        var ids = model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
        var mm = model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal) ? multimodal : throw new InvalidOperationException("no multimodal assembly");
        var prompt = mm.Assemble(new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [int one] ? (int?)one : null),
            ids, [image], 0);
        var hf = r.GetProperty("expanded_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int imagePad = model.Tokenizer.Encode(vision.Parameters.ImageToken, addSpecial: false, parseSpecial: true)[0];
        Assert.Equal(hf, prompt.Tokens.Select((t, i) => prompt.ImageIndex[i] >= 0 ? imagePad : t).ToArray());
        if (r.TryGetProperty("positions", out var positions))
        {
            // transformers' canvas positions [T, H, W] per prompt row (MiniCPMV4_7Model.get_rope_index).
            var axes = positions.EnumerateArray().Select(a => a.EnumerateArray().Select(e => e.GetInt32()).ToArray()).ToArray();
            for (int a = 0; a < 3; a++)
            {
                Assert.Equal(axes[a], Enumerable.Range(0, prompt.Tokens.Length).Select(i => prompt.Positions[i * prompt.PositionAxes + a]).ToArray());
            }

            Assert.Equal(axes.Max(x => x.Max()) + 1, prompt.NextPosition);
        }
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var logits = session.Process(prompt, [embeddings]);
        var topIds = r.GetProperty("top_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var topLogits = r.GetProperty("top_logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < 5; i++)
        {
            Console.Error.WriteLine($"  logit {topIds[i]}: {logits[topIds[i]]:F4} vs {topLogits[i]:F4}");
            Assert.True(Math.Abs(logits[topIds[i]] - topLogits[i]) < 0.15f, $"logit {topIds[i]}: {logits[topIds[i]]} vs {topLogits[i]}");
        }

        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        if (gpuTie is { } known)
        {
            Assert.Equal(known.Token, greedy[known.Step]);
        }

        var ours = new List<int>();
        int next = Enumerable.Range(0, logits.Length).MaxBy(i => logits[i]);
        var current = logits;
        while (ours.Count < greedy.Length)
        {
            if (gpu && gpuTie is { } tie && ours.Count == tie.Step && next == tie.Other && current[next] - current[tie.Token] < tie.Gap)
            {
                Console.Error.WriteLine($"  near tie at step {tie.Step}: {next} over {tie.Token} by {current[next] - current[tie.Token]:F4}; continuing with the reference token");
                next = tie.Token;
            }

            ours.Add(next);
            var l = session.Process([next]);
            current = l;
            next = Enumerable.Range(0, l.Length).MaxBy(i => l[i]);
        }

        Console.Error.WriteLine($"  greedy: {model.Tokenizer.Decode([.. ours])}");
        Assert.Equal(greedy, ours.ToArray());
    }

    [Theory]
    [InlineData("4.6", "moon-448x448.png", false)]
    [InlineData("4.6", "moon-448x448.png", true)]
    [InlineData("4.6", "moon-896x448.png", false)]
    [InlineData("4.6", "moon-896x448.png", true)]
    [InlineData("4.7", "moon-448x448.png", false)]
    [InlineData("4.7", "moon-448x448.png", true)]
    [InlineData("4.7", "moon-896x448.png", false)]
    [InlineData("4.7", "moon-896x448.png", true)]
    public void MiniCpmV_describes_the_test_image_like_llama_cpp(string version, string file, bool gpu)
    {
        string png = Path.Combine(Dir(version), file);
        Assert.SkipUnless(File.Exists(png), $"{file} not available");
        using var model = Load(version, gpu);
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        var pre = vision.Preprocess(image);
        bool sliced = image.Width > image.Height;
        // 64 tokens per 448-pixel view; the wide image's overview is 616×336 (11×6 tokens), then two slices.
        Assert.Equal(sliced ? 66 + 2 * 64 : 64, pre.TokenCount);
        Assert.Equal(sliced ? 2 : 0, pre.TileColumns);

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // The GGUF's template takes the image marker in the text: right before it, where llama-mtmd-cli puts its marker; thinking off.
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        const int Count = 64;
        var ids = new List<int>();
        var sb = new StringBuilder();
        var tie = gpu ? GpuTie(version, $"{image.Width}x{image.Height}", fourX: false) : null;
        bool flipped = false;
        foreach (var t in gen.Generate(prompt, [image], Greedy(Count)))
        {
            if (tie is { } at && ids.Count == at.Step && t.Id == at.Other)
            {
                // The session has not processed this token: the generation goes on from the reference's below.
                flipped = true;
                break;
            }

            AddToken(t);
        }

        if (flipped)
        {
            var (step, token, other, gap) = tie!.Value;
            // The logits of that step, from the same generation stopped before its last token is processed.
            using var probe = model.CreateSession(WellKnown.DecodeMultimodalGraph);
            var prefix = new Generator(probe, model.Tokenizer, vision).Generate(prompt, [image], Greedy(step)).Where(t => t.Id >= 0).Select(t => t.Id).ToArray();
            Assert.Equal(ids, prefix);
            var logits = probe.Process([prefix[^1]]);
            float lead = logits[other] - logits[token];
            Console.Error.WriteLine($"  near tie at step {step}: {other} over {token} by {lead:F4}; continuing with the reference token");
            Assert.True(lead < gap, $"step {step}: {other} over {token} by {lead}");
            AddToken(new GeneratedToken(token, model.Tokenizer.Decode([token])));
            foreach (var t in gen.Generate([token], Greedy(Count - step - 1)))
            {
                AddToken(t);
            }
        }

        string text = sb.ToString();
        Console.Error.WriteLine($"MiniCPM-V {version} {file} ({(gpu ? "Vulkan" : "CPU")}): {text.ReplaceLineEndings(" ")}");
        Assert.Equal(version == "4.6" ? (sliced ? Tiled : Single) : (sliced ? Tiled47 : Single47), text);

        void AddToken(GeneratedToken t)
        {
            sb.Append(t.Text);
            if (t.Id >= 0)
            {
                ids.Add(t.Id);
            }
        }

        static TextGenerationOptions Greedy(int count) => new() { MaxTokens = count, Sampling = SamplingOptions.Greedy };
    }
}
