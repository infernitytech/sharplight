using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Tiny random Qwen2-VL (LayerNorm, quick-GELU tower), Qwen2.5-VL (RMS norms, gated MLP, windowed attention) and PaddleOCR-VL (SigLIP tower
/// with 2-D rotary embedding, post-norm and a projector merger; mk_tiny_paddleocr_vl.py) and GLM-4.1V (bicubic position grid, patch norm,
/// convolution merger and GLM projector; mk_tiny_glm4v.py) and HunyuanOCR (half-pixel bilinear position grid, perceiver projector with a newline
/// column and begin / end rows, XD-RoPE positions in the language model; mk_tiny_hunyuan_vl.py) and CogVLM (EVA2-CLIP tower with class token and
/// post-norm blocks, GLU projector, visual experts and grouped positions in the language model; mk_tiny_cogvlm.py, references from its remote code) checkpoints against
/// transformers: the tower's merged-token embeddings, the prompt logits of an image prompt and the greedy continuation, on the CPU and the GPU.
/// The checkpoints come from tests/Sharplight.Families.Tests/tools/mk_tiny_qwen2_vl.py, the references (reference_image.json next to the
/// weights) from tools/hf_image_reference.py, which feeds the same synthetic normalized image into the tower without resizing. The GGUF
/// variants run the f32 GGUF and mmproj files converted by llama.cpp (tools/convert_tiny_mmproj.py, convert_tiny_cogvlm.py) against the same
/// references: the image path end to end through the GGUF mappings (image token, projector, layout and positions from the mmproj).
/// The tiny Gemma 3 (4×4 average pooling, soft-embedding norm, framed image rows) and Idefics3 / SmolVLM (tiles plus overview, pixel shuffle,
/// the processor's prompt layout) and LFM2-VL (SigLIP 2 NaFlex tower on tiles and a thumbnail of its own size, antialiased position grid, pixel
/// unshuffle with LayerNorm and MLP, the LFM2 hybrid language model) checkpoints come from mk_tiny_siglip_vl.py, their references from
/// siglip_vl_reference.py (GGUF variants only for Gemma 3 and Idefics3: the Hugging Face importer does not read their towers; LFM2-VL both ways). The tiny Gemma 4
/// (gemma4v tower: RMS sandwich blocks, axial position tables and rope, 3×3 pooling, standardization) runs both ways since #2136.
/// The tiny Mistral 3 (Pixtral tower: interleaved 2-D rotary embedding, RMS norms, patch merger, [IMG_BREAK] rows; mk_tiny_mistral3_vl.py,
/// both ways) and the tiny LLaVA + Pixtral (pixtral-12b's layout: no merger, biased projector; mk_tiny_llava_pixtral.py, Hugging Face only, #206)
/// have their references from siglip_vl_reference.py too, as do the tiny InternVL checkpoints (InternViT with a class row per tile,
/// layer scales, pixel shuffle and the LayerNorm-GELU projector, tiles then the thumbnail framed by &lt;img&gt; / &lt;/img&gt;; -rms: the 6B ViT's RMS
/// norms with full-width query / key norms; mk_tiny_siglip_vl.py, both ways since #137) and the tiny MiniCPM-V 4.6 checkpoints (SigLIP tower with NaViT
/// position buckets, the window-attention ViT merger and the 2×2 DownsampleMLP on an overview plus slices, the &lt;image&gt; / &lt;slice&gt; prompt with
/// the image id, Qwen3.5 text model; -4x: without the ViT merger; mk_tiny_minicpmv.py, both ways) and the tiny MiniCPM-V 4.7 ones (the same
/// tower, the image on one canvas of M-RoPE positions, which must equal transformers'; mk_tiny_minicpmv.py --v47, GGUF variants only). The tiny
/// perceiver-resampler MiniCPM-V checkpoints (openbmb's remote code:
/// tiny-random-minicpmv4_5 with the SigLIP tower and a Qwen3 text model, tiny-random-minicpmv2_5 with the Idefics2 tower, row buckets, the 2.5 slice
/// framing and a Llama 3 text model; mk_tiny_minicpmv_resampler.py, llama.cpp's legacy MiniCPM-V converter, GGUF variants only) have their references
/// from minicpmv_resampler_reference.py. The tiny PaliGemma / PaliGemma 2
/// checkpoints (SigLIP tower and linear projector, the images first and the whole prompt one bidirectional prefix; mk_tiny_paligemma.py
/// paligemma-vl / paligemma2-vl, Hugging Face only) have their references from siglip_vl_reference.py with token_type_ids. The tiny LFM3-VL checkpoint
/// (gated depthwise-convolution and grouped-query attention layers with q/k norms, the Qwen2-VL merger, the LFM3 hybrid language model;
/// mk_tiny_siglip_vl.py lfm3_vl, both ways since #155) has its reference from hf_image_reference.py (160×96), as does the tiny Inkling 2 Small checkpoint
/// (class row, pre-norm, layer scales, pairwise 2-D rope, the 2×2 merger MLP, the block-residual language model with image rows past its embedding
/// norm; mk_tiny_inkling2.py small-vl, 96×64, both ways). The tiny Kimi-VL and K2.5 checkpoints (MoonViT: complex 2-D rope, bicubic position
/// grid, the 2×2 merger MLP, the DeepSeek-V3 latent decoder; mk_tiny_kimi_vl.py, both ways since #168; -native: K2.5 in transformers' native kimi_k25
/// names with the q / k rows permuted for its rotate-half rope, mk_tiny_kimi_vl.py --native) share reference_image.json. The tiny Llama 4 (class row per tile after its
/// patches, pairwise 2-D rope, pre / post LayerNorms, pixel shuffle and the GELU adapter, tiles then the global view with the tile separators of
/// Llama4Processor, the Llama 4 MoE text model; mk_tiny_llama4_vl.py, GGUF variant only) has its reference from siglip_vl_reference.py.
/// </summary>
public class TinyQwenVlImageTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>The synthetic normalized image of hf_image_reference.py, interleaved RGB.</summary>
    internal static float[] SineImage(int width, int height)
    {
        var v = new float[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    v[(y * width + x) * 3 + c] = (float)Math.Sin(0.031 * x + 0.017 * (c + 1) * y + 0.5 * c);
                }
            }
        }

        return v;
    }

    [Theory]
    [InlineData("tiny-random-qwen2-vl-wide", false)]
    [InlineData("tiny-random-qwen2-vl-wide", true)]
    [InlineData("tiny-random-qwen2-5-vl-wide", false)]
    [InlineData("tiny-random-qwen2-5-vl-wide", true)]
    [InlineData("tiny-random-paddleocr-vl", false)]
    [InlineData("tiny-random-paddleocr-vl", true)]
    [InlineData("tiny-random-glm4v", false)]
    [InlineData("tiny-random-glm4v", true)]
    [InlineData("tiny-random-hunyuan-vl", false)]
    [InlineData("tiny-random-hunyuan-vl", true)]
    [InlineData("tiny-random-cogvlm", false)]
    [InlineData("tiny-random-cogvlm", true)]
    [InlineData("tiny-random-lfm2-vl", false)]
    [InlineData("tiny-random-lfm2-vl", true)]
    [InlineData("tiny-random-paligemma-vl", false)]
    [InlineData("tiny-random-paligemma-vl", true)]
    [InlineData("tiny-random-paligemma2-vl", false)]
    [InlineData("tiny-random-paligemma2-vl", true)]
    [InlineData("tiny-random-paligemma2-vl-window", false)]
    [InlineData("tiny-random-paligemma2-vl-window", true)]
    [InlineData("tiny-random-inkling2-small-vl", false)]
    [InlineData("tiny-random-inkling2-small-vl", true)]
    [InlineData("tiny-random-mistral3-vl", false)]
    [InlineData("tiny-random-mistral3-vl", true)]
    [InlineData("tiny-random-llava-pixtral", false)]
    [InlineData("tiny-random-llava-pixtral", true)]
    [InlineData("tiny-random-minicpmv4_6", false)]
    [InlineData("tiny-random-minicpmv4_6", true)]
    [InlineData("tiny-random-minicpmv4_6-4x", false)]
    [InlineData("tiny-random-minicpmv4_6-4x", true)]
    [InlineData("tiny-random-minicpmv4_7", false)]
    [InlineData("tiny-random-minicpmv4_7", true)]
    [InlineData("tiny-random-minicpmv4_7-4x", false)]
    [InlineData("tiny-random-minicpmv4_7-4x", true)]
    [InlineData("tiny-random-minicpmv4_7-moe", false)]
    [InlineData("tiny-random-minicpmv4_7-moe", true)]
    [InlineData("tiny-random-minicpmv4_5", false)]
    [InlineData("tiny-random-minicpmv4_5", true)]
    [InlineData("tiny-random-minicpmv2_5", false)]
    [InlineData("tiny-random-minicpmv2_5", true)]
    [InlineData("tiny-random-internvl", false)]
    [InlineData("tiny-random-internvl", true)]
    [InlineData("tiny-random-internvl-rms", false)]
    [InlineData("tiny-random-internvl-rms", true)]
    [InlineData("tiny-random-kimi-vl", false)]
    [InlineData("tiny-random-kimi-vl", true)]
    [InlineData("tiny-random-kimi-k25-vl", false)]
    [InlineData("tiny-random-kimi-k25-vl", true)]
    [InlineData("tiny-random-kimi-k25-vl-native", false)]
    [InlineData("tiny-random-kimi-k25-vl-native", true)]
    [InlineData("tiny-random-lfm3-vl", false)]
    [InlineData("tiny-random-lfm3-vl", true)]
    [InlineData("tiny-random-gemma4-vl", false)]
    [InlineData("tiny-random-gemma4-vl", true)]
    public void Tiny_qwen_vl_image_prompt_matches_transformers(string name, bool gpu)
    {
        string dir = Path.Combine(Home, "models/hf", name);
        string refPath = Path.Combine(dir, "reference_image.json");
        Assert.SkipUnless(File.Exists(refPath), $"{name} or its reference_image.json not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        // #141's assets kept the HF patch kernel at full f32 precision; the references (and the mmproj) use its f16 values, so an old extract misses
        // them by ~2e-3 (#1133). #172 re-uploaded the checkpoints with the kernel rounded.
        Assert.True(name is not ("tiny-random-minicpmv4_5" or "tiny-random-minicpmv2_5") || PatchKernelIsF16(Path.Combine(dir, "model.safetensors")),
            $"{name}: stale #141 checkpoint (patch kernel not at f16 values); re-extract artifact models/tiny-minicpmv-resampler-assets-issue-172.tar.gz into ~/models");
        // The reference's greedy step 9 is a near tie (14.2145 vs 14.2117) that the default f16 KV cache flips on the CPU, Vulkan and CUDA; with an
        // f32 cache all three reproduce its margin and the whole continuation (#173).
        bool f32Kv = name == "tiny-random-paligemma2-vl";
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = dir,
            Devices = [slot!], ContextLength = 256, ImageTokens = new ImageTokenLimits(null, 128),
            KvCacheType = f32Kv ? Sharplight.Tensors.DataType.F32 : null,
        }, cancellationToken: TestContext.Current.CancellationToken));
        CheckImagePrompt(model, refPath, name, gpu);
    }

    [Theory]
    [InlineData("tiny-random-qwen2-vl-wide", false)]
    [InlineData("tiny-random-qwen2-vl-wide", true)]
    [InlineData("tiny-random-qwen2-5-vl-wide", false)]
    [InlineData("tiny-random-qwen2-5-vl-wide", true)]
    [InlineData("tiny-random-paddleocr-vl", false)]
    [InlineData("tiny-random-paddleocr-vl", true)]
    [InlineData("tiny-random-glm4v", false)]
    [InlineData("tiny-random-glm4v", true)]
    [InlineData("tiny-random-hunyuan-vl", false)]
    [InlineData("tiny-random-hunyuan-vl", true)]
    [InlineData("tiny-random-cogvlm", false)]
    [InlineData("tiny-random-cogvlm", true)]
    [InlineData("tiny-random-gemma3-vl", false)]
    [InlineData("tiny-random-gemma3-vl", true)]
    [InlineData("tiny-random-gemma4-vl", false)]
    [InlineData("tiny-random-gemma4-vl", true)]
    [InlineData("tiny-random-idefics3", false)]
    [InlineData("tiny-random-idefics3", true)]
    [InlineData("tiny-random-lfm2-vl", false)]
    [InlineData("tiny-random-lfm2-vl", true)]
    [InlineData("tiny-random-mistral3-vl", false)]
    [InlineData("tiny-random-mistral3-vl", true)]
    [InlineData("tiny-random-internvl", false)]
    [InlineData("tiny-random-internvl", true)]
    [InlineData("tiny-random-internvl-rms", false)]
    [InlineData("tiny-random-internvl-rms", true)]
    [InlineData("tiny-random-minicpmv4_6", false)]
    [InlineData("tiny-random-minicpmv4_6", true)]
    [InlineData("tiny-random-minicpmv4_6-4x", false)]
    [InlineData("tiny-random-minicpmv4_6-4x", true)]
    [InlineData("tiny-random-minicpmv4_7", false)]
    [InlineData("tiny-random-minicpmv4_7", true)]
    [InlineData("tiny-random-minicpmv4_7-4x", false)]
    [InlineData("tiny-random-minicpmv4_7-4x", true)]
    [InlineData("tiny-random-minicpmv4_5", false)]
    [InlineData("tiny-random-minicpmv4_5", true)]
    [InlineData("tiny-random-minicpmv2_5", false)]
    [InlineData("tiny-random-minicpmv2_5", true)]
    [InlineData("tiny-random-lfm3-vl", false)]
    [InlineData("tiny-random-lfm3-vl", true)]
    [InlineData("tiny-random-inkling2-small-vl", false)]
    [InlineData("tiny-random-inkling2-small-vl", true)]
    [InlineData("tiny-random-kimi-vl", false)]
    [InlineData("tiny-random-kimi-vl", true)]
    [InlineData("tiny-random-kimi-k25-vl", false)]
    [InlineData("tiny-random-kimi-k25-vl", true)]
    [InlineData("tiny-random-llama4-vl", false)]
    [InlineData("tiny-random-llama4-vl", true)]
    public void Tiny_vl_gguf_mmproj_image_prompt_matches_transformers(string name, bool gpu)
    {
        string refPath = Path.Combine(Home, "models/hf", name, "reference_image.json");
        string gguf = Path.Combine(Home, "models/gguf", $"{name}-f32.gguf");
        string mmproj = Path.Combine(Home, "models/gguf", $"mmproj-{name}-f32.gguf");
        Assert.SkipUnless(File.Exists(refPath) && File.Exists(gguf) && File.Exists(mmproj), $"{name}: reference_image.json, GGUF or mmproj not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 256, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj }, ImageTokens = new ImageTokenLimits(null, 128),
        }, cancellationToken: TestContext.Current.CancellationToken));
        CheckImagePrompt(model, refPath, name + " GGUF", gpu);
    }

    // Whether the F32 vpm.embeddings.patch_embedding.weight of a single-file safetensors checkpoint holds only values f16 represents exactly.
    internal static bool PatchKernelIsF16(string path)
    {
        using var file = File.OpenRead(path);
        using var reader = new BinaryReader(file);
        long headerLength = reader.ReadInt64();
        using var header = JsonDocument.Parse(reader.ReadBytes((int)headerLength));
        var tensor = header.RootElement.GetProperty("vpm.embeddings.patch_embedding.weight");
        Assert.Equal("F32", tensor.GetProperty("dtype").GetString());
        var offsets = tensor.GetProperty("data_offsets").EnumerateArray().Select(e => e.GetInt64()).ToArray();
        file.Position = 8 + headerLength + offsets[0];
        var values = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(reader.ReadBytes((int)(offsets[1] - offsets[0])));
        foreach (float v in values)
        {
            if ((float)(Half)v != v)
            {
                return false;
            }
        }

        return true;
    }

    // The tower's embeddings, the prompt's top logits and the greedy continuation against reference_image.json.
    private static void CheckImagePrompt(LlmModel model, string refPath, string name, bool gpu)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(refPath));
        var r = doc.RootElement;
        int width = r.GetProperty("width").GetInt32();
        int height = r.GetProperty("height").GetInt32();
        var expected = r.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        using var vision = model.CreateVisionEncoder();
        var image = r.TryGetProperty("overview_width", out var overviewWidth)
            ? SlicedImage(vision.Preprocessor, width, height, r.GetProperty("tile_columns").GetInt32(), r.GetProperty("tile_rows").GetInt32(),
                overviewWidth.GetInt32(), r.GetProperty("overview_height").GetInt32())
            : r.TryGetProperty("thumbnail_width", out var thumbnailWidth)
            ? ViewsImage(vision.Preprocessor, width, height, r.GetProperty("tile_columns").GetInt32(), r.GetProperty("tile_rows").GetInt32(),
                thumbnailWidth.GetInt32(), r.GetProperty("thumbnail_height").GetInt32())
            : r.TryGetProperty("tile_columns", out var tileColumns)
            ? TiledImage(vision.Preprocessor, width, height, tileColumns.GetInt32(), r.GetProperty("tile_rows").GetInt32())
            : vision.Preprocessor.Patchify(SineImage(width, height), width, height);
        Assert.Equal(r.GetProperty("image_tokens").GetInt32(), image.TokenCount);
        var embeddings = vision.EncodeToArray(image);
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"{name} ({(gpu ? TestGpu.ProviderName : "CPU")}): embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        // The GPU's reduced-precision accumulation leaves ~5e-4 relative rms on the GLM-4V and HunyuanVL towers (O(1) outputs after their norms).
        Assert.True(maxAbs < (gpu ? 3e-3f : 2e-4f), $"embeddings differ by {maxAbs}");

        var promptIds = r.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var mm = Multimodal(model).Assemble(new MultimodalContext(model.Definition, t => Single(model, t)), promptIds, [image], 0);
        if (r.TryGetProperty("expanded_ids", out var expandedIds))
        {
            // The processor's own prompt layout: the text rows equal its tokens, the image rows sit where it puts image tokens.
            var hf = expandedIds.EnumerateArray().Select(e => e.GetInt32()).ToArray();
            Assert.Equal(hf.Length, mm.Length);
            int imageId = hf.GroupBy(t => t).MaxBy(g => g.Count())!.Key;
            for (int i = 0; i < hf.Length; i++)
            {
                Assert.Equal(hf[i], mm.ImageIndex[i] >= 0 ? imageId : mm.Tokens[i]);
            }
        }

        if (r.TryGetProperty("positions", out var positions))
        {
            // The reference's M-RoPE positions [T, H, W] per prompt row (MiniCPM-V 4.7's canvas).
            var axes = positions.EnumerateArray().Select(a => a.EnumerateArray().Select(e => e.GetInt32()).ToArray()).ToArray();
            for (int a = 0; a < axes.Length; a++)
            {
                Assert.Equal(axes[a], Enumerable.Range(0, mm.Length).Select(i => mm.Positions[i * mm.PositionAxes + a]).ToArray());
            }

            Assert.Equal(axes.Max(x => x.Max()) + 1, mm.NextPosition);
        }

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var logits = session.Process(mm, [embeddings]);
        var topIds = r.GetProperty("top_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var topLogits = r.GetProperty("top_logits").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < 5; i++)
        {
            Assert.True(Math.Abs(logits[topIds[i]] - topLogits[i]) < (gpu ? 5e-2f : 1e-2f), $"logit {topIds[i]}: {logits[topIds[i]]} vs {topLogits[i]}");
        }

        var greedy = r.GetProperty("greedy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var ids = new List<int>();
        int next = Enumerable.Range(0, logits.Length).MaxBy(i => logits[i]);
        while (ids.Count < greedy.Length)
        {
            ids.Add(next);
            var l = session.Process([next]);
            next = Enumerable.Range(0, l.Length).MaxBy(i => l[i]);
        }

        // A near tie of the reference (top-2 margin within twice the logit tolerance) may flip: the runner-up is accepted there and the
        // continuations part, so the comparison stops at that step (#158).
        int compared = greedy.Length;
        if (r.TryGetProperty("greedy_margins", out var marginsJson) && r.TryGetProperty("greedy_runner_up", out var runnerUpJson))
        {
            var margins = marginsJson.EnumerateArray().Select(e => e.GetSingle()).ToArray();
            var runnerUp = runnerUpJson.EnumerateArray().Select(e => e.GetInt32()).ToArray();
            int k = Enumerable.Range(0, greedy.Length).FirstOrDefault(i => ids[i] != greedy[i], greedy.Length);
            if (k < greedy.Length && margins[k] < 2 * (gpu ? 5e-2f : 1e-2f) && ids[k] == runnerUp[k])
            {
                Console.Error.WriteLine($"{name} ({(gpu ? TestGpu.ProviderName : "CPU")}): greedy step {k} takes the runner-up {ids[k]} of a near tie (margin {margins[k]})");
                compared = k;
            }
        }

        Assert.Equal(greedy[..compared], ids.Take(compared).ToArray());
    }

    /// <summary>
    /// The views of siglip_vl_reference.py's tiled image: the tiles of a <paramref name="columns"/> × <paramref name="rows"/> grid cut from the sine
    /// image of the whole canvas and an overview holding the negated sine pattern of one tile.
    /// </summary>
    private static PreprocessedImage TiledImage(VisionPreprocessor pre, int width, int height, int columns, int rows)
    {
        int tile = width / columns;
        var canvas = SineImage(width, height);
        var tiles = new List<float[]>();
        for (int ty = 0; ty < rows; ty++)
        {
            for (int tx = 0; tx < columns; tx++)
            {
                var view = new float[3 * tile * tile];
                for (int y = 0; y < tile; y++)
                {
                    Array.Copy(canvas, 3 * ((ty * tile + y) * width + tx * tile), view, 3 * y * tile, 3 * tile);
                }

                tiles.Add(view);
            }
        }

        var overview = SineImage(tile, tile).Select(v => -v).ToArray();
        return pre.PatchifyTiles(overview, tiles, columns, rows);
    }

    /// <summary>
    /// The views of siglip_vl_reference.py's LFM2-VL image: the tiles of a <paramref name="columns"/> × <paramref name="rows"/> grid cut from the sine
    /// image of the whole canvas and a thumbnail of its own size holding the negated sine pattern.
    /// </summary>
    private static PreprocessedImage ViewsImage(VisionPreprocessor pre, int width, int height, int columns, int rows, int thumbnailWidth, int thumbnailHeight)
    {
        int tile = width / columns;
        var canvas = SineImage(width, height);
        var views = new List<(float[], int, int)>();
        for (int ty = 0; ty < rows; ty++)
        {
            for (int tx = 0; tx < columns; tx++)
            {
                var view = new float[3 * tile * tile];
                for (int y = 0; y < tile; y++)
                {
                    Array.Copy(canvas, 3 * ((ty * tile + y) * width + tx * tile), view, 3 * y * tile, 3 * tile);
                }

                views.Add((view, tile, tile));
            }
        }

        views.Add((SineImage(thumbnailWidth, thumbnailHeight).Select(v => -v).ToArray(), thumbnailWidth, thumbnailHeight));
        return pre.PatchifyViews(views, columns, rows);
    }

    /// <summary>
    /// The views of siglip_vl_reference.py's MiniCPM-V image: an overview of its own size holding the negated sine pattern first, then the slices of a
    /// <paramref name="columns"/> × <paramref name="rows"/> grid cut from the sine image of the whole canvas.
    /// </summary>
    private static PreprocessedImage SlicedImage(VisionPreprocessor pre, int width, int height, int columns, int rows, int overviewWidth, int overviewHeight)
    {
        int sw = width / columns;
        int sh = height / rows;
        var canvas = SineImage(width, height);
        var views = new List<(float[], int, int)> { (SineImage(overviewWidth, overviewHeight).Select(v => -v).ToArray(), overviewWidth, overviewHeight) };
        for (int ty = 0; ty < rows; ty++)
        {
            for (int tx = 0; tx < columns; tx++)
            {
                var view = new float[3 * sw * sh];
                for (int y = 0; y < sh; y++)
                {
                    Array.Copy(canvas, 3 * ((ty * sh + y) * width + tx * sw), view, 3 * y * sw, 3 * sw);
                }

                views.Add((view, sw, sh));
            }
        }

        return pre.PatchifyViews(views, columns, rows);
    }

    private static int? Single(LlmModel model, string text)
    {
        var ids = model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
        return ids.Length == 1 ? ids[0] : null;
    }

    private static IMultimodalArchitecture Multimodal(LlmModel model)
        => model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal)
            ? multimodal
            : throw new InvalidOperationException($"No multimodal prompt assembly for {model.Definition.Architecture}.");
}
