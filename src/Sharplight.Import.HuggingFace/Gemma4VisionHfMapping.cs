using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The image tower of Hugging Face Gemma 4 checkpoints (#2136) → the canonical vision vocabulary documented on <c>Sharplight.Vision.VisionParameters</c>,
/// with the same keys and weights as the GGUF mmproj of the same checkpoint (<c>ClipGgufMapping</c>):
/// <list type="bullet">
/// <item><c>gemma4</c> (<c>Gemma4ForConditionalGeneration</c>, <c>vision_config.model_type</c> <c>gemma4_vision</c>: E2B, E4B, 26B-A4B, 31B) is the
/// <c>gemma4v</c> tower: <c>model.vision_tower.*</c> (<c>Gemma4VisionModel</c>: the bias-free patch embedding over (row, column, channel) pixels,
/// reordered to the mmproj's (channel, row, column) convolution kernel; the two axial position tables; RMS sandwich blocks with q / k norms and
/// clippable linears whose scalar <c>input_min</c> / <c>input_max</c> / <c>output_min</c> / <c>output_max</c> bounds sit next to the
/// <c>linear.weight</c>; <c>std_bias</c> / <c>std_scale</c> when <c>vision_config.standardize</c>) and <c>model.embed_vision.embedding_projection</c>
/// (the projection after the weightless RMS norm).</item>
/// <item><c>gemma4_unified</c> (<c>Gemma4UnifiedForConditionalGeneration</c>, <c>gemma4_unified_vision</c>: 12B) is the encoder-free <c>gemma4uv</c>
/// tower: <c>model.vision_embedder.*</c> (<c>Gemma4UnifiedVisionEmbedder</c>: LayerNorm over the 48×48 patch, the patch embedding with bias, LayerNorm,
/// the axial position tables stored [positions, 2, hidden], LayerNorm) and <c>model.embed_vision.embedding_projection</c>. The patch's (row, column,
/// channel) order is reordered to (channel, row, column) in the first LayerNorm and the patch embedding, as llama.cpp's converter does.</item>
/// </list>
/// The language model's image rows attend to each other in the sliding-window layers when <c>text_config.use_bidirectional_attention</c> is
/// <c>vision</c> (the mmproj path infers it from the projection width). The processor's token budget is <c>processor_config.json</c>'s
/// <c>image_processor.max_soft_tokens</c> (280). The audio towers (<c>model.audio_tower.*</c>, <c>model.embed_audio.*</c>) are <see cref="Gemma4AudioHfMapping"/>'s.
/// </summary>
internal static partial class Gemma4VisionHfMapping
{
    private const string TowerPrefix = "model.vision_tower.";
    private const string UnifiedPrefix = "model.vision_embedder.";
    private const string Projection = "model.embed_vision.embedding_projection.weight";

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.(.+)$")]
    private static partial Regex TowerLayer();

    /// <summary>Per-layer tensors of <c>Gemma4VisionEncoderLayer</c>, HF stem (without <c>.linear.weight</c> / <c>.weight</c>) → canonical stem.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["input_layernorm"] = "input_norm",
        ["post_attention_layernorm"] = "attention.post_norm",
        ["pre_feedforward_layernorm"] = "post_attention_norm",
        ["post_feedforward_layernorm"] = "mlp.post_norm",
        ["self_attn.q_norm"] = "attention.q_norm",
        ["self_attn.k_norm"] = "attention.k_norm",
        ["self_attn.q_proj"] = "attention.q",
        ["self_attn.k_proj"] = "attention.k",
        ["self_attn.v_proj"] = "attention.v",
        ["self_attn.o_proj"] = "attention.o",
        ["mlp.gate_proj"] = "mlp.gate",
        ["mlp.up_proj"] = "mlp.up",
        ["mlp.down_proj"] = "mlp.down",
    };

    /// <summary><c>Gemma4UnifiedVisionEmbedder</c>'s norms, HF stem → canonical stem (the mmproj's <c>v.patch_norm.1</c> / <c>.2</c> / <c>.3</c>).</summary>
    private static readonly Dictionary<string, string> s_unifiedNorms = new(StringComparer.Ordinal)
    {
        ["patch_ln1"] = "vision.patch_input_norm",
        ["patch_ln2"] = "vision.patch_norm",
        ["pos_norm"] = "vision.pre_norm",
    };

    /// <summary>The clamp bounds of a clippable linear.</summary>
    private static readonly string[] s_clamps = ["input_min", "input_max", "output_min", "output_max"];

    /// <summary>The checkpoint's <c>vision_config</c> when it is a Gemma 4 tower (<c>gemma4_vision</c> or <c>gemma4_unified_vision</c>), else null.</summary>
    /// <param name="c">The checkpoint's config.</param>
    public static JsonElement? VisionConfig(HfConfig c)
        => QwenVisionHfMapping.VisionConfig(c) is { } vc && vc.StringOrNull("model_type") is "gemma4_vision" or "gemma4_unified_vision" ? vc : null;

    /// <summary>Whether the checkpoint has a Gemma 4 image tower.</summary>
    /// <param name="c">The checkpoint's config.</param>
    public static bool HasTower(HfConfig c) => VisionConfig(c) is not null;

    private static bool IsUnified(JsonElement vc) => vc.StringOrNull("model_type") == "gemma4_unified_vision";

    /// <summary>Whether <paramref name="name"/> belongs to the image tower or its projection.</summary>
    /// <param name="name">The checkpoint's tensor name.</param>
    public static bool IsVisionTensor(string name)
        => name.StartsWith(TowerPrefix, StringComparison.Ordinal) || name.StartsWith(UnifiedPrefix, StringComparison.Ordinal)
        || name.StartsWith("model.embed_vision.", StringComparison.Ordinal);

    /// <summary>Adds <c>{architecture}.vision.*</c>.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="md">Receives the entries.</param>
    /// <param name="architecture">The text architecture the tower belongs to.</param>
    /// <exception cref="InvalidDataException">A required key is missing.</exception>
    /// <exception cref="NotSupportedException">The tower uses a setting the canonical tower does not support.</exception>
    public static void AddVisionHyperParameters(HfConfig c, IDictionary<string, object> md, string architecture)
    {
        var vc = VisionConfig(c) ?? throw new InvalidDataException("gemma4: config.json has no Gemma 4 vision_config.");
        string a = architecture + ".vision.";
        int patch = vc.Int("patch_size", 16);
        int pooling = vc.Int("pooling_kernel_size", 3);
        int textHidden = c.Int("hidden_size");
        int budget = MaxSoftTokens(c.Directory);
        bool unified = IsUnified(vc);
        int hidden = unified ? vc.Int("mm_embed_dim", 3840) : Required(vc, "hidden_size");
        if (vc.Int("output_proj_dims", hidden) != hidden)
        {
            throw new NotSupportedException($"gemma4: vision_config.output_proj_dims {vc.IntOrNull("output_proj_dims")} differs from the tower width {hidden}.");
        }

        md[a + "hidden_size"] = hidden;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = 3;
        md[a + "out_hidden_size"] = textHidden;
        md[a + "min_pixels"] = 0L;
        md[a + "merger.activation"] = "gelu";
        md[a + "merger.pool"] = true;
        md[a + "position_embedding.axial"] = true;
        md[a + "resize.mode"] = "fit_budget";
        md[a + "image_token"] = "<|image|>";
        md[a + "image_begin_token"] = "<|image>";
        md[a + "image_end_token"] = "<image|>";
        if (unified)
        {
            // gemma4uv: no blocks (one head keeps the parameters valid), torch's LayerNorm eps 1e-5 in the embedder, the multimodal embedder's RMS
            // norm at vision_config.rms_norm_eps, merged 48-pixel patches, plain mean pooling, pixels in [0, 1].
            int mergedPatch = vc.Int("model_patch_size", patch * pooling);
            md[a + "layer_count"] = 0;
            md[a + "ffn_hidden_size"] = 0;
            md[a + "head_count"] = 1;
            md[a + "norm_eps"] = 1e-5f;
            md[a + "merger.norm_eps"] = (float)vc.Double("rms_norm_eps", 1e-6);
            md[a + "activation"] = "gelu_tanh";
            md[a + "norm.type"] = "layer";
            md[a + "patch_size"] = mergedPatch;
            md[a + "spatial_merge_size"] = 1;
            md[a + "position_embedding_count"] = vc.Int("mm_posemb_size", 1120);
            md[a + "rope.base"] = 0f;
            md[a + "max_pixels"] = (long)budget * mergedPatch * mergedPatch;
            md[a + "merger.pool.scale"] = "mean";
            md[a + "image_mean"] = new[] { 0f, 0f, 0f };
            md[a + "image_std"] = new[] { 1f, 1f, 1f };
        }
        else
        {
            int heads = Required(vc, "num_attention_heads");
            if (vc.Int("num_key_value_heads", heads) != heads)
            {
                throw new NotSupportedException($"gemma4: vision_config.num_key_value_heads {vc.IntOrNull("num_key_value_heads")} differs from num_attention_heads {heads}.");
            }

            md[a + "layer_count"] = Required(vc, "num_hidden_layers");
            md[a + "ffn_hidden_size"] = Required(vc, "intermediate_size");
            md[a + "head_count"] = heads;
            if (vc.IntOrNull("head_dim") is { } headDim && headDim != hidden / heads)
            {
                md[a + "head_dim"] = headDim;
            }

            md[a + "norm_eps"] = (float)vc.Double("rms_norm_eps", 1e-6);
            md[a + "activation"] = vc.String("hidden_activation", "gelu_pytorch_tanh") switch
            {
                "gelu_pytorch_tanh" or "gelu_new" or "gelu_fast" => "gelu_tanh",
                "gelu" => "gelu",
                string other => throw new NotSupportedException($"gemma4: vision_config.hidden_activation '{other}' is not supported."),
            };
            md[a + "norm.type"] = "rms";
            md[a + "patch_size"] = patch;
            md[a + "spatial_merge_size"] = pooling;
            md[a + "position_embedding_count"] = vc.Int("position_embedding_size", 10 * 1024);
            md[a + "rope.base"] = (float)RopeTheta(vc);
            md[a + "max_pixels"] = (long)budget * pooling * pooling * patch * patch;
            md[a + "standardize"] = vc.Bool("standardize", false);
            md[a + "rope.layout"] = "split";
            md[a + "attention.scale"] = 1f;
            md[a + "attention.qk_norm"] = true;
            md[a + "attention.v_norm"] = true;
            md[a + "norm.placement"] = "sandwich";
            // The model feeds 2·pixel − 1 (Gemma4VisionPatchEmbedder) to pixels in [0, 1].
            md[a + "image_mean"] = new[] { 0.5f, 0.5f, 0.5f };
            md[a + "image_std"] = new[] { 0.5f, 0.5f, 0.5f };
        }

        // transformers' use_bidirectional_attention "vision": an image's rows attend to each other in the sliding-window layers (llama.cpp's
        // LLAMA_NON_CAUSAL_TYPE_SWA_ONLY); E2B / E4B leave it unset and stay causal.
        if (c.GetString("use_bidirectional_attention") is "vision")
        {
            md[a + "image_attention"] = "bidirectional_sliding";
        }
        else if (c.GetString("use_bidirectional_attention") is "all")
        {
            throw new NotSupportedException("gemma4: use_bidirectional_attention 'all' is not supported with the image tower.");
        }
    }

    /// <summary>Maps one tower or projection tensor; null when it has no canonical counterpart.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="name">The checkpoint's tensor name.</param>
    /// <param name="w">The tensor.</param>
    public static WeightInfo? MapVisionTensor(HfConfig c, string name, WeightInfo w)
    {
        var vc = VisionConfig(c) ?? throw new InvalidDataException("gemma4: config.json has no Gemma 4 vision_config.");
        if (name == Projection)
        {
            return WeightTransforms.Plain(w, "vision.merger.out.weight");
        }

        if (HfNames.TryStripPrefix(name, UnifiedPrefix, out string unified) && IsUnified(vc))
        {
            return MapUnified(unified, w, vc.Int("model_patch_size", vc.Int("patch_size", 16) * vc.Int("pooling_kernel_size", 3)));
        }

        if (!HfNames.TryStripPrefix(name, TowerPrefix, out string tower) || IsUnified(vc))
        {
            return null;
        }

        switch (tower)
        {
            case "patch_embedder.input_proj.weight":
                // A linear map of the patch's (row, column, channel) pixels → the convolution kernel's (channel, row, column) order.
                return PixelsChannelFirst(w, "vision.patch_embed.weight", 3);
            case "patch_embedder.position_embedding_table" when w.Shape.Rank == 3:
                // [2, positions, hidden] (x then y) as one [2·positions, hidden] table.
                return w.As("vision.position_embedding.weight", new Shape(w.Shape[0].Fixed * w.Shape[1].Fixed, w.Shape[2].Fixed));
            case "std_bias":
                return WeightTransforms.Plain(w, "vision.std_bias");
            case "std_scale":
                return WeightTransforms.Plain(w, "vision.std_scale");
        }

        if (TowerLayer().Match(tower) is not { Success: true } m)
        {
            return null;
        }

        string prefix = $"vision.layers.{m.Groups[1].Value}.";
        string suffix = m.Groups[2].Value;
        foreach (var (hf, canonical) in s_layer)
        {
            if (suffix == hf + ".weight" || suffix == hf + ".linear.weight")
            {
                return WeightTransforms.Plain(w, prefix + canonical + ".weight");
            }

            foreach (string clamp in s_clamps)
            {
                if (suffix == hf + "." + clamp)
                {
                    // Scalar bounds as the mmproj's one-element tensors.
                    return w.As(prefix + canonical + "." + clamp, new Shape(1));
                }
            }
        }

        return null;
    }

    private static WeightInfo? MapUnified(string name, WeightInfo w, int mergedPatch)
    {
        long pixels = (long)mergedPatch * mergedPatch;
        switch (name)
        {
            case "patch_dense.weight":
                return PixelsChannelFirst(w, "vision.patch_embed.weight", 3);
            case "patch_dense.bias":
                return WeightTransforms.Plain(w, "vision.patch_embed.bias");
            case "patch_ln1.weight" or "patch_ln1.bias" when w.Shape.Rank == 1 && w.Shape[0].Fixed == pixels * 3:
                {
                    // The LayerNorm over the patch's (row, column, channel) pixels, reordered as the patch embedding's input.
                    string target = "vision.patch_input_norm." + name["patch_ln1.".Length..];
                    return PixelsChannelFirst(w.As(w.Name, new Shape(1, pixels * 3)), target, 3).As(target, new Shape(pixels * 3));
                }
            case "pos_embedding" when w.Shape.Rank == 3 && w.Shape[1].Fixed == 2:
                return AxisMajorTables(w, "vision.position_embedding.weight");
        }

        int dot = name.LastIndexOf('.');
        return dot > 0 && s_unifiedNorms.TryGetValue(name[..dot], out var norm) && name[(dot + 1)..] is "weight" or "bias"
            ? WeightTransforms.Plain(w, norm + name[dot..])
            : null;
    }

    /// <summary>A linear map whose inputs are pixels laid out (row, column, channel) as one over (channel, row, column).</summary>
    private static WeightInfo PixelsChannelFirst(WeightInfo w, string name, int channels)
    {
        long inputs = w.Shape.Elements() / w.Shape[0].Fixed;
        return w.TransposeRowBlocks(name, inputs / channels, channels);
    }

    /// <summary><c>Gemma4UnifiedVisionEmbedder.pos_embedding</c> [positions, 2, hidden] as the canonical [2·positions, hidden] table (the x rows first).</summary>
    private static WeightInfo AxisMajorTables(WeightInfo w, string name)
    {
        long positions = w.Shape[0].Fixed;
        long hidden = w.Shape[2].Fixed;
        var source = w;
        var type = w.Type;
        return WeightInfo.Derived(name, type, new Shape(2 * positions, hidden), () =>
        {
            using var pooled = source.ReadPooled();
            var src = pooled.Span;
            int row = (int)(hidden * type.ElementSize);
            var dst = new byte[2 * positions * row];
            for (long p = 0; p < positions; p++)
            {
                for (int axis = 0; axis < 2; axis++)
                {
                    src.Slice((int)((p * 2 + axis) * row), row).CopyTo(dst.AsSpan((int)((axis * positions + p) * row), row));
                }
            }

            return dst;
        });
    }

    private static int Required(JsonElement vc, string key)
        => vc.IntOrNull(key) ?? throw new InvalidDataException($"gemma4: config.json vision_config.{key} is missing.");

    private static double RopeTheta(JsonElement vc)
        => vc.TryGetProperty("rope_parameters", out var rp) && rp.ValueKind == JsonValueKind.Object ? rp.Double("rope_theta", 100.0) : vc.Double("rope_theta", 100.0);

    /// <summary>The image processor's token budget: <c>processor_config.json</c>'s <c>image_processor.max_soft_tokens</c>, else 280.</summary>
    private static int MaxSoftTokens(string directory)
    {
        string path = Path.Combine(directory, "processor_config.json");
        if (!File.Exists(path))
        {
            return 280;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true });
        var root = doc.RootElement;
        return root.TryGetProperty("image_processor", out var ip) && ip.ValueKind == JsonValueKind.Object && ip.IntOrNull("max_soft_tokens") is { } tokens
            ? tokens
            : root.Int("image_seq_length", 280);
    }
}
