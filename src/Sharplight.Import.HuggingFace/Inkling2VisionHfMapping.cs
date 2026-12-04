using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Vision tower of Hugging Face Inkling 2 checkpoints (<c>vision_config</c> of model type <c>inkling2_vision</c>) → the canonical vision vocabulary
/// documented on <c>Sharplight.Vision.VisionParameters</c>, with the same keys as the GGUF <c>inkling2v</c> mmproj. Tensors in the release layout
/// (<c>model.visual.backbone.{embeddings,ln_pre,layers}</c>, <c>model.visual.proj_in</c> / <c>proj_out</c>) or transformers' module names
/// (<c>model.vision_tower.{embeddings,pre_layernorm,layers,merger}</c>): a ViT whose patch embedding is a bias-free linear map of (row, column,
/// channel) patches (permuted to the canonical (channel, row, column) kernel), the class row <c>class_embedding</c> + <c>cls_position_embedding</c>, the
/// learned <c>posemb_grid_size</c>² position grid (PyTorch's bilinear resize with align_corners off), the LayerNorm <c>ln_pre</c> over every trunk row,
/// pre-norm blocks with layer scales (<c>ls_1</c> / <c>ls_2</c>) and exact GELU, transformers' rotate_pairwise axial rope (base
/// <c>rope_parameters.rope_theta</c>), the 2×2 merge (<c>adapter_merge_size</c>) and the projector MLP <c>proj_in</c> → GELU → <c>proj_out</c>.
/// The image processor (Inkling2ImageProcessor) does not resize: it pads to whole merge units with −1 on the 0-255 scale; the placeholder is the
/// processor's <c>image_token</c> (processor_config.json, default <c>&lt;|unused_200054|&gt;</c>).
/// </summary>
internal static partial class Inkling2VisionHfMapping
{
    private const string ReleasePrefix = "model.visual.";
    private const string ModulePrefix = "model.vision_tower.";

    [GeneratedRegex(@"^layers\.(\d+)\.(.+)$")]
    private static partial Regex Layer();

    /// <summary>Tower tensors outside the layers, both layouts (below the prefixes) → canonical name.</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["backbone.embeddings.class_embedding"] = "vision.class_embedding",
        ["embeddings.class_embedding"] = "vision.class_embedding",
        ["backbone.embeddings.cls_position_embedding"] = "vision.class_position_embedding",
        ["embeddings.cls_position_embedding"] = "vision.class_position_embedding",
        ["backbone.ln_pre.weight"] = "vision.pre_norm.weight",
        ["backbone.ln_pre.bias"] = "vision.pre_norm.bias",
        ["pre_layernorm.weight"] = "vision.pre_norm.weight",
        ["pre_layernorm.bias"] = "vision.pre_norm.bias",
        ["proj_in.weight"] = "vision.merger.up.weight",
        ["proj_in.bias"] = "vision.merger.up.bias",
        ["merger.linear_1.weight"] = "vision.merger.up.weight",
        ["merger.linear_1.bias"] = "vision.merger.up.bias",
        ["proj_out.weight"] = "vision.merger.down.weight",
        ["proj_out.bias"] = "vision.merger.down.bias",
        ["merger.linear_2.weight"] = "vision.merger.down.weight",
        ["merger.linear_2.bias"] = "vision.merger.down.bias",
    };

    /// <summary>Per-layer tensors, both layouts → canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["ln_1.weight"] = "input_norm.weight",
        ["ln_1.bias"] = "input_norm.bias",
        ["layernorm_before.weight"] = "input_norm.weight",
        ["layernorm_before.bias"] = "input_norm.bias",
        ["ln_2.weight"] = "post_attention_norm.weight",
        ["ln_2.bias"] = "post_attention_norm.bias",
        ["layernorm_after.weight"] = "post_attention_norm.weight",
        ["layernorm_after.bias"] = "post_attention_norm.bias",
        ["ls_1.gamma"] = "attention.layer_scale",
        ["lambda_1"] = "attention.layer_scale",
        ["ls_2.gamma"] = "mlp.layer_scale",
        ["lambda_2"] = "mlp.layer_scale",
        ["mlp.c_fc.weight"] = "mlp.up.weight",
        ["mlp.c_fc.bias"] = "mlp.up.bias",
        ["mlp.fc1.weight"] = "mlp.up.weight",
        ["mlp.fc1.bias"] = "mlp.up.bias",
        ["mlp.c_proj.weight"] = "mlp.down.weight",
        ["mlp.c_proj.bias"] = "mlp.down.bias",
        ["mlp.fc2.weight"] = "mlp.down.weight",
        ["mlp.fc2.bias"] = "mlp.down.bias",
        ["self_attn.q_proj.weight"] = "attention.q.weight",
        ["self_attn.q_proj.bias"] = "attention.q.bias",
        ["self_attn.k_proj.weight"] = "attention.k.weight",
        ["self_attn.k_proj.bias"] = "attention.k.bias",
        ["self_attn.v_proj.weight"] = "attention.v.weight",
        ["self_attn.v_proj.bias"] = "attention.v.bias",
        ["self_attn.out_proj.weight"] = "attention.o.weight",
        ["self_attn.out_proj.bias"] = "attention.o.bias",
    };

    /// <summary>Whether <paramref name="name"/> belongs to the tower or its projector.</summary>
    /// <param name="name">The checkpoint's tensor name.</param>
    public static bool IsVisionTensor(string name) => name.StartsWith(ReleasePrefix, StringComparison.Ordinal) || name.StartsWith(ModulePrefix, StringComparison.Ordinal);

    /// <summary>Adds <c>{architecture}.vision.*</c> when the checkpoint has a <c>vision_config</c>.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="md">Receives the entries.</param>
    /// <param name="architecture">The text architecture the tower belongs to.</param>
    /// <param name="textHiddenSize">Width of the language model's embeddings.</param>
    public static void AddVisionHyperParameters(HfConfig c, IDictionary<string, object> md, string architecture, int textHiddenSize)
    {
        if (QwenVisionHfMapping.VisionConfig(c) is not { } vc)
        {
            return;
        }

        string a = architecture + ".vision.";
        int? IntOf(params string[] keys)
        {
            foreach (var k in keys)
            {
                if (vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number)
                {
                    return v.GetInt32();
                }
            }

            return null;
        }

        double? DoubleOf(string k) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;
        if (vc.TryGetProperty("hidden_act", out var act) && act.GetString() is { } activation && activation != "gelu")
        {
            throw new NotSupportedException($"inkling2: vision_config.hidden_act '{activation}' is not supported (only gelu).");
        }

        int hidden = IntOf("hidden_size") ?? 1024;
        int patch = IntOf("native_patch_size", "patch_size") ?? 20;
        int merge = IntOf("adapter_merge_size", "spatial_merge_size") ?? 2;
        int grid = IntOf("posemb_grid_size") ?? 32;
        double theta = 10000.0;
        if (vc.TryGetProperty("rope_parameters", out var rope) && rope.ValueKind == JsonValueKind.Object)
        {
            if (rope.TryGetProperty("rope_type", out var type) && type.GetString() is { } ropeType && ropeType != "axial")
            {
                throw new NotSupportedException($"inkling2: vision rope_type '{ropeType}' is not supported (only axial).");
            }

            if (rope.TryGetProperty("rope_theta", out var t) && t.ValueKind == JsonValueKind.Number)
            {
                theta = t.GetDouble();
            }
        }

        md[a + "layer_count"] = IntOf("num_hidden_layers") ?? 23;
        md[a + "hidden_size"] = hidden;
        md[a + "ffn_hidden_size"] = IntOf("intermediate_size") ?? (int)(hidden * (DoubleOf("mlp_ratio") ?? 4.0));
        md[a + "head_count"] = IntOf("num_attention_heads") ?? 16;
        md[a + "norm_eps"] = (float)(DoubleOf("layer_norm_eps") ?? 1e-5);
        md[a + "activation"] = "gelu";
        md[a + "class_token"] = true;
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = IntOf("num_channels") ?? 3;
        md[a + "spatial_merge_size"] = merge;
        md[a + "position_embedding_count"] = grid * grid;
        md[a + "position_embedding.interpolation"] = "bilinear_half_pixel";
        md[a + "rope.base"] = (float)theta;
        md[a + "rope.layout"] = "pairwise";
        md[a + "out_hidden_size"] = IntOf("text_hidden_size") ?? textHiddenSize;
        md[a + "merger.activation"] = "gelu";
        md[a + "resize.mode"] = "pad";
        md[a + "resize.pad_value"] = -1f;
        // llama.cpp's image token bounds (set_limit_image_tokens(1, 4096)); the reference processor has none.
        long unit = (long)patch * patch * merge * merge;
        md[a + "min_pixels"] = unit;
        md[a + "max_pixels"] = 4096 * unit;

        using var processor = ReadJson(Path.Combine(c.Directory, "processor_config.json"));
        using var preprocessor = ReadJson(Path.Combine(c.Directory, "preprocessor_config.json"));
        JsonElement? imageProcessor = processor is not null && processor.RootElement.TryGetProperty("image_processor", out var ip) && ip.ValueKind == JsonValueKind.Object ? ip
            : preprocessor?.RootElement;
        float[]? Floats(string k) => imageProcessor is { } p && p.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Array
            ? [.. v.EnumerateArray().Select(x => (float)x.GetDouble())]
            : null;
        md[a + "image_mean"] = Floats("image_mean") ?? [0.5f, 0.5f, 0.5f];
        md[a + "image_std"] = Floats("image_std") ?? [0.5f, 0.5f, 0.5f];
        md[a + "image_token"] = processor is not null && processor.RootElement.TryGetProperty("image_token", out var token) && token.GetString() is { } text
            ? text
            : "<|unused_200054|>";
    }

    /// <summary>Maps one tower or projector tensor; null when it has no canonical counterpart.</summary>
    /// <param name="rawName">The checkpoint's tensor name.</param>
    /// <param name="t">The tensor.</param>
    /// <param name="channels">Image channels.</param>
    public static WeightInfo? MapVisionTensor(string rawName, SafetensorsTensor t, int channels)
    {
        string name = rawName.StartsWith(ReleasePrefix, StringComparison.Ordinal) ? rawName[ReleasePrefix.Length..] : rawName[ModulePrefix.Length..];
        var w = t.ToWeightInfo();
        if (name is "backbone.embeddings.patch_embedding.weight" or "embeddings.patch_embedding.weight")
        {
            // nn.Linear [hidden, p·p·C] over (row, column, channel) patches → the canonical kernel [hidden, C·p·p] in (channel, row, column) order,
            // as llama.cpp's converter lays it out for its patch convolution.
            return w.TransposeRowBlocks("vision.patch_embed.weight", w.Shape[1].Fixed / channels, channels);
        }

        if (name is "backbone.embeddings.position_embedding" or "embeddings.position_embedding.weight" or "embeddings.position_embedding")
        {
            return WeightValues.ToF32(w, "vision.position_embedding.weight");
        }

        if (s_global.TryGetValue(name, out var globalName))
        {
            return Plain(w, globalName);
        }

        if (name.StartsWith("backbone.", StringComparison.Ordinal))
        {
            name = name["backbone.".Length..];
        }

        var m = Layer().Match(name);
        return m.Success && s_layer.TryGetValue(m.Groups[2].Value, out var layerName) ? Plain(w, $"vision.layers.{m.Groups[1].Value}.{layerName}") : null;
    }

    private static WeightInfo Plain(WeightInfo w, string name) => w.Shape.Rank == 1 ? WeightValues.ToF32(w, name) : WeightTransforms.Plain(w, name);

    private static JsonDocument? ReadJson(string path) => File.Exists(path) ? JsonDocument.Parse(File.ReadAllBytes(path)) : null;
}
