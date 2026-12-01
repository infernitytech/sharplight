using System.Text.Json;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Vision tower of Hy4-flash (HF <c>hy_v4_flash</c>, <c>vit.*</c> tensors of <c>HYV4FlashForConditionalGeneration</c>, <c>vision_config</c>) → the
/// canonical vision vocabulary documented on <c>Sharplight.Vision.VisionParameters</c>: what <c>ClipGgufMapping</c>'s <c>hy_v4_flash</c> projector
/// gives for llama.cpp's mmproj (there is no transformers class, llama.cpp is the reference). HunyuanVL's trunk (<see cref="HunyuanVlVisionHfMapping"/>,
/// which maps the tensors) with the tanh GELU llama.cpp runs for the config's "gelu" (#584: the tower was trained with tanh, Megatron's fused
/// bias-GELU under <c>bias_activation_fusion</c> on SigLIP2's tanh-GELU weights; the ports' exact GELU reads the key literally; docs/model-support.md
/// "Real tower (#481)") and the position grid resampled with the scale factor
/// (n + 0.1) / grid; the <c>rmsnorm_mlp_adapter</c> projector is an RMS norm per patch, the 2×2 convolution, exact GELU, the 1×1 convolution to the
/// text width and the newline column, without HunyuanVL's output projection and begin / end rows. Towers with another projector are not imported
/// (the checkpoint then loads as text).
/// </summary>
internal static class HyV4FlashVisionHfMapping
{
    /// <summary>The image placeholder of Hy4-flash's chat template.</summary>
    internal const string ImageToken = "<｜hy_image▁pad:opensource｜>";

    /// <summary>Whether <paramref name="name"/> belongs to the tower or its projector.</summary>
    public static bool IsVisionTensor(string name) => name.StartsWith("vit.", StringComparison.Ordinal);

    /// <summary>The tower's <c>vision_config</c>, or null without one or when its projector is another kind than <c>rmsnorm_mlp_adapter</c> with a pre-norm only.</summary>
    /// <param name="c">The checkpoint's config.</param>
    public static JsonElement? VisionConfig(HfConfig c)
        => QwenVisionHfMapping.VisionConfig(c) is { } vc
           && vc.TryGetProperty("projector_type", out var type) && type.ValueKind == JsonValueKind.String && type.GetString() == "rmsnorm_mlp_adapter"
           && (!vc.TryGetProperty("perceive_pre_norm", out var pre) || pre.ValueKind != JsonValueKind.False)
           && (!vc.TryGetProperty("perceive_post_norm", out var post) || post.ValueKind != JsonValueKind.True)
            ? vc : null;

    /// <summary>Adds <c>{architecture}.vision.*</c> when the checkpoint has a supported tower (<see cref="VisionConfig"/>).</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="md">Receives the entries.</param>
    /// <param name="architecture">The canonical architecture.</param>
    /// <param name="textHiddenSize">The language model's width, which the projector produces.</param>
    public static void AddVisionHyperParameters(HfConfig c, IDictionary<string, object> md, string architecture, int textHiddenSize)
    {
        if (VisionConfig(c) is not { } vc)
        {
            return;
        }

        string a = architecture + ".vision.";
        int? Optional(string k) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;
        int Int(string k) => Optional(k) ?? throw new InvalidDataException($"config.json vision_config.{k} is missing.");
        if (vc.TryGetProperty("hidden_act", out var act) && act.ValueKind == JsonValueKind.String && act.GetString() is not ("gelu" or "gelu_pytorch_tanh"))
        {
            throw new NotSupportedException($"vision_config.hidden_act '{act.GetString()}' is not supported.");
        }

        int patch = Int("patch_size");
        int side = Int("max_image_size") / patch;
        md[a + "layer_count"] = Int("num_hidden_layers");
        md[a + "hidden_size"] = Int("hidden_size");
        md[a + "ffn_hidden_size"] = Int("intermediate_size");
        md[a + "head_count"] = Int("num_attention_heads");
        md[a + "norm_eps"] = vc.TryGetProperty("rms_norm_eps", out var eps) && eps.ValueKind == JsonValueKind.Number ? (float)eps.GetDouble() : 1e-5f;
        md[a + "activation"] = "gelu_tanh";
        md[a + "norm.type"] = "layer";
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = Optional("num_channels") ?? 3;
        md[a + "spatial_merge_size"] = Optional("spatial_merge_size") ?? 2;
        md[a + "position_embedding_count"] = side * side;
        md[a + "position_embedding.interpolation"] = "bilinear_half_pixel";
        md[a + "position_embedding.scale_offset"] = 0.1f;
        md[a + "rope.base"] = 0f;
        md[a + "out_hidden_size"] = textHiddenSize;
        md[a + "merger.activation"] = "gelu";
        md[a + "merger.norm.type"] = "rms";
        md[a + "merger.row_separator"] = true;
        md[a + "image_positions"] = "mrope";
        md[a + "image_token"] = ImageToken;
        md[a + "image_mean"] = new[] { 0.5f, 0.5f, 0.5f };
        md[a + "image_std"] = new[] { 0.5f, 0.5f, 0.5f };
        md[a + "min_pixels"] = 4096L;
        md[a + "max_pixels"] = 4194304L;
        QwenVisionHfMapping.AddProcessorConfig(c, md, a);
    }
}
