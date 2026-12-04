using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Vision tower and projector of Hugging Face PaliGemma checkpoints (<c>vision_config</c> of model type <c>siglip_vision_model</c>; tensors
/// <c>vision_tower.vision_model.*</c> and <c>multi_modal_projector.linear</c>; transformers 5 saves <c>model.vision_tower.*</c> without the
/// <c>vision_model.</c> level and <c>model.multi_modal_projector.*</c>) → the canonical
/// vision vocabulary documented on <c>Sharplight.Vision.VisionParameters</c>: a SigLIP ViT on a fixed square image (the patch convolution,
/// the learned position table of (image_size / patch_size)² rows, pre-norm blocks with tanh-GELU, the trunk's <c>post_layernorm</c>), no
/// merging, and the linear projector with bias to the text width (<c>vision.merger.out</c>). transformers 4.x divided the projected rows by
/// √hidden and Gemma's embedding scale multiplied them back, transformers 5 inserts them unscaled: either way the language model sees the
/// projector's output. The image is resized to <c>preprocessor_config.json</c>'s <c>size</c> (SiglipImageProcessor, bicubic by default) and
/// normalized with its mean / std. The prompt layout is PaliGemmaProcessor's: the images' rows (placeholder <c>&lt;image&gt;</c>) before the
/// text, and the whole prompt one bidirectional prefix (<c>image_attention</c> <c>prefix</c>).
/// </summary>
internal static partial class PaliGemmaVisionHfMapping
{
    private const string TowerPrefix = "vision_tower.vision_model.";
    private const string Tower5Prefix = "vision_tower.";
    private const string ProjectorPrefix = "multi_modal_projector.";

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.(.+)$")]
    private static partial Regex EncoderLayer();

    /// <summary>Tower tensors outside the encoder layers (below <see cref="TowerPrefix"/>) and the projector (prefixed <c>projector.</c>).</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["embeddings.patch_embedding.bias"] = "vision.patch_embed.bias",
        ["embeddings.position_embedding.weight"] = "vision.position_embedding.weight",
        ["post_layernorm.weight"] = "vision.post_norm.weight",
        ["post_layernorm.bias"] = "vision.post_norm.bias",
        ["projector.linear.weight"] = "vision.merger.out.weight",
        ["projector.linear.bias"] = "vision.merger.out.bias",
    };

    /// <summary>Per-layer tensors, HF suffix → canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["layer_norm1.weight"] = "input_norm.weight",
        ["layer_norm1.bias"] = "input_norm.bias",
        ["layer_norm2.weight"] = "post_attention_norm.weight",
        ["layer_norm2.bias"] = "post_attention_norm.bias",
        ["self_attn.q_proj.weight"] = "attention.q.weight",
        ["self_attn.q_proj.bias"] = "attention.q.bias",
        ["self_attn.k_proj.weight"] = "attention.k.weight",
        ["self_attn.k_proj.bias"] = "attention.k.bias",
        ["self_attn.v_proj.weight"] = "attention.v.weight",
        ["self_attn.v_proj.bias"] = "attention.v.bias",
        ["self_attn.out_proj.weight"] = "attention.o.weight",
        ["self_attn.out_proj.bias"] = "attention.o.bias",
        ["mlp.fc1.weight"] = "mlp.up.weight",
        ["mlp.fc1.bias"] = "mlp.up.bias",
        ["mlp.fc2.weight"] = "mlp.down.weight",
        ["mlp.fc2.bias"] = "mlp.down.bias",
    };

    /// <summary>Whether <paramref name="name"/> belongs to the tower or the projector.</summary>
    /// <param name="name">The checkpoint's tensor name.</param>
    public static bool IsVisionTensor(string name)
    {
        string n = name.StartsWith("model.", StringComparison.Ordinal) ? name["model.".Length..] : name;
        return n.StartsWith("vision_tower.", StringComparison.Ordinal) || n.StartsWith(ProjectorPrefix, StringComparison.Ordinal);
    }

    /// <summary>The tower's pooling head (<c>vision_use_head</c>), which PaliGemma never runs.</summary>
    /// <param name="name">The checkpoint's tensor name.</param>
    public static bool IsUnusedTensor(string name)
        => TowerName(name)?.StartsWith("head.", StringComparison.Ordinal) == true;

    /// <summary>The name below the tower's prefix (either layout), or null for other tensors.</summary>
    private static string? TowerName(string rawName)
    {
        string name = rawName.StartsWith("model.", StringComparison.Ordinal) ? rawName["model.".Length..] : rawName;
        return name.StartsWith(TowerPrefix, StringComparison.Ordinal) ? name[TowerPrefix.Length..]
            : name.StartsWith(Tower5Prefix, StringComparison.Ordinal) ? name[Tower5Prefix.Length..]
            : null;
    }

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

        // SiglipVisionConfig's defaults are those of PaliGemma's So400m tower only in part; the released configs state the tower's shape.
        string a = architecture + ".vision.";
        int IntOr(string k, int d) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : d;
        int patch = IntOr("patch_size", 14);
        using var pre = ReadPreprocessorConfig(c.Directory);
        var root = pre?.RootElement;
        int side = root is { } r && r.TryGetProperty("size", out var size) && size.ValueKind == JsonValueKind.Object
                   && size.TryGetProperty("height", out var h) && h.ValueKind == JsonValueKind.Number
            ? h.GetInt32()
            : IntOr("image_size", 224);
        if (root is { } r2 && r2.TryGetProperty("size", out var sz) && sz.ValueKind == JsonValueKind.Object
            && sz.TryGetProperty("width", out var w) && w.ValueKind == JsonValueKind.Number && w.GetInt32() != side)
        {
            throw new NotSupportedException($"paligemma: a non-square image size ({w.GetInt32()}×{side}) is not supported.");
        }

        md[a + "layer_count"] = IntOr("num_hidden_layers", 27);
        md[a + "hidden_size"] = IntOr("hidden_size", 1152);
        md[a + "ffn_hidden_size"] = IntOr("intermediate_size", 4304);
        md[a + "head_count"] = IntOr("num_attention_heads", 16);
        md[a + "norm_eps"] = vc.TryGetProperty("layer_norm_eps", out var eps) && eps.ValueKind == JsonValueKind.Number ? (float)eps.GetDouble() : 1e-6f;
        string act = vc.TryGetProperty("hidden_act", out var ha) && ha.ValueKind == JsonValueKind.String ? ha.GetString()! : "gelu_pytorch_tanh";
        md[a + "activation"] = act switch
        {
            "gelu_pytorch_tanh" or "gelu_new" or "gelu_fast" => "gelu_tanh",
            "gelu" => "gelu",
            _ => throw new NotSupportedException($"paligemma: vision_config.hidden_act '{act}' is not supported."),
        };
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = IntOr("num_channels", 3);
        md[a + "spatial_merge_size"] = 1;
        md[a + "position_embedding_count"] = side / patch * (side / patch);
        md[a + "rope.base"] = 0f;
        md[a + "out_hidden_size"] = c.Root.TryGetProperty("projection_dim", out var pd) && pd.ValueKind == JsonValueKind.Number ? pd.GetInt32() : textHiddenSize;
        md[a + "image_size"] = side;
        md[a + "min_pixels"] = (long)side * side;
        md[a + "max_pixels"] = (long)side * side;
        // PIL resampling constants: 0 nearest, 1 lanczos, 2 bilinear, 3 bicubic (SiglipImageProcessor's default).
        int resample = root is { } r3 && r3.TryGetProperty("resample", out var rs) && rs.ValueKind == JsonValueKind.Number ? rs.GetInt32() : 3;
        md[a + "resize.filter"] = resample switch
        {
            1 => "lanczos",
            2 => "bilinear",
            3 => "bicubic",
            _ => throw new NotSupportedException($"paligemma: resample {resample} is not supported."),
        };
        float[]? Floats(string k) => root is { } r4 && r4.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Array
            ? v.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray()
            : null;
        md[a + "image_mean"] = Floats("image_mean") ?? [0.5f, 0.5f, 0.5f];
        md[a + "image_std"] = Floats("image_std") ?? [0.5f, 0.5f, 0.5f];
        md[a + "image_token"] = "<image>";
        md[a + "image_attention"] = "prefix";
    }

    /// <summary>Maps one tower or projector tensor; null when it has no canonical counterpart.</summary>
    /// <param name="rawName">The checkpoint's tensor name.</param>
    /// <param name="t">The tensor.</param>
    public static WeightInfo? MapVisionTensor(string rawName, SafetensorsTensor t)
    {
        string stripped = rawName.StartsWith("model.", StringComparison.Ordinal) ? rawName["model.".Length..] : rawName;
        string name = TowerName(rawName)
            ?? (stripped.StartsWith(ProjectorPrefix, StringComparison.Ordinal) ? "projector." + stripped[ProjectorPrefix.Length..] : stripped);
        var w = t.ToWeightInfo();
        if (name == "embeddings.patch_embedding.weight")
        {
            // The patch convolution kernel [hidden, C, p, p] flattened to the canonical [hidden, C·p·p].
            var flat = new Shape(w.Shape[0].Fixed, w.Shape.Elements() / w.Shape[0].Fixed);
            return WeightTransforms.Plain(w, "vision.patch_embed.weight").As("vision.patch_embed.weight", flat);
        }

        if (s_global.TryGetValue(name, out var globalName))
        {
            return Plain(w, globalName);
        }

        var m = EncoderLayer().Match(name);
        return m.Success && s_layer.TryGetValue(m.Groups[2].Value, out var layerName) ? Plain(w, $"vision.layers.{m.Groups[1].Value}.{layerName}") : null;
    }

    private static JsonDocument? ReadPreprocessorConfig(string directory)
    {
        string path = Path.Combine(directory, "preprocessor_config.json");
        return File.Exists(path) ? JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true }) : null;
    }

    /// <summary>Norm weights and biases (vectors) are held as f32; matrices stay in their stored type.</summary>
    private static WeightInfo Plain(WeightInfo w, string name) => w.Shape.Rank == 1 ? WeightValues.ToF32(w, name) : WeightTransforms.Plain(w, name);
}
