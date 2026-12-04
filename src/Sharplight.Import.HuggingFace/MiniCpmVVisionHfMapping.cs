using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Vision tower of Hugging Face MiniCPM-V 4.6 / 4.7 checkpoints (<c>minicpmv4_6</c> / <c>minicpmv4_7</c>: <c>vision_config</c> of model type <c>minicpmv4_6_vision</c> / <c>minicpmv4_7_vision</c>,
/// <c>model.vision_tower.*</c>, <c>model.merger.*</c>) → the canonical vision vocabulary documented on <c>Sharplight.Vision.VisionParameters</c>,
/// with the same keys and tensors as the GGUF <c>minicpmv4_6</c> mmproj (<c>ClipGgufMapping</c>): a SigLIP tower whose 70×70 position grid is read
/// by NaViT buckets, the window-attention ViT merger (<c>vision_tower.vit_merger.*</c>: LayerNorm, attention, then the 2×2 DownsampleMLP
/// <c>pre_norm</c> → <c>linear_1</c> → GELU-tanh → <c>linear_2</c>) after trunk layer <c>insert_layer_id</c> unless <c>downsample_mode</c> is
/// <c>4x</c>, the trunk post-norm and the final DownsampleMLP <c>merger.mlp.0</c> (LayerNorm over the 2×2 merged row → <c>linear_1</c> → exact GELU →
/// <c>linear_2</c>). 4.7 places the image rows by canvas M-RoPE (<c>image_positions</c> <c>canvas</c>), 4.6 by plain M-RoPE. The llava-uhd slicing comes from <c>preprocessor_config.json</c> (MiniCPMV4_6ImageProcessor): <c>scale_resolution</c> (the tile
/// size), <c>max_slice_nums</c>, <c>slice_mode</c>, <c>image_mean</c> / <c>image_std</c>.
/// </summary>
internal static partial class MiniCpmVVisionHfMapping
{
    private const string TowerPrefix = "model.vision_tower.";
    private const string MergerPrefix = "model.merger.";

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.(.+)$")]
    private static partial Regex EncoderLayer();

    /// <summary>Tower tensors outside the encoder layers (below <see cref="TowerPrefix"/>) and merger tensors (below <see cref="MergerPrefix"/>, prefixed <c>merger.</c>).</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["embeddings.patch_embedding.bias"] = "vision.patch_embed.bias",
        ["embeddings.position_embedding.weight"] = "vision.position_embedding.weight",
        ["post_layernorm.weight"] = "vision.post_norm.weight",
        ["post_layernorm.bias"] = "vision.post_norm.bias",
        ["vit_merger.layer_norm1.weight"] = "vision.vit_merger.input_norm.weight",
        ["vit_merger.layer_norm1.bias"] = "vision.vit_merger.input_norm.bias",
        ["vit_merger.self_attn.q_proj.weight"] = "vision.vit_merger.attention.q.weight",
        ["vit_merger.self_attn.q_proj.bias"] = "vision.vit_merger.attention.q.bias",
        ["vit_merger.self_attn.k_proj.weight"] = "vision.vit_merger.attention.k.weight",
        ["vit_merger.self_attn.k_proj.bias"] = "vision.vit_merger.attention.k.bias",
        ["vit_merger.self_attn.v_proj.weight"] = "vision.vit_merger.attention.v.weight",
        ["vit_merger.self_attn.v_proj.bias"] = "vision.vit_merger.attention.v.bias",
        ["vit_merger.self_attn.out_proj.weight"] = "vision.vit_merger.attention.o.weight",
        ["vit_merger.self_attn.out_proj.bias"] = "vision.vit_merger.attention.o.bias",
        ["vit_merger.pre_norm.weight"] = "vision.vit_merger.merged_norm.weight",
        ["vit_merger.pre_norm.bias"] = "vision.vit_merger.merged_norm.bias",
        ["vit_merger.linear_1.weight"] = "vision.vit_merger.up.weight",
        ["vit_merger.linear_1.bias"] = "vision.vit_merger.up.bias",
        ["vit_merger.linear_2.weight"] = "vision.vit_merger.down.weight",
        ["vit_merger.linear_2.bias"] = "vision.vit_merger.down.bias",
        ["merger.mlp.0.pre_norm.weight"] = "vision.merger.merged_norm.weight",
        ["merger.mlp.0.pre_norm.bias"] = "vision.merger.merged_norm.bias",
        ["merger.mlp.0.linear_1.weight"] = "vision.merger.up.weight",
        ["merger.mlp.0.linear_1.bias"] = "vision.merger.up.bias",
        ["merger.mlp.0.linear_2.weight"] = "vision.merger.down.weight",
        ["merger.mlp.0.linear_2.bias"] = "vision.merger.down.bias",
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

    /// <summary>Whether <paramref name="name"/> belongs to the tower or its merger.</summary>
    public static bool IsVisionTensor(string name)
        => name.StartsWith(TowerPrefix, StringComparison.Ordinal) || name.StartsWith(MergerPrefix, StringComparison.Ordinal);

    /// <summary>Whether the checkpoint runs the ViT merger (<c>downsample_mode</c> other than <c>4x</c>; transformers' default is <c>16x</c>).</summary>
    /// <param name="c">The checkpoint's config.</param>
    public static bool UsesVitMerger(HfConfig c)
        => !(c.Root.TryGetProperty("downsample_mode", out var m) && m.ValueKind == JsonValueKind.String && m.GetString() == "4x");

    /// <summary>Adds <c>{architecture}.vision.*</c>.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="md">Receives the entries.</param>
    /// <param name="architecture">The text architecture the tower belongs to.</param>
    /// <param name="textHiddenSize">Width of the language model's embeddings.</param>
    public static void AddVisionHyperParameters(HfConfig c, IDictionary<string, object> md, string architecture, int textHiddenSize)
    {
        var vc = QwenVisionHfMapping.VisionConfig(c) ?? throw new InvalidDataException($"{c.ModelType}: config.json has no vision_config.");
        string a = architecture + ".vision.";
        int Int(string k) => vc.TryGetProperty(k, out var v) ? v.GetInt32() : throw new InvalidDataException($"config.json vision_config.{k} is missing.");
        int IntOr(string k, int d) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : d;
        CheckSquareTwo(c.Root, "merge_kernel_size");
        CheckSquareTwo(vc, "window_kernel_size");
        if (c.Root.TryGetProperty("merger_times", out var times) && times.ValueKind == JsonValueKind.Number && times.GetInt32() != 1)
        {
            throw new NotSupportedException($"{c.ModelType}: merger_times {times.GetInt32()} is not supported (only 1, the released checkpoints' value).");
        }

        int patch = Int("patch_size");
        bool vitMerger = UsesVitMerger(c);
        md[a + "layer_count"] = Int("num_hidden_layers");
        md[a + "hidden_size"] = Int("hidden_size");
        md[a + "ffn_hidden_size"] = Int("intermediate_size");
        md[a + "head_count"] = Int("num_attention_heads");
        md[a + "norm_eps"] = vc.TryGetProperty("layer_norm_eps", out var eps) ? (float)eps.GetDouble() : 1e-6f;
        string act = vc.TryGetProperty("hidden_act", out var ha) ? ha.GetString() ?? "gelu_pytorch_tanh" : "gelu_pytorch_tanh";
        md[a + "activation"] = act switch
        {
            "gelu_pytorch_tanh" or "gelu_new" or "gelu_fast" => "gelu_tanh",
            "gelu" => "gelu",
            _ => throw new NotSupportedException($"{c.ModelType}: vision_config.hidden_act '{act}' is not supported."),
        };
        md[a + "norm.type"] = "layer";
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = IntOr("num_channels", 3);
        // The 2×2 ViT merger and the 2×2 final merger halve the grid twice; "4x" checkpoints keep only the final one.
        md[a + "spatial_merge_size"] = vitMerger ? 4 : 2;
        int side = IntOr("image_size", 980) / patch;
        md[a + "position_embedding_count"] = side * side;
        md[a + "rope.base"] = 0f;
        md[a + "out_hidden_size"] = textHiddenSize;
        md[a + "min_pixels"] = 0L;
        md[a + "max_pixels"] = 0L;
        md[a + "merger.activation"] = "gelu";
        if (vitMerger)
        {
            md[a + "vit_merger.layer"] = c.Root.TryGetProperty("insert_layer_id", out var il) && il.ValueKind == JsonValueKind.Number ? il.GetInt32() : IntOr("insert_layer_id", 6);
        }

        // MiniCPMV4_6ImageProcessor's settings and defaults.
        using var pre = ReadPreprocessorConfig(c.Directory);
        JsonElement? Setting(string k) => pre is not null && pre.RootElement.TryGetProperty(k, out var v) && v.ValueKind != JsonValueKind.Null ? v : null;
        int SettingInt(string k, int d) => Setting(k) is { ValueKind: JsonValueKind.Number } v ? v.GetInt32() : d;
        bool SettingBool(string k, bool d) => Setting(k) is { } v && v.ValueKind is JsonValueKind.True or JsonValueKind.False ? v.GetBoolean() : d;
        float[]? SettingFloats(string k) => Setting(k) is { ValueKind: JsonValueKind.Array } v ? v.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray() : null;
        if (!SettingBool("use_image_id", true))
        {
            throw new NotSupportedException($"{c.ModelType}: use_image_id = false is not supported.");
        }

        md[a + "tile_size"] = SettingInt("scale_resolution", 448);
        // Without slice mode the processor keeps only the resized source image, as llava-uhd with a single slice does.
        md[a + "tile.max_tiles"] = SettingBool("slice_mode", true) ? SettingInt("max_slice_nums", 9) : 1;
        md[a + "image_mean"] = SettingFloats("image_mean") ?? [0.5f, 0.5f, 0.5f];
        md[a + "image_std"] = SettingFloats("image_std") ?? [0.5f, 0.5f, 0.5f];

        md[a + "position_embedding.interpolation"] = "bucket";
        md[a + "tile.layout"] = "minicpmv";
        md[a + "tile.min_tiles"] = 1;
        md[a + "resize.pass_order"] = "pillow";
        md[a + "image_token"] = "<|image_pad|>";
        md[a + "image_begin_token"] = "<image>";
        md[a + "image_end_token"] = "</image>";
        md[a + "image_positions"] = c.ModelType == "minicpmv4_7" ? "canvas" : "mrope";
    }

    /// <summary>Maps one tower or merger tensor; null when it has no canonical counterpart.</summary>
    /// <param name="rawName">The checkpoint's tensor name.</param>
    /// <param name="t">The tensor.</param>
    public static WeightInfo? MapVisionTensor(string rawName, SafetensorsTensor t)
    {
        string name = rawName.StartsWith(TowerPrefix, StringComparison.Ordinal) ? rawName[TowerPrefix.Length..]
            : rawName.StartsWith(MergerPrefix, StringComparison.Ordinal) ? "merger." + rawName[MergerPrefix.Length..]
            : rawName;
        var w = t.ToWeightInfo();
        if (name == "embeddings.patch_embedding.weight")
        {
            // The convolution kernel [hidden, C, p, p] is already the canonical (channel, row, column) order, flattened to [hidden, C·p·p].
            long hidden = w.Shape[0].Fixed;
            return w.As("vision.patch_embed.weight", new Shape(hidden, w.Shape.Elements() / hidden));
        }

        if (s_global.TryGetValue(name, out var globalName))
        {
            return WeightTransforms.Plain(w, globalName);
        }

        var m = EncoderLayer().Match(name);
        return m.Success && s_layer.TryGetValue(m.Groups[2].Value, out var layerName) ? WeightTransforms.Plain(w, $"vision.layers.{m.Groups[1].Value}.{layerName}") : null;
    }

    /// <summary>Whether <paramref name="rawName"/> is a ViT-merger tensor a "4x" checkpoint never runs.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="rawName">The checkpoint's tensor name.</param>
    public static bool IsUnusedTensor(HfConfig c, string rawName)
        => !UsesVitMerger(c) && rawName.StartsWith(TowerPrefix + "vit_merger.", StringComparison.Ordinal);

    private static void CheckSquareTwo(JsonElement e, string key)
    {
        if (e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array && v.EnumerateArray().Any(x => x.GetInt32() != 2))
        {
            throw new NotSupportedException($"MiniCPM-V: {key} {v.GetRawText()} is not supported (only [2, 2]).");
        }
    }

    private static JsonDocument? ReadPreprocessorConfig(string directory)
    {
        string path = Path.Combine(directory, "preprocessor_config.json");
        return File.Exists(path) ? JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true }) : null;
    }
}
