using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// InternViT tower and projector of Hugging Face InternVL checkpoints (<c>InternVLForConditionalGeneration</c>, <c>vision_config</c> of model type
/// <c>internvl_vision</c>; tensors <c>model.vision_tower.*</c> / <c>model.multi_modal_projector.*</c>, or <c>vision_tower.*</c> /
/// <c>multi_modal_projector.*</c> as the -hf releases store them) → the canonical vision vocabulary documented on
/// <c>Sharplight.Vision.VisionParameters</c>, with the same keys and tensors as the GGUF <c>internvl</c> mmproj: the patch convolution with bias,
/// the class row <c>cls_token</c> (row 0 of <c>position_embeddings</c> is its position, the rest the patch grid), pre-norm blocks with exact GELU and
/// the layer scales <c>lambda_1</c> / <c>lambda_2</c>, LayerNorm or (<c>norm_type</c> <c>rms_norm</c>, the 6B ViT) RMS norms with full-width query /
/// key norms (<c>use_qk_norm</c>), no trunk post-norm (<c>use_mean_pooling</c>); the class rows are dropped, then the pixel shuffle by
/// 1 / <c>downsample_ratio</c> and the projector <c>layer_norm</c> (epsilon 1e-5) → <c>linear_1</c> → GELU → <c>linear_2</c>. Preprocessing is
/// InternVL's dynamic tiling (<c>tile.layout</c> <c>internvl</c>): <c>size</c> is the tile, <c>min_patches</c> / <c>max_patches</c> the tile
/// bounds and <c>image_mean</c> / <c>image_std</c> the normalization of <c>preprocessor_config.json</c>. Its <c>crop_to_patches</c> is ignored:
/// the -hf releases store false, but InternVLProcessor's own defaults turn it on, as OpenGVLab's <c>dynamic_preprocess</c> and llama.cpp tile.
/// </summary>
internal static partial class InternVlVisionHfMapping
{
    private static readonly string[] s_towerPrefixes = ["model.vision_tower.", "vision_tower."];
    private static readonly string[] s_projectorPrefixes = ["model.multi_modal_projector.", "multi_modal_projector."];

    [GeneratedRegex(@"^encoder\.layer\.(\d+)\.(.+)$")]
    private static partial Regex EncoderLayer();

    /// <summary>Tower tensors outside the layers (below the tower prefix) and projector tensors (prefixed <c>projector.</c>).</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["embeddings.patch_embeddings.projection.bias"] = "vision.patch_embed.bias",
        ["projector.layer_norm.weight"] = "vision.merger.merged_norm.weight",
        ["projector.layer_norm.bias"] = "vision.merger.merged_norm.bias",
        ["projector.linear_1.weight"] = "vision.merger.up.weight",
        ["projector.linear_1.bias"] = "vision.merger.up.bias",
        ["projector.linear_2.weight"] = "vision.merger.down.weight",
        ["projector.linear_2.bias"] = "vision.merger.down.bias",
    };

    /// <summary>Per-layer tensors, HF suffix → canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["layernorm_before.weight"] = "input_norm.weight",
        ["layernorm_before.bias"] = "input_norm.bias",
        ["layernorm_after.weight"] = "post_attention_norm.weight",
        ["layernorm_after.bias"] = "post_attention_norm.bias",
        ["attention.q_proj.weight"] = "attention.q.weight",
        ["attention.q_proj.bias"] = "attention.q.bias",
        ["attention.k_proj.weight"] = "attention.k.weight",
        ["attention.k_proj.bias"] = "attention.k.bias",
        ["attention.v_proj.weight"] = "attention.v.weight",
        ["attention.v_proj.bias"] = "attention.v.bias",
        ["attention.projection_layer.weight"] = "attention.o.weight",
        ["attention.projection_layer.bias"] = "attention.o.bias",
        ["attention.q_norm.weight"] = "attention.q_norm.weight",
        ["attention.k_norm.weight"] = "attention.k_norm.weight",
        ["lambda_1"] = "attention.layer_scale",
        ["lambda_2"] = "mlp.layer_scale",
        ["mlp.fc1.weight"] = "mlp.up.weight",
        ["mlp.fc1.bias"] = "mlp.up.bias",
        ["mlp.fc2.weight"] = "mlp.down.weight",
        ["mlp.fc2.bias"] = "mlp.down.bias",
    };

    /// <summary>Whether <paramref name="name"/> belongs to the tower or its projector.</summary>
    /// <param name="name">The checkpoint's tensor name.</param>
    public static bool IsVisionTensor(string name)
        => s_towerPrefixes.Any(p => name.StartsWith(p, StringComparison.Ordinal)) || s_projectorPrefixes.Any(p => name.StartsWith(p, StringComparison.Ordinal));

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
        int Int(string k) => vc.TryGetProperty(k, out var v) ? FirstInt(v) : throw new InvalidDataException($"config.json vision_config.{k} is missing.");
        bool Bool(string k) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.True;
        string? Str(string k) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

        if (Str("hidden_act") is { } act && act != "gelu")
        {
            throw new NotSupportedException($"internvl: vision_config.hidden_act '{act}' is not supported (only gelu).");
        }

        if (c.Root.TryGetProperty("projector_hidden_act", out var pa) && pa.GetString() is { } projectorAct && projectorAct != "gelu")
        {
            throw new NotSupportedException($"internvl: projector_hidden_act '{projectorAct}' is not supported (only gelu).");
        }

        if (c.Root.TryGetProperty("vision_feature_layer", out var vfl) && vfl.ValueKind == JsonValueKind.Number && vfl.GetInt32() != -1)
        {
            throw new NotSupportedException($"internvl: vision_feature_layer {vfl.GetInt32()} is not supported (only -1, the last layer).");
        }

        if (c.Root.TryGetProperty("vision_feature_select_strategy", out var vfs) && vfs.GetString() is { } strategy && strategy != "default")
        {
            throw new NotSupportedException($"internvl: vision_feature_select_strategy '{strategy}' is not supported (only default: the class rows are dropped).");
        }

        if (vc.TryGetProperty("use_mean_pooling", out var pooling) && pooling.ValueKind == JsonValueKind.False)
        {
            // InternVLVisionModel then runs a LayerNorm over the last hidden state, which no released checkpoint has.
            throw new NotSupportedException("internvl: vision_config.use_mean_pooling = false (a trunk post-norm) is not supported.");
        }

        double ratio = c.Root.TryGetProperty("downsample_ratio", out var dr) && dr.ValueKind == JsonValueKind.Number ? dr.GetDouble() : 0.5;
        int merge = (int)Math.Round(1 / ratio);
        if (Math.Abs(merge * ratio - 1) > 1e-6)
        {
            throw new NotSupportedException($"internvl: downsample_ratio {ratio} is not the inverse of an integer.");
        }

        int patch = Int("patch_size");
        int imageSize = Int("image_size");
        string normType = Str("norm_type") ?? "layer_norm";
        md[a + "layer_count"] = Int("num_hidden_layers");
        md[a + "hidden_size"] = Int("hidden_size");
        md[a + "ffn_hidden_size"] = Int("intermediate_size");
        md[a + "head_count"] = Int("num_attention_heads");
        md[a + "norm_eps"] = vc.TryGetProperty("layer_norm_eps", out var eps) ? (float)eps.GetDouble() : 1e-6f;
        md[a + "activation"] = "gelu";
        md[a + "norm.type"] = normType switch
        {
            "layer_norm" => "layer",
            "rms_norm" => "rms",
            _ => throw new NotSupportedException($"internvl: vision_config.norm_type '{normType}' is not supported."),
        };
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = vc.TryGetProperty("num_channels", out var nc) ? nc.GetInt32() : 3;
        md[a + "spatial_merge_size"] = merge;
        md[a + "position_embedding_count"] = imageSize / patch * (imageSize / patch);
        md[a + "rope.base"] = 0f;
        md[a + "out_hidden_size"] = textHiddenSize;
        md[a + "min_pixels"] = 0L;
        md[a + "max_pixels"] = 0L;
        md[a + "merger.activation"] = "gelu";
        if (Bool("use_qk_norm"))
        {
            md[a + "attention.qk_norm"] = true;
        }

        // GotOcr2ImageProcessor's settings (preprocessor_config.json), else the processor's defaults.
        using var pre = ReadJson(Path.Combine(c.Directory, "preprocessor_config.json"));
        JsonElement? Setting(string k) => pre is not null && pre.RootElement.TryGetProperty(k, out var v) && v.ValueKind != JsonValueKind.Null ? v : null;
        int SettingInt(string k, int d) => Setting(k) is { ValueKind: JsonValueKind.Number } v ? v.GetInt32() : d;
        float[]? SettingFloats(string k) => Setting(k) is { ValueKind: JsonValueKind.Array } v ? v.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray() : null;
        int tile = imageSize;
        if (Setting("size") is { ValueKind: JsonValueKind.Object } size)
        {
            int h = size.TryGetProperty("height", out var hh) ? hh.GetInt32() : tile;
            int w = size.TryGetProperty("width", out var ww) ? ww.GetInt32() : tile;
            if (h != w)
            {
                throw new NotSupportedException($"internvl: non-square tiles ({w}×{h}) are not supported.");
            }

            tile = h;
        }

        if (tile != imageSize)
        {
            // The tower's position grid is not interpolated (InternVL's tiles always match it).
            throw new NotSupportedException($"internvl: the processor's tile size {tile} differs from vision_config.image_size {imageSize}.");
        }

        if (SettingInt("resample", 3) != 3)
        {
            throw new NotSupportedException($"internvl: resample {SettingInt("resample", 3)} is not supported (only 3, bicubic).");
        }

        md[a + "tile_size"] = tile;
        md[a + "tile.min_tiles"] = SettingInt("min_patches", 1);
        md[a + "tile.max_tiles"] = SettingInt("max_patches", 12);
        md[a + "image_mean"] = SettingFloats("image_mean") ?? [0.485f, 0.456f, 0.406f];
        md[a + "image_std"] = SettingFloats("image_std") ?? [0.229f, 0.224f, 0.225f];

        // The GGUF internvl mmproj's fixed keys (ClipGgufMapping): a class row per view, the projector LayerNorm, InternVL's tiling with Pillow's
        // pass order and InternVLProcessor's prompt (<img>, one <IMG_CONTEXT> per row, </img>).
        md[a + "class_token"] = true;
        md[a + "merger.norm_eps"] = 1e-5f;
        md[a + "merger.norm.type"] = "layer";
        md[a + "tile.layout"] = "internvl";
        md[a + "resize.pass_order"] = "pillow";
        md[a + "image_token"] = "<IMG_CONTEXT>";
        md[a + "image_begin_token"] = "<img>";
        md[a + "image_end_token"] = "</img>";
    }

    /// <summary>Maps one tower or projector tensor; null when it has no canonical counterpart. The position table yields two tensors.</summary>
    /// <param name="rawName">The checkpoint's tensor name.</param>
    /// <param name="t">The tensor.</param>
    public static IEnumerable<WeightInfo>? MapVisionTensor(string rawName, SafetensorsTensor t)
    {
        string name = rawName;
        foreach (var p in s_towerPrefixes)
        {
            if (rawName.StartsWith(p, StringComparison.Ordinal))
            {
                name = rawName[p.Length..];
            }
        }

        foreach (var p in s_projectorPrefixes)
        {
            if (rawName.StartsWith(p, StringComparison.Ordinal))
            {
                name = "projector." + rawName[p.Length..];
            }
        }

        var w = t.ToWeightInfo();
        switch (name)
        {
            case "embeddings.cls_token":
                return [WeightValues.ToF32(w, "vision.class_embedding", new Shape(w.Shape.Elements()))];
            case "embeddings.patch_embeddings.projection.weight":
                // The convolution kernel [hidden, C, p, p] is the canonical kernel [hidden, C·p·p] in (channel, row, column) order.
                long hidden = w.Shape[0].Fixed;
                return [w.As("vision.patch_embed.weight", new Shape(hidden, w.Shape.Elements() / hidden))];
            case "embeddings.position_embeddings":
            {
                // [1, 1 + grid², hidden]: row 0 is the class row's position, the rest the patch grid.
                long width = w.Shape[-1].Fixed;
                long rows = w.Shape.Elements() / width;
                var table = w.As(w.Name, new Shape(rows, width));
                return
                [
                    WeightValues.ToF32(table.RowSlice("vision.class_position_embedding", 0, 1), "vision.class_position_embedding", new Shape(width)),
                    WeightValues.ToF32(table.RowSlice("vision.position_embedding.weight", 1, rows - 1), "vision.position_embedding.weight"),
                ];
            }
        }

        if (s_global.TryGetValue(name, out var globalName))
        {
            return [WeightTransforms.Plain(w, globalName)];
        }

        var m = EncoderLayer().Match(name);
        return m.Success && s_layer.TryGetValue(m.Groups[2].Value, out var layerName) ? [WeightTransforms.Plain(w, $"vision.layers.{m.Groups[1].Value}.{layerName}")] : null;
    }

    // vision_config.image_size / patch_size are [height, width] lists in transformers 5 (square in every release), plain ints in older configs.
    private static int FirstInt(JsonElement v)
    {
        if (v.ValueKind == JsonValueKind.Number)
        {
            return v.GetInt32();
        }

        var items = v.EnumerateArray().Select(e => e.GetInt32()).ToArray();
        if (items.Length == 0 || items.Any(x => x != items[0]))
        {
            throw new NotSupportedException($"internvl: non-square vision_config sizes ({string.Join("×", items)}) are not supported.");
        }

        return items[0];
    }

    private static JsonDocument? ReadJson(string path)
        => File.Exists(path) ? JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true }) : null;
}
