using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Vision tower and connector of Hugging Face ModernVBERT checkpoints (<c>vision_config</c> of model type <c>siglip_vision_model</c>; tensors
/// <c>vision_model.*</c>, with or without a second <c>vision_model.</c> level, and <c>connector.modality_projection</c>) → the canonical vision
/// vocabulary documented on <c>Sharplight.Vision.VisionParameters</c>, the same tower as an Idefics3 / SmolVLM one: a SigLIP ViT with a learned
/// position table, the trunk's <c>post_layernorm</c>, pixel shuffle by <c>pixel_shuffle_factor</c> and a linear projection. The images are cut
/// into tiles as Idefics3ImageProcessor does (<c>preprocessor_config.json</c>), with its prompt layout.
/// </summary>
internal static class ModernVBertVisionHfMapping
{
    private const string TowerPrefix = "vision_model.";
    private const string ConnectorPrefix = "connector.";

    /// <summary>Whether <paramref name="name"/> (below the model's prefix) belongs to the tower or the connector.</summary>
    /// <param name="name">The tensor name without <c>model.</c> / <c>vlm.</c>.</param>
    public static bool IsVisionTensor(string name)
        => name.StartsWith(TowerPrefix, StringComparison.Ordinal) || name.StartsWith(ConnectorPrefix, StringComparison.Ordinal);

    /// <summary>The tower's pooling head (<c>vision_use_head</c>), which the model never runs.</summary>
    /// <param name="name">The tensor name without <c>model.</c> / <c>vlm.</c>.</param>
    public static bool IsUnusedTensor(string name) => PaliGemmaVisionHfMapping.IsUnusedTensor(TowerName(name));

    /// <summary>Maps one tower or connector tensor; null when it has no canonical counterpart.</summary>
    /// <param name="name">The tensor name without <c>model.</c> / <c>vlm.</c>.</param>
    /// <param name="tensor">The tensor.</param>
    public static WeightInfo? MapVisionTensor(string name, SafetensorsTensor tensor)
        => PaliGemmaVisionHfMapping.MapVisionTensor(TowerName(name), tensor);

    /// <summary>Why the tower cannot be imported; empty when it can.</summary>
    /// <param name="c">The <c>modernvbert</c> config.</param>
    public static IEnumerable<string> Validate(HfConfig c)
    {
        if (QwenVisionHfMapping.VisionConfig(c) is not { } vc)
        {
            yield return "modernvbert: config.json has no vision_config.";
            yield break;
        }

        string? type = Text(vc, "model_type");
        if (type is not (null or "siglip_vision_model"))
        {
            yield return $"modernvbert: vision model type '{type}' is not supported (siglip_vision_model).";
        }

        if (Text(vc, "hidden_act") is not (null or "gelu" or "gelu_pytorch_tanh"))
        {
            yield return $"modernvbert: vision_config.hidden_act '{Text(vc, "hidden_act")}' is not supported (gelu, gelu_pytorch_tanh).";
        }

        using var pre = Preprocessor(c.Directory);
        if (pre?.RootElement is not { ValueKind: JsonValueKind.Object } root)
        {
            yield break;
        }

        if (root.TryGetProperty("do_image_splitting", out var split) && split.ValueKind == JsonValueKind.False)
        {
            yield return "modernvbert: an image processor without do_image_splitting is not supported.";
        }

        // The tower's position table covers exactly one tile.
        int side = Int(vc, "image_size", 224);
        if (TileSize(root, side) != side)
        {
            yield return $"modernvbert: tiles of {TileSize(root, side)} pixels (max_image_size) do not fit the vision tower's image_size {side}.";
        }
    }

    /// <summary>Adds <c>{architecture}.vision.*</c>.</summary>
    /// <param name="c">The <c>modernvbert</c> config.</param>
    /// <param name="md">Receives the entries.</param>
    /// <param name="architecture">The text architecture the tower belongs to.</param>
    /// <param name="textHiddenSize">Width of the text model's embeddings.</param>
    public static void AddVisionHyperParameters(HfConfig c, IDictionary<string, object> md, string architecture, int textHiddenSize)
    {
        var vc = QwenVisionHfMapping.VisionConfig(c) ?? throw new NotSupportedException("modernvbert: config.json has no vision_config.");
        string a = architecture + ".vision.";
        // SiglipVisionConfig's and ModernVBertConfig's defaults.
        int side = Int(vc, "image_size", 224);
        int patch = Int(vc, "patch_size", 16);
        md[a + "layer_count"] = Int(vc, "num_hidden_layers", 12);
        md[a + "hidden_size"] = Int(vc, "hidden_size", 768);
        md[a + "ffn_hidden_size"] = Int(vc, "intermediate_size", 3072);
        md[a + "head_count"] = Int(vc, "num_attention_heads", 12);
        md[a + "norm_eps"] = vc.TryGetProperty("layer_norm_eps", out var eps) && eps.ValueKind == JsonValueKind.Number ? (float)eps.GetDouble() : 1e-6f;
        md[a + "activation"] = Text(vc, "hidden_act") == "gelu" ? "gelu" : "gelu_tanh";
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = Int(vc, "num_channels", 3);
        md[a + "spatial_merge_size"] = Int(c.Root, "pixel_shuffle_factor", 4);
        md[a + "position_embedding_count"] = side / patch * (side / patch);
        md[a + "rope.base"] = 0f;
        md[a + "out_hidden_size"] = textHiddenSize;
        md[a + "min_pixels"] = 0L;
        md[a + "max_pixels"] = 0L;
        md[a + "image_token"] = "<image>";
        md[a + "image_begin_token"] = "<fake_token_around_image>";
        md[a + "tile.layout"] = "idefics3";
        md[a + "tile.global_token"] = "<global-img>";
        md[a + "resize.pass_order"] = "pillow";

        using var pre = Preprocessor(c.Directory);
        var root = pre?.RootElement ?? default;
        md[a + "tile_size"] = TileSize(root, side);
        md[a + "resize.longest_edge"] = LongestEdge(root, "size") ?? 4 * side;
        // PIL resampling constants (Idefics3ImageProcessor's default is Lanczos).
        md[a + "resize.filter"] = Int(root, "resample", 1) switch
        {
            1 => "lanczos",
            2 => "bilinear",
            3 => "bicubic",
            var other => throw new NotSupportedException($"modernvbert: resample {other} is not supported."),
        };
        md[a + "image_mean"] = Floats(root, "image_mean");
        md[a + "image_std"] = Floats(root, "image_std");
    }

    // The same SigLIP tower and projector as PaliGemma's, under its names.
    private static string TowerName(string name)
    {
        if (name.StartsWith(ConnectorPrefix, StringComparison.Ordinal))
        {
            return name.Replace("connector.modality_projection.", "multi_modal_projector.linear.", StringComparison.Ordinal);
        }

        string tower = name[TowerPrefix.Length..];
        return "vision_tower." + (tower.StartsWith(TowerPrefix, StringComparison.Ordinal) ? tower[TowerPrefix.Length..] : tower);
    }

    private static JsonDocument? Preprocessor(string directory)
    {
        string path = Path.Combine(directory, "preprocessor_config.json");
        return File.Exists(path) ? JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true }) : null;
    }

    private static int TileSize(JsonElement root, int fallback) => LongestEdge(root, "max_image_size") ?? fallback;

    private static int? LongestEdge(JsonElement root, string key)
        => root.ValueKind == JsonValueKind.Object && root.TryGetProperty(key, out var size) && size.ValueKind == JsonValueKind.Object
           && size.TryGetProperty("longest_edge", out var edge) && edge.ValueKind == JsonValueKind.Number ? edge.GetInt32() : null;

    private static int Int(JsonElement root, string key, int fallback)
        => root.ValueKind == JsonValueKind.Object && root.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;

    private static string? Text(JsonElement root, string key)
        => root.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static float[] Floats(JsonElement root, string key)
        => root.ValueKind == JsonValueKind.Object && root.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array
            ? [.. v.EnumerateArray().Select(x => (float)x.GetDouble())]
            : [0.5f, 0.5f, 0.5f];
}
