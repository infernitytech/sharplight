using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// LFM3-VL (HF <c>lfm3_vl</c>, <c>Lfm3VlForConditionalGeneration</c>) → canonical <c>hybrid</c>: the LFM3 language model of
/// <see cref="Lfm2HfMapping"/> (tensors under <c>model.language_model.</c>, the <c>text_config</c>) plus LFM3-VL's own tower and the
/// Qwen2-VL-style projector, the same canonical tower the GGUF <c>lfm3vl</c> mmproj gives (see ClipGgufMapping): an RMS-norm trunk of gated
/// depthwise-convolution layers (<c>layer_types</c> "conv") and grouped-query attention layers with per-head q / k RMS norms and the axial
/// 2-D rope, a linear patchifier over Qwen2-VL pixel rows (already the canonical (channel, frame, row, column) kernel) with an RMS norm, no
/// position table, no trunk post-norm; the projector LayerNorm per patch (<c>projector_layer_norm_eps</c>) → 2×2 merge → linear → exact GELU →
/// linear. Preprocessing (smart resize between <c>size.shortest_edge</c> and <c>size.longest_edge</c> pixels, <c>resample</c>, mean / std)
/// comes from <c>preprocessor_config.json</c>, else <c>processor_config.json</c>'s <c>image_processor</c> (the release has only the latter).
/// </summary>
internal sealed partial class Lfm3VlHfMapping : IHfArchitectureMapping
{
    private const string LanguageModelPrefix = "model.language_model.";
    private const string TowerPrefix = "model.vision_tower.";
    private const string ProjectorPrefix = "model.multi_modal_projector.";
    private const string TextModelType = "lfm3";
    private readonly Lfm2HfMapping _text = new();

    [GeneratedRegex(@"^layers\.(\d+)\.(.+)$")]
    private static partial Regex TowerLayer();

    /// <summary>Tower tensors outside the layers (below <see cref="TowerPrefix"/>) and projector tensors (below <see cref="ProjectorPrefix"/>, prefixed <c>projector.</c>).</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        // transformers renames the release's patchifier to patch_embed on load; both are the canonical kernel [hidden, C·T·p·p].
        ["patchifier.weight"] = "vision.patch_embed.weight",
        ["patch_embed.weight"] = "vision.patch_embed.weight",
        ["embedding_norm.weight"] = "vision.patch_norm.weight",
        ["projector.layer_norm.weight"] = "vision.merger.norm.weight",
        ["projector.layer_norm.bias"] = "vision.merger.norm.bias",
        ["projector.linear_1.weight"] = "vision.merger.up.weight",
        ["projector.linear_1.bias"] = "vision.merger.up.bias",
        ["projector.linear_2.weight"] = "vision.merger.down.weight",
        ["projector.linear_2.bias"] = "vision.merger.down.bias",
    };

    /// <summary>Per-layer tower tensors, HF suffix → canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["operator_norm.weight"] = "input_norm.weight",
        ["ffn_norm.weight"] = "post_attention_norm.weight",
        ["feed_forward.w1.weight"] = "mlp.gate.weight",
        ["feed_forward.w3.weight"] = "mlp.up.weight",
        ["feed_forward.w2.weight"] = "mlp.down.weight",
        ["self_attn.q_proj.weight"] = "attention.q.weight",
        ["self_attn.k_proj.weight"] = "attention.k.weight",
        ["self_attn.v_proj.weight"] = "attention.v.weight",
        ["self_attn.out_proj.weight"] = "attention.o.weight",
        ["self_attn.q_layernorm.weight"] = "attention.q_norm.weight",
        ["self_attn.k_layernorm.weight"] = "attention.k_norm.weight",
        ["conv.in_proj.weight"] = "conv.in_proj.weight",
        ["conv.out_proj.weight"] = "conv.out_proj.weight",
        ["conv.spatial_conv.weight"] = "conv.spatial.weight",
    };

    /// <inheritdoc/>
    public string Architecture => _text.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["lfm3_vl"];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        using var text = config.AsModelType(TextModelType);
        var md = new Dictionary<string, object>(_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        AddVisionHyperParameters(config, md, Architecture + ".vision.", config.Int("hidden_size"));
        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        // transformers 5 (and the release) save model.language_model.X and lm_head; the text mapping reads model.X.
        var textTensors = tensors
            .Where(t => !IsVisionTensor(t.Key))
            .ToDictionary(
                t => t.Key.StartsWith(LanguageModelPrefix, StringComparison.Ordinal) ? "model." + t.Key[LanguageModelPrefix.Length..] : t.Key,
                t => t.Value,
                StringComparer.Ordinal);
        using var text = config.AsModelType(TextModelType);
        var weights = new Dictionary<string, WeightInfo>(_text.MapWeights(text, textTensors, options), StringComparer.Ordinal);
        var unmapped = new List<string>();
        foreach (var (name, tensor) in tensors)
        {
            if (!IsVisionTensor(name))
            {
                continue;
            }

            if (MapVisionTensor(name, tensor) is { } w)
            {
                weights[w.Name] = w;
            }
            else
            {
                unmapped.Add(name);
            }
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"lfm3_vl: unmapped vision tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        return weights;
    }

    private static bool IsVisionTensor(string name)
        => name.StartsWith(TowerPrefix, StringComparison.Ordinal) || name.StartsWith(ProjectorPrefix, StringComparison.Ordinal);

    private static WeightInfo? MapVisionTensor(string rawName, SafetensorsTensor t)
    {
        string name = rawName.StartsWith(TowerPrefix, StringComparison.Ordinal) ? rawName[TowerPrefix.Length..] : "projector." + rawName[ProjectorPrefix.Length..];
        var w = t.ToWeightInfo();
        if (s_global.TryGetValue(name, out var globalName))
        {
            return Plain(w, globalName);
        }

        var m = TowerLayer().Match(name);
        if (!m.Success || !s_layer.TryGetValue(m.Groups[2].Value, out var suffix))
        {
            return null;
        }

        string canonical = $"vision.layers.{m.Groups[1].Value}.{suffix}";
        if (suffix == "conv.spatial.weight")
        {
            // The depthwise kernel [hidden, 1, k, k] as one row of taps per kernel position, [k², hidden], as ClipGgufMapping.Transform stores it.
            long depth = w.Shape[0].Fixed;
            long taps = w.Shape.Elements() / depth;
            return WeightValues.ToF32(w.As(canonical, new Shape(1, depth * taps)).TransposeRowBlocks(canonical, depth, taps).As(canonical, new Shape(taps, depth)), canonical);
        }

        return Plain(w, canonical);
    }

    /// <summary>Adds <c>{architecture}.vision.*</c> when the checkpoint has a <c>vision_config</c>.</summary>
    private static void AddVisionHyperParameters(HfConfig c, IDictionary<string, object> md, string a, int textHiddenSize)
    {
        if (QwenVisionHfMapping.VisionConfig(c) is not { } vc)
        {
            return;
        }

        int Int(string k) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : throw new InvalidDataException($"config.json vision_config.{k} is missing.");
        int IntOr(string k, int d) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : d;
        int layers = Int("num_hidden_layers");
        int heads = Int("num_attention_heads");
        var types = vc.TryGetProperty("layer_types", out var lt) && lt.ValueKind == JsonValueKind.Array
            ? lt.EnumerateArray().Select(e => e.GetString() ?? "").ToArray()
            : throw new InvalidDataException("config.json vision_config.layer_types is missing.");
        if (types.Length != layers || types.Any(t => t is not ("conv" or "full_attention")))
        {
            throw new NotSupportedException($"lfm3_vl: vision_config.layer_types [{string.Join(", ", types)}] is not supported (conv / full_attention, one per layer).");
        }

        if (IntOr("conv_kernel_size", 3) != 3)
        {
            throw new NotSupportedException($"lfm3_vl: vision_config.conv_kernel_size {IntOr("conv_kernel_size", 3)} is not supported (3).");
        }

        string act = vc.TryGetProperty("hidden_act", out var ha) && ha.ValueKind == JsonValueKind.String ? ha.GetString()! : "silu";
        if (act is not ("silu" or "swish"))
        {
            throw new NotSupportedException($"lfm3_vl: vision_config.hidden_act '{act}' is not supported.");
        }

        string projectorAct = c.Root.TryGetProperty("projector_hidden_act", out var pa) && pa.ValueKind == JsonValueKind.String ? pa.GetString()! : "gelu";
        if (projectorAct != "gelu")
        {
            throw new NotSupportedException($"lfm3_vl: projector_hidden_act '{projectorAct}' is not supported.");
        }

        float theta = vc.TryGetProperty("rope_parameters", out var rp) && rp.ValueKind == JsonValueKind.Object && rp.TryGetProperty("rope_theta", out var rt)
            && rt.ValueKind == JsonValueKind.Number ? (float)rt.GetDouble() : 1000000f;
        int merge = c.Root.TryGetProperty("downsample_factor", out var df) && df.ValueKind == JsonValueKind.Number ? df.GetInt32() : IntOr("spatial_merge_size", 2);
        md[a + "layer_count"] = layers;
        md[a + "hidden_size"] = Int("hidden_size");
        md[a + "ffn_hidden_size"] = Int("intermediate_size");
        md[a + "head_count"] = heads;
        md[a + "head_count_kv"] = IntOr("num_key_value_heads", heads);
        md[a + "norm_eps"] = vc.TryGetProperty("norm_eps", out var eps) && eps.ValueKind == JsonValueKind.Number ? (float)eps.GetDouble() : 1e-5f;
        md[a + "norm.type"] = "rms";
        md[a + "activation"] = "silu";
        md[a + "patch_size"] = Int("patch_size");
        md[a + "temporal_patch_size"] = IntOr("temporal_patch_size", 2);
        md[a + "in_channels"] = IntOr("in_channels", 3);
        md[a + "spatial_merge_size"] = merge;
        md[a + "position_embedding_count"] = 0;
        md[a + "rope.base"] = theta;
        md[a + "out_hidden_size"] = textHiddenSize;
        md[a + "conv_layers"] = Enumerable.Range(0, layers).Where(il => types[il] == "conv").ToArray();
        md[a + "attention.qk_norm"] = true;
        md[a + "merger.activation"] = "gelu";   // exact GELU
        md[a + "merger.norm.type"] = "layer";
        md[a + "merger.norm_eps"] = c.Root.TryGetProperty("projector_layer_norm_eps", out var pe) && pe.ValueKind == JsonValueKind.Number ? (float)pe.GetDouble() : 1e-6f;
        md[a + "image_token"] = "<|image|>";

        // Lfm3VlImageProcessor (the Qwen2-VL smart resize) settings and their defaults.
        using var pre = ReadImageProcessorConfig(c.Directory);
        var r = pre?.RootElement;
        JsonElement? Setting(string k) => r is { } e && e.TryGetProperty(k, out var v) && v.ValueKind != JsonValueKind.Null ? v : null;
        float[]? Floats(string k) => Setting(k) is { ValueKind: JsonValueKind.Array } v ? v.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray() : null;
        long minPixels = 65536;
        long maxPixels = 16777216;
        if (Setting("size") is { ValueKind: JsonValueKind.Object } size)
        {
            if (size.TryGetProperty("shortest_edge", out var se) && se.ValueKind == JsonValueKind.Number)
            {
                minPixels = se.GetInt64();
            }

            if (size.TryGetProperty("longest_edge", out var le) && le.ValueKind == JsonValueKind.Number)
            {
                maxPixels = le.GetInt64();
            }
        }

        minPixels = Setting("min_pixels") is { ValueKind: JsonValueKind.Number } mi ? mi.GetInt64() : minPixels;
        maxPixels = Setting("max_pixels") is { ValueKind: JsonValueKind.Number } ma ? ma.GetInt64() : maxPixels;
        md[a + "min_pixels"] = minPixels;
        md[a + "max_pixels"] = maxPixels;
        md[a + "image_mean"] = Floats("image_mean") ?? [0.5f, 0.5f, 0.5f];
        md[a + "image_std"] = Floats("image_std") ?? [0.5f, 0.5f, 0.5f];
        // PIL resampling constants: 0 nearest, 1 lanczos, 2 bilinear, 3 bicubic (the processor's default).
        md[a + "resize.filter"] = (Setting("resample") is { ValueKind: JsonValueKind.Number } rs ? rs.GetInt32() : 3) switch
        {
            0 => "nearest",
            1 => "lanczos",
            2 => "bilinear",
            3 => "bicubic",
            int other => throw new NotSupportedException($"lfm3_vl: resample {other} is not supported."),
        };
    }

    /// <summary><c>preprocessor_config.json</c>, else <c>processor_config.json</c>'s <c>image_processor</c> object (as its own document), else null.</summary>
    private static JsonDocument? ReadImageProcessorConfig(string directory)
    {
        var options = new JsonDocumentOptions { AllowTrailingCommas = true };
        string pre = Path.Combine(directory, "preprocessor_config.json");
        if (File.Exists(pre))
        {
            return JsonDocument.Parse(File.ReadAllBytes(pre), options);
        }

        string proc = Path.Combine(directory, "processor_config.json");
        if (!File.Exists(proc))
        {
            return null;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(proc), options);
        return doc.RootElement.TryGetProperty("image_processor", out var ip) && ip.ValueKind == JsonValueKind.Object ? JsonDocument.Parse(ip.GetRawText(), options) : null;
    }

    /// <summary>Norm weights and biases (vectors) are held as f32; matrices stay in their stored type.</summary>
    private static WeightInfo Plain(WeightInfo w, string name) => w.Shape.Rank == 1 ? WeightValues.ToF32(w, name) : WeightTransforms.Plain(w, name);
}
