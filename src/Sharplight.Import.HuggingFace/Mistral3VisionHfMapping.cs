using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Pixtral vision tower and projector of Hugging Face Mistral 3 checkpoints (<c>Mistral3ForConditionalGeneration</c>, <c>vision_config</c> of model
/// type <c>pixtral</c>; <c>model.vision_tower.*</c> / <c>model.multi_modal_projector.*</c>, or the older <c>vision_tower.*</c> /
/// <c>multi_modal_projector.*</c>) → the canonical vision vocabulary documented on <c>Sharplight.Vision.VisionParameters</c>, with the same keys as
/// the GGUF <c>pixtral</c> mmproj: the patch convolution without bias, the RMS pre-norm <c>ln_pre</c>, RMS-norm blocks with the gated MLP and the 2-D
/// rotary embedding (transformers' rotate-half q / k rows permuted to llama.cpp's interleaved layout, as its converter does), no position table, then the
/// projector's RMS norm per patch, the m×m patch merger (torch-unfold input order, reordered to the tower's merged rows) and linear_1 → GELU →
/// linear_2. The <c>[IMG_BREAK]</c> row after every image row but the last is the text embedding row of that token; <c>[IMG_END]</c> ends the image.
/// Preprocessing follows transformers' PixtralImageProcessor (<c>processor_config.json</c>'s <c>image_processor</c>, else
/// <c>preprocessor_config.json</c>): the longer side shrunk to <c>size.longest_edge</c> and both sides rounded up to whole merge units
/// (<c>resize.mode</c> <c>longest_edge</c>; llama.cpp's mmproj path smart-resizes within 8..1024 tokens instead), <c>resample</c>, CLIP mean / std.
/// </summary>
internal static partial class Mistral3VisionHfMapping
{
    /// <summary>The prompt token whose text embedding row separates the image rows.</summary>
    public const string ImageBreakToken = "[IMG_BREAK]";

    [GeneratedRegex(@"^transformer\.layers\.(\d+)\.(.+)$")]
    private static partial Regex TowerLayer();

    /// <summary>Tower tensors outside the layers (below the tower prefix) and projector tensors (prefixed <c>projector.</c>).</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["ln_pre.weight"] = "vision.patch_norm.weight",
        ["projector.norm.weight"] = "vision.merger.norm.weight",
        ["projector.linear_1.weight"] = "vision.merger.up.weight",
        ["projector.linear_1.bias"] = "vision.merger.up.bias",
        ["projector.linear_2.weight"] = "vision.merger.down.weight",
        ["projector.linear_2.bias"] = "vision.merger.down.bias",
    };

    /// <summary>Per-layer tensors, HF suffix → canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["attention_norm.weight"] = "input_norm.weight",
        ["ffn_norm.weight"] = "post_attention_norm.weight",
        ["attention.q_proj.weight"] = "attention.q.weight",
        ["attention.k_proj.weight"] = "attention.k.weight",
        ["attention.v_proj.weight"] = "attention.v.weight",
        ["attention.o_proj.weight"] = "attention.o.weight",
        ["feed_forward.gate_proj.weight"] = "mlp.gate.weight",
        ["feed_forward.up_proj.weight"] = "mlp.up.weight",
        ["feed_forward.down_proj.weight"] = "mlp.down.weight",
    };

    /// <summary>Whether the checkpoint has a Pixtral tower (<c>vision_config.model_type</c> <c>pixtral</c>).</summary>
    /// <param name="c">The checkpoint's config.</param>
    public static bool HasTower(HfConfig c)
        => QwenVisionHfMapping.VisionConfig(c) is { } vc && vc.TryGetProperty("model_type", out var mt) && mt.GetString() == "pixtral";

    /// <summary>Whether <paramref name="name"/> belongs to the tower or its projector.</summary>
    /// <param name="name">The checkpoint's tensor name.</param>
    /// <param name="nativeNames">Also Mistral's native (consolidated) names: <c>vision_encoder.*</c>, <c>pre_mm_projector_norm.*</c>,
    /// <c>patch_merger.*</c>, <c>vision_language_adapter.*</c>.</param>
    public static bool IsVisionTensor(string name, bool nativeNames = false) => Strip(name) is not null || (nativeNames && StripNative(name) is not null);

    /// <summary>Adds <c>{architecture}.vision.*</c>.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="md">Receives the entries.</param>
    /// <param name="architecture">The text architecture the tower belongs to.</param>
    /// <param name="textHiddenSize">Width of the language model's embeddings.</param>
    /// <exception cref="InvalidDataException">A required key is missing.</exception>
    /// <exception cref="NotSupportedException">The tower uses a setting the canonical tower does not support.</exception>
    /// <param name="defaultLongestEdge">The longest edge without a processor config (transformers' PixtralImageProcessor default: 1024).</param>
    public static void AddVisionHyperParameters(HfConfig c, IDictionary<string, object> md, string architecture, int textHiddenSize, int defaultLongestEdge = 1024)
    {
        var vc = QwenVisionHfMapping.VisionConfig(c) ?? throw new InvalidDataException("mistral3: config.json has no vision_config.");
        string a = architecture + ".vision.";
        int Int(string k) => VisionInt(vc, k);
        int hidden = Int("hidden_size");
        int heads = Int("num_attention_heads");
        int patch = Int("patch_size");
        int merge = c.Root.TryGetProperty("spatial_merge_size", out var sm) && sm.ValueKind == JsonValueKind.Number ? sm.GetInt32() : 1;
        if (c.Root.TryGetProperty("vision_feature_layer", out var fl) && fl.ValueKind == JsonValueKind.Number && fl.GetInt32() != -1)
        {
            throw new NotSupportedException($"mistral3: vision_feature_layer {fl.GetInt32()} is not supported (only -1, the last layer).");
        }

        md[a + "layer_count"] = Int("num_hidden_layers");
        md[a + "hidden_size"] = hidden;
        md[a + "ffn_hidden_size"] = Int("intermediate_size");
        md[a + "head_count"] = heads;
        if (vc.TryGetProperty("head_dim", out var hd) && hd.ValueKind == JsonValueKind.Number && hd.GetInt32() != hidden / heads)
        {
            throw new NotSupportedException($"mistral3: vision_config.head_dim {hd.GetInt32()} is not hidden_size / num_attention_heads.");
        }

        md[a + "norm_eps"] = 1e-5f;   // PixtralRMSNorm's fixed epsilon
        md[a + "norm.type"] = "rms";
        md[a + "activation"] = Activation(vc.TryGetProperty("hidden_act", out var ha) ? ha.GetString() : "gelu", "vision_config.hidden_act");   // PixtralVisionConfig: gelu
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = Int("num_channels");
        md[a + "spatial_merge_size"] = merge;
        md[a + "position_embedding_count"] = 0;
        md[a + "rope.base"] = (float)RopeTheta(vc);
        md[a + "rope.layout"] = "interleaved";
        md[a + "out_hidden_size"] = textHiddenSize;
        md[a + "merger.activation"] = Activation(c.Root.TryGetProperty("projector_hidden_act", out var pa) ? pa.GetString() : "gelu", "projector_hidden_act");
        // Mistral3MultiModalProjector's RMS norm takes the text model's epsilon.
        md[a + "merger.norm_eps"] = (float)(c.GetDouble("rms_norm_eps") ?? 1e-5);
        md[a + "merger.row_separator"] = true;
        md[a + "merger.row_separator.last"] = false;

        using var processor = ReadImageProcessor(c.Directory, out var ip);
        JsonElement? Setting(string k) => ip is { } e && e.TryGetProperty(k, out var v) && v.ValueKind != JsonValueKind.Null ? v : null;
        float[]? Floats(string k) => Setting(k) is { ValueKind: JsonValueKind.Array } v ? v.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray() : null;
        int longestEdge = Setting("size") is { ValueKind: JsonValueKind.Object } size && size.TryGetProperty("longest_edge", out var le) && le.ValueKind == JsonValueKind.Number
            ? le.GetInt32() : defaultLongestEdge;
        int unit = patch * merge;
        int sideTokens = (longestEdge + unit - 1) / unit;
        md[a + "resize.mode"] = "longest_edge";
        md[a + "resize.longest_edge"] = longestEdge;
        md[a + "min_pixels"] = 0L;
        md[a + "max_pixels"] = (long)sideTokens * sideTokens * unit * unit;
        md[a + "resize.filter"] = (Setting("resample") is { ValueKind: JsonValueKind.Number } rs ? rs.GetInt32() : 3) switch
        {
            0 => "nearest",
            1 => "lanczos",
            2 => "bilinear",
            3 => "bicubic",
            int other => throw new NotSupportedException($"mistral3: resample {other} is not supported."),
        };
        md[a + "image_mean"] = Floats("image_mean") ?? [0.48145466f, 0.4578275f, 0.40821073f];
        md[a + "image_std"] = Floats("image_std") ?? [0.26862954f, 0.26130258f, 0.27577711f];

        string ProcessorToken(string k, string d)
            => processor?.RootElement.TryGetProperty(k, out var v) == true && v.ValueKind == JsonValueKind.String ? v.GetString()! : d;
        md[a + "image_token"] = ProcessorToken("image_token", "[IMG]");
        md[a + "image_end_token"] = ProcessorToken("image_end_token", "[IMG_END]");
        if (ProcessorToken("image_break_token", ImageBreakToken) != ImageBreakToken)
        {
            throw new NotSupportedException($"mistral3: image_break_token '{ProcessorToken("image_break_token", ImageBreakToken)}' is not supported.");
        }
    }

    /// <summary>Maps one tower or projector tensor; null when it has no canonical counterpart.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="rawName">The checkpoint's tensor name.</param>
    /// <param name="t">The tensor.</param>
    public static WeightInfo? MapVisionTensor(HfConfig c, string rawName, WeightInfo t)
    {
        // Native q / k rows are stored for the interleaved rotation already (transformers permutes them to rotate-half on load).
        string? native = Strip(rawName) is null ? StripNative(rawName) : null;
        string name = native ?? Strip(rawName) ?? rawName;
        var vc = QwenVisionHfMapping.VisionConfig(c)!.Value;
        int hidden = VisionInt(vc, "hidden_size");
        int heads = VisionInt(vc, "num_attention_heads");
        if (name == "patch_conv.weight")
        {
            // The convolution kernel [hidden, C, p, p] is the canonical [hidden, C·p·p] in (channel, row, column) order.
            return t.As("vision.patch_embed.weight", new Shape(t.Shape[0].Fixed, t.Shape.Elements() / t.Shape[0].Fixed));
        }

        if (name == "projector.patch_merger.merging_layer.weight")
        {
            // The merger reads torch's unfold of the m×m window, (channel, window position) per merged row; the tower's merged row is (window position,
            // channel), so each output row is transposed as a [hidden, m²] block (like ClipGgufMapping's UnfoldOrder).
            long k = t.Shape[1].Fixed / hidden;
            return t.TransposeRowBlocks("vision.merger.downsample.weight", hidden, k);
        }

        if (s_global.TryGetValue(name, out var globalName))
        {
            return Plain(t, globalName);
        }

        var m = TowerLayer().Match(name);
        if (!m.Success || !s_layer.TryGetValue(m.Groups[2].Value, out var layerName))
        {
            return null;
        }

        string canonical = $"vision.layers.{m.Groups[1].Value}.{layerName}";
        return layerName is "attention.q.weight" or "attention.k.weight" && native is null
            ? HfFusedProjections.GatherRows(t, canonical, InterleavedRows(heads, hidden / heads))
            : Plain(t, canonical);
    }

    /// <summary>
    /// The <c>[IMG_BREAK]</c> row: the text embedding row of that token (Mistral3 / LLaVA look the token up in the language model's embedding table).
    /// </summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="tokenEmbedding">The canonical <c>token_embedding.weight</c>.</param>
    /// <exception cref="InvalidDataException">The tokenizer has no <c>[IMG_BREAK]</c> token.</exception>
    /// <param name="breakTokenId">The token's id when the checkpoint names it elsewhere (Mistral's params.json), else looked up.</param>
    public static WeightInfo RowSeparator(HfConfig c, WeightInfo tokenEmbedding, long? breakTokenId = null)
    {
        long id = breakTokenId ?? c.GetInt("image_break_token_index") ?? TokenId(c.Directory, ImageBreakToken)
            ?? throw new InvalidDataException($"mistral3: tokenizer.json has no {ImageBreakToken} token.");
        long width = tokenEmbedding.Shape[1].Fixed;
        return WeightValues.ToF32(tokenEmbedding.RowSlice("vision.merger.row_separator", id, 1), "vision.merger.row_separator", new Shape(width));
    }

    /// <summary>
    /// llama.cpp's <c>LlamaModel.permute</c> as a row gather: within every head, the rotate-half rows (i, i + head_dim/2) become the adjacent rows (2i, 2i + 1).
    /// </summary>
    internal static int[] InterleavedRows(int heads, int headDim)
    {
        var rows = new int[heads * headDim];
        int half = headDim / 2;
        for (int h = 0; h < heads; h++)
        {
            for (int i = 0; i < half; i++)
            {
                rows[h * headDim + 2 * i] = h * headDim + i;
                rows[h * headDim + 2 * i + 1] = h * headDim + half + i;
            }
        }

        return rows;
    }

    // The tensor name below the tower ("patch_conv.weight", "transformer.layers...") or the projector ("projector.norm.weight"), null for other tensors.
    private static string? Strip(string name)
    {
        foreach (string prefix in (string[])["model.vision_tower.", "vision_tower."])
        {
            if (name.StartsWith(prefix, StringComparison.Ordinal))
            {
                return name[prefix.Length..];
            }
        }

        foreach (string prefix in (string[])["model.multi_modal_projector.", "multi_modal_projector."])
        {
            if (name.StartsWith(prefix, StringComparison.Ordinal))
            {
                return "projector." + name[prefix.Length..];
            }
        }

        return null;
    }

    // Mistral's native names below the tower / projector → the transformers names Strip gives (transformers' conversion mapping for Mistral
    // checkpoints: mistral_large4's, mistral3's), null for other tensors.
    private static readonly (string Native, string Transformers)[] s_nativeLayer =
    [
        ("attention.wq.", "attention.q_proj."),
        ("attention.wk.", "attention.k_proj."),
        ("attention.wv.", "attention.v_proj."),
        ("attention.wo.", "attention.o_proj."),
        ("feed_forward.w1.", "feed_forward.gate_proj."),
        ("feed_forward.w2.", "feed_forward.down_proj."),
        ("feed_forward.w3.", "feed_forward.up_proj."),
    ];

    private static string? StripNative(string name)
    {
        const string Tower = "vision_encoder.";
        if (name.StartsWith(Tower, StringComparison.Ordinal))
        {
            string rest = name[Tower.Length..];
            var m = TowerLayer().Match(rest);
            if (m.Success)
            {
                foreach (var (native, transformers) in s_nativeLayer)
                {
                    if (m.Groups[2].Value.StartsWith(native, StringComparison.Ordinal))
                    {
                        return $"transformer.layers.{m.Groups[1].Value}.{transformers}{m.Groups[2].Value[native.Length..]}";
                    }
                }
            }

            return rest;
        }

        foreach (var (native, transformers) in (ReadOnlySpan<(string, string)>)[("pre_mm_projector_norm.", "norm."), ("patch_merger.", "patch_merger."),
                     ("vision_language_adapter.w_in.", "linear_1."), ("vision_language_adapter.w_out.", "linear_2.")])
        {
            if (name.StartsWith(native, StringComparison.Ordinal))
            {
                return "projector." + transformers + name[native.Length..];
            }
        }

        return null;
    }

    /// <summary>
    /// transformers' <c>PixtralVisionConfig</c> defaults, for the keys a <c>vision_config</c> leaves out (mistral-community/pixtral-12b lists only
    /// head_dim, hidden_act, image_size, patch_size and rope_theta).
    /// </summary>
    private static readonly Dictionary<string, int> s_visionDefaults = new(StringComparer.Ordinal)
    {
        ["hidden_size"] = 1024,
        ["intermediate_size"] = 4096,
        ["num_hidden_layers"] = 24,
        ["num_attention_heads"] = 16,
        ["num_channels"] = 3,
        ["patch_size"] = 16,
    };

    private static int VisionInt(JsonElement vc, string key)
        => vc.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32()
            : s_visionDefaults.TryGetValue(key, out int d) ? d : throw new InvalidDataException($"config.json vision_config.{key} is missing.");

    private static double RopeTheta(JsonElement vc)
    {
        if (vc.TryGetProperty("rope_parameters", out var rp) && rp.ValueKind == JsonValueKind.Object && rp.TryGetProperty("rope_theta", out var t1) && t1.ValueKind == JsonValueKind.Number)
        {
            return t1.GetDouble();
        }

        return vc.TryGetProperty("rope_theta", out var t2) && t2.ValueKind == JsonValueKind.Number ? t2.GetDouble() : 10000.0;
    }

    private static string Activation(string? act, string key) => act switch
    {
        "silu" or "swish" => "silu",
        "gelu" or null => "gelu",
        "gelu_pytorch_tanh" or "gelu_new" or "gelu_fast" => "gelu_tanh",
        _ => throw new NotSupportedException($"mistral3: {key} '{act}' is not supported."),
    };

    // processor_config.json (transformers 5: the image processor nested under "image_processor"), else preprocessor_config.json; the returned
    // document is processor_config.json's (for the token texts) when it exists.
    private static JsonDocument? ReadImageProcessor(string directory, out JsonElement? imageProcessor)
    {
        imageProcessor = null;
        JsonDocument? processor = null;
        string path = Path.Combine(directory, "processor_config.json");
        if (File.Exists(path))
        {
            processor = JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true });
            if (processor.RootElement.TryGetProperty("image_processor", out var nested) && nested.ValueKind == JsonValueKind.Object)
            {
                imageProcessor = nested;
                return processor;
            }
        }

        string pre = Path.Combine(directory, "preprocessor_config.json");
        if (File.Exists(pre))
        {
            // Small file: its root is copied out so the document can be released here.
            using var doc = JsonDocument.Parse(File.ReadAllBytes(pre), new JsonDocumentOptions { AllowTrailingCommas = true });
            imageProcessor = doc.RootElement.Clone();
        }

        return processor;
    }

    private static long? TokenId(string directory, string token)
    {
        string path = Path.Combine(directory, "tokenizer.json");
        if (!File.Exists(path))
        {
            return null;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        if (doc.RootElement.TryGetProperty("added_tokens", out var added) && added.ValueKind == JsonValueKind.Array)
        {
            foreach (var t in added.EnumerateArray())
            {
                if (t.TryGetProperty("content", out var content) && content.GetString() == token)
                {
                    return t.GetProperty("id").GetInt64();
                }
            }
        }

        return doc.RootElement.TryGetProperty("model", out var model) && model.TryGetProperty("vocab", out var vocab) && vocab.ValueKind == JsonValueKind.Object
            && vocab.TryGetProperty(token, out var id) ? id.GetInt64() : null;
    }

    /// <summary>Norm weights and biases (vectors) are held as f32; matrices stay in their stored type.</summary>
    private static WeightInfo Plain(WeightInfo w, string name) => w.Shape.Rank == 1 ? WeightValues.ToF32(w, name) : WeightTransforms.Plain(w, name);
}
