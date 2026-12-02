using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// GOT-OCR 2.0 (HF <c>got_ocr2</c>, <c>GotOcr2ForConditionalGeneration</c>: <c>stepfun-ai/GOT-OCR-2.0-hf</c>) → canonical <c>decoder</c>: the
/// Qwen2 language model of <see cref="DecoderHfMapping"/> (<c>text_config</c>; tensors <c>language_model.model.*</c>, or
/// <c>model.language_model.*</c> as transformers 5 saves them) plus the image tower as a two-stage tower with no second stage
/// (<see cref="Vision.SamParameters"/>, encoder <c>linear</c>): a SAM ViT-B (ViTDet: windowed and global attention with decomposed relative
/// positions) with its convolution neck, the projector's two stride-2 convolutions as the downsampling and its linear layer as the projector.
/// The image is stretched to the processor's square (1024 pixels: 256 rows), never tiled (GotOcr2Processor's default; <c>crop_to_patches</c>
/// is not modelled). The checkpoint has no chat template: GotOcr2Processor's prompt (a fixed system turn, the user turn
/// <c>&lt;img&gt;&lt;imgpad&gt;&lt;/img&gt;\n</c> + query, no newlines between turns) becomes one (<see cref="PromptTemplate"/>); generation stops at
/// <c>&lt;|im_end|&gt;</c>. The recognition tasks are the processor's queries for plain OCR (<c>text</c>) and <c>format=True</c> (<c>format</c>:
/// markdown / LaTeX).
/// </summary>
internal sealed class GotOcr2HfMapping : IHfArchitectureMapping
{
    private static readonly DecoderHfMapping s_text = new();

    // GotOcr2VisionConfig's defaults (the released config.json leaves vision_config empty).
    private const int SamWidth = 768;
    private const int SamLayers = 12;
    private const int SamHeads = 12;
    private const int SamMlp = 3072;
    private const int SamWindow = 14;
    private const int SamNeck = 256;
    private const int SamImage = 1024;
    private const int SamPatch = 16;

    /// <summary>
    /// GotOcr2Processor's prompt as a chat template: its system turn unless the messages bring one, every turn as
    /// <c>&lt;|im_start|&gt;role\n…&lt;|im_end|&gt;</c> without a newline after it, an image part as <c>&lt;img&gt;&lt;imgpad&gt;&lt;/img&gt;\n</c>.
    /// </summary>
    internal const string PromptTemplate =
        "{%- for message in messages -%}"
        + "{%- if loop.first and message['role'] != 'system' -%}"
        + "{{- '<|im_start|>system\\nYou should follow the instructions carefully and explain your answers in detail.<|im_end|>' -}}"
        + "{%- endif -%}"
        + "{{- '<|im_start|>' + message['role'] + '\\n' -}}"
        + "{%- if message['content'] is string -%}{{- message['content'] -}}"
        + "{%- else -%}{%- for item in message['content'] -%}"
        + "{%- if item['type'] == 'image' -%}{{- '<img><imgpad></img>\\n' -}}{%- elif item['type'] == 'text' -%}{{- item['text'] -}}{%- endif -%}"
        + "{%- endfor -%}{%- endif -%}"
        + "{{- '<|im_end|>' -}}"
        + "{%- endfor -%}"
        + "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}";

    /// <inheritdoc/>
    public string Architecture => s_text.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["got_ocr2"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        if (TextModelType(config) is not "qwen2")
        {
            yield return $"got_ocr2: text model type '{TextModelType(config)}' is not supported (qwen2)";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        using var text = c.AsModelType("qwen2");
        var md = new Dictionary<string, object>(s_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        int textWidth = text.Int("hidden_size");
        var vc = c.Root.TryGetProperty("vision_config", out var v) && v.ValueKind == JsonValueKind.Object ? v : default;
        int width = IntOr(vc, "hidden_size", SamWidth);
        int image = IntOr(vc, "image_size", SamImage);
        int patch = IntOr(vc, "patch_size", SamPatch);
        int neck = IntOr(vc, "output_channels", SamNeck);
        string a = Architecture + ".vision.";
        string s = a + "sam.";
        md[s + "layer_count"] = IntOr(vc, "num_hidden_layers", SamLayers);
        md[s + "hidden_size"] = width;
        md[s + "head_count"] = IntOr(vc, "num_attention_heads", SamHeads);
        md[s + "ffn_hidden_size"] = IntOr(vc, "mlp_dim", SamMlp);
        md[s + "norm_eps"] = vc.ValueKind == JsonValueKind.Object && vc.TryGetProperty("layer_norm_eps", out var eps) && eps.ValueKind == JsonValueKind.Number
            ? (float)eps.GetDouble() : 1e-6f;
        md[s + "window"] = IntOr(vc, "window_size", SamWindow);
        md[s + "global_layers"] = vc.ValueKind == JsonValueKind.Object && vc.TryGetProperty("global_attn_indexes", out var g) && g.ValueKind == JsonValueKind.Array
            ? g.EnumerateArray().Select(x => x.GetInt32()).ToArray() : new[] { 2, 5, 8, 11 };
        md[s + "position_grid"] = image / patch;
        md[s + "neck_channels"] = neck;
        // GotOcr2MultiModalProjector: conv_upsampler1 (neck → 2·neck) and conv_upsampler2 (→ the text width), both 3×3 stride 2 without bias.
        md[s + "downsample_channels"] = new[] { 2 * neck, textWidth };
        md[s + "encoder"] = "linear";
        md[s + "global_view"] = "stretch";
        md[s + "min_tiles"] = 0;
        md[s + "max_tiles"] = 0;
        int size = ProcessorSize(c) ?? image;
        md[s + "global_size"] = size;
        md[s + "tile_size"] = size;
        // The (empty) second stage: the projector reads the last downsample width.
        md[a + "layer_count"] = 0;
        md[a + "hidden_size"] = textWidth;
        md[a + "head_count"] = 1;
        md[a + "patch_size"] = patch;
        md[a + "out_hidden_size"] = textWidth;
        md[a + "image_token"] = "<imgpad>";
        md[a + "image_mean"] = Floats(c, "image_mean") ?? [0.48145466f, 0.4578275f, 0.40821073f];
        md[a + "image_std"] = Floats(c, "image_std") ?? [0.26862954f, 0.26130258f, 0.27577711f];
        md[CanonicalKeys.TokenizerEotId] = VibeVoiceHfShared.TokenId(c, "<|im_end|>", 151645);
        // GotOcr2Processor's queries: an empty box string, then " OCR", " with format" for format=True, ": ".
        md[CanonicalKeys.RecognitionTasks] = new[] { "text= OCR: ", "format= OCR with format: " };
        return md;
    }

    /// <inheritdoc/>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
        metadata.TryAdd(CanonicalKeys.ChatTemplate, PromptTemplate);
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var textTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var vision = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var unmapped = new List<string>();
        foreach (var (name, tensor) in tensors)
        {
            string n = name.StartsWith("model.", StringComparison.Ordinal) && !name.StartsWith("model.language_model.", StringComparison.Ordinal) ? name["model.".Length..] : name;
            if (GotOcr2VisionHfMapping.IsTowerTensor(n))
            {
                if (GotOcr2VisionHfMapping.MapTowerTensor(n, tensor) is { } w)
                {
                    vision[w.Name] = w;
                }
                else
                {
                    unmapped.Add(name);
                }
            }
            else
            {
                textTensors[TextName(name)] = tensor;
            }
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"got_ocr2: unmapped vision tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        using var text = c.AsModelType("qwen2");
        var weights = new Dictionary<string, WeightInfo>(s_text.MapWeights(text, textTensors, options), StringComparer.Ordinal);
        if (!weights.ContainsKey("lm_head.weight") && textTensors.TryGetValue("lm_head.weight", out var head))
        {
            weights["lm_head.weight"] = HfTransforms.Plain(head.ToWeightInfo(), "lm_head.weight");
        }

        foreach (var (name, w) in vision)
        {
            weights[name] = w;
        }

        return weights;
    }

    private static string? TextModelType(HfConfig c)
        => c.Root.TryGetProperty("text_config", out var text) && text.ValueKind == JsonValueKind.Object
           && text.TryGetProperty("model_type", out var type) && type.ValueKind == JsonValueKind.String
            ? type.GetString()
            : null;

    // The language model's tensors under the names a Qwen2 checkpoint uses.
    private static string TextName(string name)
        => name.StartsWith("language_model.model.", StringComparison.Ordinal) ? "model." + name["language_model.model.".Length..]
            : name.StartsWith("language_model.lm_head.", StringComparison.Ordinal) ? "lm_head." + name["language_model.lm_head.".Length..]
            : name.StartsWith("model.language_model.", StringComparison.Ordinal) ? "model." + name["model.language_model.".Length..]
            : name;

    private static int IntOr(JsonElement e, string k, int d)
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : d;

    private static JsonElement? Preprocessor(HfConfig c)
    {
        string path = Path.Combine(c.Directory, "preprocessor_config.json");
        if (!File.Exists(path))
        {
            return null;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true });
        return doc.RootElement.Clone();
    }

    private static int? ProcessorSize(HfConfig c)
        => Preprocessor(c) is { } r && r.TryGetProperty("size", out var size) && size.ValueKind == JsonValueKind.Object
           && size.TryGetProperty("height", out var h) && h.ValueKind == JsonValueKind.Number ? h.GetInt32() : null;

    private static float[]? Floats(HfConfig c, string key)
        => Preprocessor(c) is { } r && r.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array
            ? [.. v.EnumerateArray().Select(x => (float)x.GetDouble())] : null;
}
