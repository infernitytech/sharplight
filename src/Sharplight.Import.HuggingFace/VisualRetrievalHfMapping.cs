using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Visual document retrievers of the ColPali family (HF <c>colpali</c>, <c>colqwen2</c>): a vision-language model under <c>vlm.</c>
/// (<c>vlm_config</c>: PaliGemma, Qwen2-VL or Qwen2.5-VL, mapped by that family's mapping) whose last hidden states go through
/// <c>embedding_proj_layer</c> (<c>embedding_projection.0</c>) and are L2-normalized per token. The canonical <c>late_interaction.*</c> keys hold
/// the processor's prompts: page images <c>&lt;image&gt;&lt;bos&gt;Describe the image.\n</c> (ColPali) or a chat turn (ColQwen2), queries
/// the query prefix, the text, ten augmentation tokens (the padding token) and a newline. ColPali attends bidirectionally over both
/// (the processor's <c>token_type_ids</c> are 0 everywhere), ColQwen2 causally, with M-RoPE positions for the image rows as it was trained
/// (colpali-engine; transformers' <c>ColQwen2ForRetrieval</c> numbers them consecutively unless it is given <c>position_ids</c>).
/// </summary>
internal sealed class VisualRetrievalHfMapping : IHfArchitectureMapping
{
    private const string ColPali = "colpali";
    private const string VlmPrefix = "vlm.";
    private const string ProjectionPrefix = "embedding_proj_layer.";
    private const int AugmentationTokens = 10;
    private static readonly PaliGemmaHfMapping s_paligemma = new();
    private static readonly Qwen2VlHfMapping s_qwen = new();

    /// <inheritdoc/>
    public string Architecture => "decoder";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ColPali, "colqwen2"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        using var vlm = Vlm(config);
        string? type = vlm?.ModelType;
        return vlm is null ? [$"{config.ModelType}: config.json has no vlm_config."]
            : Mapping(type) is not { } mapping ? [$"{config.ModelType}: vision-language model type '{type}' is not supported (paligemma, qwen2_vl, qwen2_5_vl)."]
            : [.. mapping.Validate(vlm)];
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        using var vlm = Vlm(config)!;
        var mapping = Mapping(vlm.ModelType)!;
        var md = new Dictionary<string, object>(mapping.MapHyperParameters(vlm, options), StringComparer.Ordinal);
        if (mapping == s_paligemma)
        {
            md["decoder.attention.causal"] = false;
        }

        return md;
    }

    /// <inheritdoc/>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
        using var vlm = Vlm(config)!;
        bool paligemma = Mapping(vlm.ModelType) == s_paligemma;
        string pad = Pad(directory, paligemma ? "<pad>" : "<|endoftext|>");
        metadata[CanonicalKeys.LateInteractionImagePrompt] = ProcessorSetting(directory, "visual_prompt_prefix") is { } prompt
            ? paligemma ? $"<image><bos>{prompt}\n" : prompt
            : paligemma ? "<image><bos>Describe the image.\n"
            : "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>";
        metadata[CanonicalKeys.LateInteractionQueryStart] = paligemma ? "<bos>" : "";
        // ColPaliProcessor's own default; released checkpoints say "Query: " (sentence_bert_config.json).
        metadata[CanonicalKeys.LateInteractionQueryPrefix] = ProcessorSetting(directory, "query_prefix") ?? (paligemma ? "Question: " : "Query: ");
        metadata[CanonicalKeys.LateInteractionQuerySuffix] = string.Concat(Enumerable.Repeat(pad, AugmentationTokens)) + "\n";
        metadata[CanonicalKeys.EmbeddingPooling] = "none";
        metadata[CanonicalKeys.EmbeddingNormalize] = true;
        // Nothing to chat with: no language model head is trained.
        metadata.Remove(CanonicalKeys.ChatTemplate);
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        using var vlm = Vlm(config)!;
        var inner = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var projection = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        foreach (var (name, tensor) in tensors)
        {
            if (name.StartsWith(ProjectionPrefix, StringComparison.Ordinal) && name[ProjectionPrefix.Length..] is "weight" or "bias")
            {
                string canonical = "embedding_projection.0." + name[ProjectionPrefix.Length..];
                var w = tensor.ToWeightInfo();
                projection[canonical] = w.Shape.Rank == 1 ? HfTransforms.ToF32(w, canonical) : HfTransforms.Plain(w, canonical);
            }
            else if (name.StartsWith(VlmPrefix, StringComparison.Ordinal))
            {
                inner[InnerName(name[VlmPrefix.Length..])] = tensor;
            }
            else
            {
                throw new NotSupportedException($"{config.ModelType}: unmapped tensor '{name}'.");
            }
        }

        if (!projection.ContainsKey("embedding_projection.0.weight"))
        {
            throw new NotSupportedException($"{config.ModelType}: the checkpoint has no embedding_proj_layer.weight.");
        }

        var weights = new Dictionary<string, WeightInfo>(Mapping(vlm.ModelType)!.MapWeights(vlm, inner, options), StringComparer.Ordinal);
        foreach (var (name, w) in projection)
        {
            weights[name] = w;
        }

        return weights;
    }

    // transformers 5 holds the base model (AutoModel), whose tensors lack the level the conditional-generation checkpoints have.
    private static string InnerName(string name)
        => name.StartsWith("language_model.", StringComparison.Ordinal) && !name.StartsWith("language_model.model.", StringComparison.Ordinal)
           && !name.StartsWith("language_model.lm_head.", StringComparison.Ordinal)
            ? "model." + name
            : name;

    private static IHfArchitectureMapping? Mapping(string? modelType) => modelType switch
    {
        "paligemma" => s_paligemma,
        "qwen2_vl" or "qwen2_5_vl" => s_qwen,
        _ => null,
    };

    private static HfConfig? Vlm(HfConfig config)
        => config.Root.TryGetProperty("vlm_config", out var vlm) && vlm.ValueKind == JsonValueKind.Object ? HfConfig.Parse(vlm.GetRawText(), config.Directory) : null;

    /// <summary>A processor argument: <c>processor_config.json</c>'s, else the sentence-transformers module's <c>processor_kwargs</c> (<c>sentence_bert_config.json</c>); null = the class default.</summary>
    private static string? ProcessorSetting(string directory, string key)
    {
        return Read(Path.Combine(directory, "processor_config.json"), root => root)
            ?? Read(Path.Combine(directory, "sentence_bert_config.json"), root => root.TryGetProperty("processor_kwargs", out var kwargs) ? kwargs : default);

        string? Read(string path, Func<JsonElement, JsonElement> select)
        {
            if (!File.Exists(path))
            {
                return null;
            }

            using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
            var settings = doc.RootElement.ValueKind == JsonValueKind.Object ? select(doc.RootElement) : default;
            return settings.ValueKind == JsonValueKind.Object && settings.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        }
    }

    // The tokenizer's padding token (the augmentation token of the processors), or the family's.
    private static string Pad(string directory, string fallback)
    {
        string path = Path.Combine(directory, "tokenizer_config.json");
        if (!File.Exists(path))
        {
            return fallback;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        if (!doc.RootElement.TryGetProperty("pad_token", out var pad))
        {
            return fallback;
        }

        return (pad.ValueKind == JsonValueKind.Object && pad.TryGetProperty("content", out var content) ? content : pad) is { ValueKind: JsonValueKind.String } text
            ? text.GetString()!
            : fallback;
    }
}
