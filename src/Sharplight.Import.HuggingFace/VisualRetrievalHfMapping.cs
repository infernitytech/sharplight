using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Visual document retrievers of the ColPali family (HF <c>colpali</c>, <c>colqwen2</c>, and the remote-code <c>colqwen3</c> of TomoroAI's
/// tomoro-colqwen3-embed): a vision-language model under <c>vlm.</c> (<c>vlm_config</c>: PaliGemma, Qwen2-VL or Qwen2.5-VL; <c>colqwen3</c> keeps
/// Qwen3-VL's <c>text_config</c> / <c>vision_config</c> at the top level and its tensors under <c>vlm.model.</c>), mapped by that family's mapping,
/// whose last hidden states go through
/// <c>embedding_proj_layer</c> (<c>embedding_projection.0</c>) and are L2-normalized per token. The canonical <c>late_interaction.*</c> keys hold
/// the processor's prompts: page images <c>&lt;image&gt;&lt;bos&gt;Describe the image.\n</c> (ColPali) or a chat turn (ColQwen2), queries
/// the query prefix, the text, ten augmentation tokens (the padding token) and a newline. ColPali attends bidirectionally over both
/// (the processor's <c>token_type_ids</c> are 0 everywhere), ColQwen2 causally, with M-RoPE positions for the image rows as it was trained
/// (colpali-engine; transformers' <c>ColQwen2ForRetrieval</c> numbers them consecutively unless it is given <c>position_ids</c>). ColQwen3's
/// processor appends <c>visual_prompt_suffix</c> to the image prompt and no newline to the query augmentation; its Qwen3-VL tower's DeepStack
/// blocks travel in the media rows of the embed graph.
/// <para>
/// Retrievers that declare <c>model_type</c> <c>qwen3_vl</c> (#571; <see cref="IsQwen3VlRetriever"/>) come here through
/// <see cref="HfArchitectureMappings.Find(HfConfig)"/>: colpali-engine's <c>ColQwen3</c> (<c>custom_text_proj</c> next to the Qwen3-VL tensors,
/// ColQwen2's image prompt, queries <c>text + &lt;|endoftext|&gt; x 10</c> without a prefix) and sentence-transformers multi-vector encoders
/// (<c>modules.json</c> with a <c>MultiVectorMask</c>; the projection is their Dense module, the prompts are their chat template's, rendered by
/// <see cref="HfMessagePrompts"/>).
/// </para>
/// </summary>
internal sealed class VisualRetrievalHfMapping : IHfArchitectureMapping
{
    private const string ColPali = "colpali";
    private const string ColQwen3 = "colqwen3";
    private const string Qwen3Vl = "qwen3_vl";
    // colpali-engine's ColQwen3 (and SauerkrautLM-ColQwen3, which keeps it next to its identical sentence-transformers Dense module).
    private const string CustomProjectionPrefix = "custom_text_proj.";
    private const string VlmPrefix = "vlm.";
    private const string ProjectionPrefix = "embedding_proj_layer.";
    private const int AugmentationTokens = 10;
    private static readonly PaliGemmaHfMapping s_paligemma = new();
    private static readonly Qwen2VlHfMapping s_qwen = new();
    private static readonly Qwen3VlHfMapping s_qwen3 = new();

    /// <inheritdoc/>
    public string Architecture => "decoder";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ColPali, "colqwen2", ColQwen3];

    /// <summary>
    /// Whether a <c>qwen3_vl</c> checkpoint is a visual retriever rather than a chat model: a sentence-transformers multi-vector encoder
    /// (<c>modules.json</c> lists a <c>MultiVectorMask</c> module) or colpali-engine's <c>ColQwen3</c> (<c>architectures</c> of the config or
    /// its <c>text_config</c>).
    /// </summary>
    /// <param name="config">The checkpoint's config.</param>
    public static bool IsQwen3VlRetriever(HfConfig config)
    {
        if (config.ModelType != Qwen3Vl)
        {
            return false;
        }

        if (config.Architectures.Contains("ColQwen3")
            || config.Root.TryGetProperty("text_config", out var text) && text.ValueKind == JsonValueKind.Object
               && text.TryGetProperty("architectures", out var archs) && archs.ValueKind == JsonValueKind.Array
               && archs.EnumerateArray().Any(a => a.ValueKind == JsonValueKind.String && a.GetString() == "ColQwen3"))
        {
            return true;
        }

        string? modules = string.IsNullOrEmpty(config.Directory) ? null : Path.Combine(config.Directory, "modules.json");
        if (modules is null || !File.Exists(modules))
        {
            return false;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(modules));
        return doc.RootElement.ValueKind == JsonValueKind.Array && doc.RootElement.EnumerateArray().Any(m =>
            m.TryGetProperty("type", out var type) && type.ValueKind == JsonValueKind.String && type.GetString()!.EndsWith(".MultiVectorMask", StringComparison.Ordinal));
    }

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        using var vlm = Vlm(config);
        string? type = vlm?.ModelType;
        return vlm is null ? [$"{config.ModelType}: config.json has no vlm_config."]
            : Mapping(type) is not { } mapping ? [$"{config.ModelType}: vision-language model type '{type}' is not supported (paligemma, qwen2_vl, qwen2_5_vl, qwen3_vl)."]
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
        if (config.ModelType == Qwen3Vl)
        {
            AddQwen3VlPrompts(metadata, directory);
        }
        else
        {
            AddPrompts(metadata, config, directory, paligemma);
        }

        metadata[CanonicalKeys.EmbeddingPooling] = "none";
        metadata[CanonicalKeys.EmbeddingNormalize] = true;
        // Nothing to chat with: no language model head is trained.
        metadata.Remove(CanonicalKeys.ChatTemplate);
    }

    private static void AddPrompts(IDictionary<string, object> metadata, HfConfig config, string directory, bool paligemma)
    {
        bool colqwen3 = config.ModelType == ColQwen3;
        string pad = Pad(directory, paligemma ? "<pad>" : "<|endoftext|>");
        // ColQwen3's processor splits the image prompt in a prefix and a suffix (with the same default).
        string? suffix = colqwen3 ? HfProcessorSettings.Text(directory, "visual_prompt_suffix") ?? "<|im_end|><|endoftext|>" : null;
        metadata[CanonicalKeys.LateInteractionImagePrompt] = HfProcessorSettings.Text(directory, "visual_prompt_prefix") is { } prompt
            ? paligemma ? $"<image><bos>{prompt}\n" : prompt + suffix
            : paligemma ? "<image><bos>Describe the image.\n"
            : "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>";
        metadata[CanonicalKeys.LateInteractionQueryStart] = paligemma ? "<bos>" : "";
        // ColPaliProcessor's own default; released checkpoints say "Query: " (sentence_bert_config.json).
        metadata[CanonicalKeys.LateInteractionQueryPrefix] = HfProcessorSettings.Text(directory, "query_prefix") ?? (paligemma ? "Question: " : colqwen3 ? "" : "Query: ");
        metadata[CanonicalKeys.LateInteractionQuerySuffix] = string.Concat(Enumerable.Repeat(pad, AugmentationTokens)) + (colqwen3 ? "" : "\n");
    }

    // qwen3_vl retrievers: a sentence-transformers chat template's prompts, else colpali-engine's ColQwen3Processor (0.3.18).
    private static void AddQwen3VlPrompts(IDictionary<string, object> metadata, string directory)
    {
        if (HfMessagePrompts.Read(directory) is { } prompts)
        {
            metadata[CanonicalKeys.LateInteractionImagePrompt] = prompts.ImagePrompt;
            metadata[CanonicalKeys.LateInteractionQueryStart] = prompts.QueryStart;
            metadata[CanonicalKeys.LateInteractionQueryPrefix] = prompts.QueryPrefix;
            metadata[CanonicalKeys.LateInteractionQuerySuffix] = prompts.QuerySuffix;
            if (prompts.DocumentSuffix is { } documentSuffix)
            {
                metadata[CanonicalKeys.LateInteractionDocumentSuffix] = documentSuffix;
            }

            return;
        }

        metadata[CanonicalKeys.LateInteractionImagePrompt] = HfProcessorSettings.Text(directory, "visual_prompt_prefix")
            ?? "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>";
        metadata[CanonicalKeys.LateInteractionQueryStart] = "";
        metadata[CanonicalKeys.LateInteractionQueryPrefix] = HfProcessorSettings.Text(directory, "query_prefix") ?? "";
        // query_augmentation_token, not the tokenizer's padding token.
        metadata[CanonicalKeys.LateInteractionQuerySuffix] = string.Concat(Enumerable.Repeat("<|endoftext|>", AugmentationTokens));
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        using var vlm = Vlm(config)!;
        bool qwen3Vl = config.ModelType == Qwen3Vl;
        // The importer adds sentence-transformers Dense modules itself (embedding_projection.N).
        bool dense = qwen3Vl && HfSentenceTransformers.HasDense(config.Directory);
        var inner = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var projection = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        foreach (var (name, tensor) in tensors)
        {
            string? part = name.StartsWith(ProjectionPrefix, StringComparison.Ordinal) ? name[ProjectionPrefix.Length..]
                : qwen3Vl && name.StartsWith(CustomProjectionPrefix, StringComparison.Ordinal) ? name[CustomProjectionPrefix.Length..] : null;
            if (part is "weight" or "bias")
            {
                if (dense)
                {
                    continue;
                }

                string canonical = "embedding_projection.0." + part;
                var w = tensor.ToWeightInfo();
                projection[canonical] = w.Shape.Rank == 1 ? WeightValues.ToF32(w, canonical) : WeightTransforms.Plain(w, canonical);
            }
            else if (qwen3Vl)
            {
                // The Qwen3-VL tensors as they are (Qwen3VLModel or ForConditionalGeneration names); no language model head is used.
                if (name != "lm_head.weight")
                {
                    inner[name] = tensor;
                }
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

        if (!dense && !projection.ContainsKey("embedding_projection.0.weight"))
        {
            throw new NotSupportedException($"{config.ModelType}: the checkpoint has no projection (embedding_proj_layer / custom_text_proj / a sentence-transformers Dense module).");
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
        "qwen3_vl" => s_qwen3,
        _ => null,
    };

    private static HfConfig? Vlm(HfConfig config)
        => config.ModelType == Qwen3Vl ? HfConfig.Parse(config.Root.GetRawText(), config.Directory)
            : config.ModelType == ColQwen3 ? ColQwen3Vlm(config)
            : config.Root.TryGetProperty("vlm_config", out var vlm) && vlm.ValueKind == JsonValueKind.Object ? HfConfig.Parse(vlm.GetRawText(), config.Directory) : null;

    // colqwen3 (modeling_colqwen3.py) builds a Qwen3VLConfig from its own text_config / vision_config and token ids: the same object as qwen3_vl.
    private static HfConfig? ColQwen3Vlm(HfConfig config)
    {
        if (!config.Root.TryGetProperty("text_config", out var text) || text.ValueKind != JsonValueKind.Object
            || !config.Root.TryGetProperty("vision_config", out var vision) || vision.ValueKind != JsonValueKind.Object)
        {
            return null;
        }

        var root = new System.Text.Json.Nodes.JsonObject();
        foreach (var p in config.Root.EnumerateObject())
        {
            if (p.Name is not ("auto_map" or "architectures" or "embed_dim"))
            {
                root[p.Name] = System.Text.Json.Nodes.JsonNode.Parse(p.Value.GetRawText());
            }
        }

        root["model_type"] = "qwen3_vl";
        // Qwen3VLConfig's tie_word_embeddings comes from the text config (the model is built with it).
        if (text.TryGetProperty("tie_word_embeddings", out var tie))
        {
            root["tie_word_embeddings"] = System.Text.Json.Nodes.JsonNode.Parse(tie.GetRawText());
        }

        return HfConfig.Parse(root.ToJsonString(), config.Directory);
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
