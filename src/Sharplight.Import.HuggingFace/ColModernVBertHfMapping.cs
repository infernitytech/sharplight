using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// ColModernVBERT, a visual document retriever with a bidirectional text model: ModernVBERT (a ModernBERT encoder, mapped by
/// <see cref="ModernBertHfMapping"/>, and a SigLIP tower on Idefics3 tiles, <see cref="ModernVBertVisionHfMapping"/>) whose last hidden states
/// are projected and L2-normalized per token. Two layouts:
/// <list type="bullet">
/// <item>transformers' <c>colmodernvbert</c> (<c>vlm_config</c>, tensors <c>vlm.*</c> and <c>embedding_proj_layer.*</c>);</item>
/// <item>the sentence-transformers release <c>ModernVBERT/colmodernvbert-merged</c>: config.json is the <c>modernvbert</c> model's
/// (tensors <c>model.*</c>), the projection is the Dense module (and repeated as <c>custom_text_proj.*</c>, colpali-engine's name).</item>
/// </list>
/// The canonical <c>late_interaction.*</c> keys hold ColModernVBertProcessor's prompts between the tokenizer's <c>[CLS]</c> and <c>[SEP]</c>:
/// pages a chat turn with the tiled image, queries the text and ten <c>&lt;end_of_utterance&gt;</c> augmentation tokens, text documents the
/// text alone (as the release's sentence-transformers chat template writes them).
/// </summary>
internal sealed class ColModernVBertHfMapping : IHfArchitectureMapping
{
    private const string ModelType = "colmodernvbert";
    private const string TextModelType = "modernbert";
    private const string TextPrefix = "text_model.";
    private const string Projection = "embedding_projection.0.";
    private const int AugmentationTokens = 10;
    private static readonly ModernBertHfMapping s_text = new();

    /// <inheritdoc/>
    public string Architecture => "decoder";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ModelType, "modernvbert"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        using var vlm = Vlm(config);
        if (vlm is null)
        {
            return [$"{config.ModelType}: config.json has no vlm_config."];
        }

        var problems = new List<string>(ModernVBertVisionHfMapping.Validate(vlm));
        if (config.ModelType != ModelType && !IsMultiVector(config.Directory))
        {
            problems.Add($"{config.ModelType}: only multi-vector retrievers (ColModernVBERT) are supported.");
        }

        using var text = vlm.AsModelType(TextModelType);
        problems.AddRange(s_text.Validate(text));
        return problems;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        using var vlm = Vlm(config)!;
        using var text = vlm.AsModelType(TextModelType);
        var md = new Dictionary<string, object>(s_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        // ModernBERT's embedding norm follows the insertion of the image rows.
        md["decoder.embedding_norm.media"] = true;
        ModernVBertVisionHfMapping.AddVisionHyperParameters(vlm, md, Architecture, text.Int("hidden_size"));
        return md;
    }

    /// <inheritdoc/>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
        string prompt = HfProcessorSettings.Text(directory, "visual_prompt_prefix") ?? "<|begin_of_text|>User:<image>Describe the image.<end_of_utterance>\nAssistant:";
        metadata[CanonicalKeys.LateInteractionImagePrompt] = $"[CLS]{prompt}[SEP]";
        metadata[CanonicalKeys.LateInteractionQueryStart] = "[CLS]";
        metadata[CanonicalKeys.LateInteractionQueryPrefix] = HfProcessorSettings.Text(directory, "query_prefix") ?? "";
        metadata[CanonicalKeys.LateInteractionQuerySuffix] = string.Concat(Enumerable.Repeat("<end_of_utterance>", AugmentationTokens)) + "[SEP]";
        metadata[CanonicalKeys.LateInteractionDocumentSuffix] = "[SEP]";
        metadata[CanonicalKeys.EmbeddingPooling] = "none";
        metadata[CanonicalKeys.EmbeddingNormalize] = true;
        // Nothing to chat with, whatever the folder's template says.
        metadata.Remove(CanonicalKeys.ChatTemplate);
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        // The importer adds the sentence-transformers Dense modules itself.
        bool dense = HfSentenceTransformers.HasDense(config.Directory);
        var text = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var unmapped = new List<string>();
        foreach (var (name, tensor) in tensors)
        {
            string inner = InnerName(name);
            if (ProjectionPart(name) is { } part)
            {
                if (!dense)
                {
                    var w = tensor.ToWeightInfo();
                    weights[Projection + part] = w.Shape.Rank == 1 ? WeightValues.ToF32(w, Projection + part) : WeightTransforms.Plain(w, Projection + part);
                }
            }
            else if (inner.StartsWith(TextPrefix, StringComparison.Ordinal))
            {
                text["model." + inner[TextPrefix.Length..]] = tensor;
            }
            else if (!ModernVBertVisionHfMapping.IsVisionTensor(inner))
            {
                unmapped.Add(name);
            }
            else if (ModernVBertVisionHfMapping.MapVisionTensor(inner, tensor) is { } w)
            {
                weights[w.Name] = w;
            }
            else if (!ModernVBertVisionHfMapping.IsUnusedTensor(inner))
            {
                unmapped.Add(name);
            }
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"{config.ModelType}: unmapped tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        if (!dense && !weights.ContainsKey(Projection + "weight"))
        {
            throw new NotSupportedException($"{config.ModelType}: the checkpoint has no projection (embedding_proj_layer, custom_text_proj or a Dense module).");
        }

        using var vlm = Vlm(config)!;
        using var textConfig = vlm.AsModelType(TextModelType);
        foreach (var (name, w) in s_text.MapWeights(textConfig, text, options))
        {
            weights[name] = w;
        }

        return weights;
    }

    private static string InnerName(string name)
        => name.StartsWith("vlm.", StringComparison.Ordinal) ? name["vlm.".Length..]
            : name.StartsWith("model.", StringComparison.Ordinal) ? name["model.".Length..]
            : name;

    /// <summary>"weight" or "bias" of the projection to the retrieval width; null for other tensors.</summary>
    private static string? ProjectionPart(string name) => name switch
    {
        "embedding_proj_layer.weight" or "custom_text_proj.weight" => "weight",
        "embedding_proj_layer.bias" or "custom_text_proj.bias" => "bias",
        _ => null,
    };

    /// <summary>The <c>modernvbert</c> config: <c>vlm_config</c>, or the root itself.</summary>
    private static HfConfig? Vlm(HfConfig config)
        => config.ModelType != ModelType ? HfConfig.Parse(config.Root.GetRawText(), config.Directory)
            : config.Root.TryGetProperty("vlm_config", out var vlm) && vlm.ValueKind == JsonValueKind.Object ? HfConfig.Parse(vlm.GetRawText(), config.Directory)
            : null;

    /// <summary>Whether the folder is a sentence-transformers multi-vector encoder with a projection.</summary>
    private static bool IsMultiVector(string directory)
    {
        string path = Path.Combine(directory, "config_sentence_transformers.json");
        if (!File.Exists(path) || !HfSentenceTransformers.HasDense(directory))
        {
            return false;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        return doc.RootElement.TryGetProperty("model_type", out var type) && type.ValueKind == JsonValueKind.String && type.GetString() == "MultiVectorEncoder";
    }
}
