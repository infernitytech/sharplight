using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face <c>llava</c> (<c>LlavaForConditionalGeneration</c>) with a Pixtral tower (<c>vision_config.model_type</c> <c>pixtral</c>, e.g.
/// mistral-community/pixtral-12b): the Mistral (or Llama) text decoder of <see cref="DecoderHfMapping"/>, its tensors below
/// <c>language_model.model.*</c> / <c>language_model.lm_head.*</c> (or transformers 5's <c>model.language_model.*</c> / <c>lm_head.*</c>), plus the
/// Pixtral tower of <see cref="Mistral3VisionHfMapping"/> (the same <c>vision_tower.*</c> names). LLaVA has no patch merger (merge 1) and no projector
/// norm: <c>multi_modal_projector.linear_1</c> → <c>projector_hidden_act</c> → <c>linear_2</c>, with biases. This is the canonical tower the GGUF
/// <c>pixtral</c> mmproj of Pixtral-12B gives. <c>[IMG_BREAK]</c> is the text embedding row of that token.
/// </summary>
internal sealed class LlavaPixtralHfMapping : IHfArchitectureMapping
{
    private static readonly DecoderHfMapping s_text = new();

    private static readonly (string Prefix, string Replacement)[] s_prefixes =
    [
        ("language_model.model.", "model."),
        ("language_model.lm_head.", "lm_head."),
        ("model.language_model.", "model."),
        ("lm_head.", "lm_head."),
    ];

    /// <inheritdoc/>
    public string Architecture => s_text.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["llava"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        if (!Mistral3VisionHfMapping.HasTower(config))
        {
            yield return $"llava: vision tower '{Nested(config, "vision_config") ?? "clip_vision_model"}' is not supported (only pixtral)";
        }

        if (Nested(config, "text_config") is not ("mistral" or "llama"))
        {
            yield return $"llava: text model type '{Nested(config, "text_config")}' is not supported (mistral, llama)";
        }

        if (config.Root.TryGetProperty("vision_feature_select_strategy", out var s) && s.ValueKind == JsonValueKind.String && s.GetString() != "full")
        {
            // "default" drops the first patch (a CLIP class token); the Pixtral tower has none, so only "full" is meaningful.
            yield return $"llava: vision_feature_select_strategy '{s.GetString()}' is not supported with a pixtral tower (only full)";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        using var text = c.AsModelType(Nested(c, "text_config") ?? "mistral");
        var md = new Dictionary<string, object>(s_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        Mistral3VisionHfMapping.AddVisionHyperParameters(c, md, Architecture, text.Int("hidden_size"));
        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var textTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var vision = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var unmapped = new List<string>();
        foreach (var (name, tensor) in tensors)
        {
            if (Mistral3VisionHfMapping.IsVisionTensor(name))
            {
                if (Mistral3VisionHfMapping.MapVisionTensor(c, name, tensor.ToWeightInfo()) is { } w)
                {
                    vision[w.Name] = w;
                }
                else
                {
                    unmapped.Add(name);
                }
            }
            else if (TextName(name) is { } textName)
            {
                textTensors[textName] = tensor;
            }
            else
            {
                unmapped.Add(name);
            }
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"llava: unmapped tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        using var text = c.AsModelType(Nested(c, "text_config") ?? "mistral");
        var weights = new Dictionary<string, WeightInfo>(s_text.MapWeights(text, textTensors, options), StringComparer.Ordinal);
        foreach (var (name, w) in vision)
        {
            weights[name] = w;
        }

        var embedding = weights.TryGetValue("token_embedding.weight", out var e) ? e
            : throw new InvalidDataException("llava: the language model has no token embedding.");
        var separator = Mistral3VisionHfMapping.RowSeparator(c, embedding);
        weights[separator.Name] = separator;
        return weights;
    }

    private static string? Nested(HfConfig c, string key)
        => c.Root.TryGetProperty(key, out var nested) && nested.ValueKind == JsonValueKind.Object
           && nested.TryGetProperty("model_type", out var type) && type.ValueKind == JsonValueKind.String
            ? type.GetString()
            : null;

    // The language model's tensors under the names a Mistral checkpoint uses; null for anything else.
    private static string? TextName(string name)
    {
        foreach (var (prefix, replacement) in s_prefixes)
        {
            if (name.StartsWith(prefix, StringComparison.Ordinal))
            {
                return replacement + name[prefix.Length..];
            }
        }

        return null;
    }
}
