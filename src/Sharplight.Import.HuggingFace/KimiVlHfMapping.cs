using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Kimi-VL (HF <c>kimi_vl</c>, <c>KimiVLForConditionalGeneration</c>: moonshotai/Kimi-VL-A3B-Instruct, -Thinking-2506) and Kimi K2.5 / K2.6
/// (<c>kimi_k25</c>, <c>KimiK25ForConditionalGeneration</c>) → canonical <c>latent_decoder</c>: the DeepSeek-V3 / Kimi-K2 language model of
/// <see cref="LatentDecoderHfMapping"/> (<c>text_config</c>; tensors <c>language_model.model.*</c> / <c>language_model.lm_head.*</c> as published, or
/// <c>model.language_model.*</c> / <c>lm_head.*</c> as transformers' native <c>kimi_k25</c> saves them) plus the MoonViT tower and its projector
/// (<see cref="KimiVisionHfMapping"/>), the same canonical model the GGUF <c>kimivl</c> / <c>kimik25</c> mmprojs give.
/// </summary>
internal sealed class KimiVlHfMapping : IHfArchitectureMapping
{
    private static readonly LatentDecoderHfMapping s_text = new();

    /// <inheritdoc/>
    public string Architecture => s_text.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["kimi_vl", "kimi_k25"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        string text = TextModelType(config);
        if (!s_text.ModelTypes.Contains(text, StringComparer.OrdinalIgnoreCase))
        {
            yield return $"{config.ModelType}: text model type '{text}' is not supported ({string.Join(", ", s_text.ModelTypes)})";
        }

        if (KimiVisionHfMapping.VisionConfig(config) is null && config.Root.TryGetProperty("vision_config", out _))
        {
            yield return $"{config.ModelType}: vision_config.mm_projector_type is not supported (patchmerger, patchmergerv2)";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        using var text = c.AsModelType(TextModelType(c));
        var md = new Dictionary<string, object>(s_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        KimiVisionHfMapping.AddVisionHyperParameters(c, md, Architecture, text.Int("hidden_size"), c.ModelType == "kimi_vl" ? 4096 : 16384);
        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var textTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var vision = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var unmapped = new List<string>();
        int heads = KimiVisionHfMapping.VisionConfig(c) is { } vc ? KimiVisionHfMapping.Heads(vc) : 1;
        foreach (var (name, tensor) in tensors)
        {
            if (!KimiVisionHfMapping.IsVisionTensor(name))
            {
                textTensors[TextName(name)] = tensor;
            }
            else if (KimiVisionHfMapping.MapVisionTensor(name, tensor, heads) is { } mapped)
            {
                foreach (var w in mapped)
                {
                    vision[w.Name] = w;
                }
            }
            else
            {
                unmapped.Add(name);
            }
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"{c.ModelType}: unmapped vision tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        using var text = c.AsModelType(TextModelType(c));
        var weights = new Dictionary<string, WeightInfo>(s_text.MapWeights(text, textTensors, options), StringComparer.Ordinal);
        foreach (var (name, w) in vision)
        {
            weights[name] = w;
        }

        return weights;
    }

    private static string TextModelType(HfConfig c)
        => c.Root.TryGetProperty("text_config", out var text) && text.ValueKind == JsonValueKind.Object
           && text.TryGetProperty("model_type", out var type) && type.ValueKind == JsonValueKind.String
            ? type.GetString()!
            : "deepseek_v3";

    // The language model's tensors under the names a DeepSeek-V3 checkpoint uses.
    private static string TextName(string name)
        => name.StartsWith("language_model.model.", StringComparison.Ordinal) ? "model." + name["language_model.model.".Length..]
            : name.StartsWith("language_model.lm_head.", StringComparison.Ordinal) ? "lm_head." + name["language_model.lm_head.".Length..]
            : name.StartsWith("model.language_model.", StringComparison.Ordinal) ? "model." + name["model.language_model.".Length..]
            : name;
}
