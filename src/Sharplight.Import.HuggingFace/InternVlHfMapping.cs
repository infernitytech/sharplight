using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// InternVL (HF <c>internvl</c>, <c>InternVLForConditionalGeneration</c>: OpenGVLab's InternVL3 / InternVL3.5 -hf releases) → canonical <c>decoder</c>:
/// the Qwen2 / Qwen3 language model of <see cref="DecoderHfMapping"/> (<c>text_config</c>; tensors <c>model.language_model.*</c> and <c>lm_head.*</c>,
/// or <c>language_model.model.*</c> / <c>language_model.lm_head.*</c> as the -hf releases store them) plus the InternViT tower and its projector
/// (<see cref="InternVlVisionHfMapping"/>), the same canonical model the GGUF <c>internvl</c> mmproj gives. The output head follows the stored
/// tensors: the -hf releases ship an <c>lm_head</c> of their own (untied, as transformers loads them), tiny checkpoints with tied embeddings none.
/// </summary>
internal sealed class InternVlHfMapping : IHfArchitectureMapping
{
    private static readonly DecoderHfMapping s_text = new();

    /// <inheritdoc/>
    public string Architecture => s_text.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["internvl"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        if (TextModelType(config) is not ("qwen2" or "qwen3"))
        {
            yield return $"internvl: text model type '{TextModelType(config)}' is not supported (qwen2, qwen3)";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        using var text = c.AsModelType(TextModelType(c)!);
        var md = new Dictionary<string, object>(s_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        InternVlVisionHfMapping.AddVisionHyperParameters(c, md, Architecture, text.Int("hidden_size"));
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
            if (!InternVlVisionHfMapping.IsVisionTensor(name))
            {
                textTensors[TextName(name)] = tensor;
            }
            else if (InternVlVisionHfMapping.MapVisionTensor(name, tensor) is { } mapped)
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
            throw new NotSupportedException($"internvl: unmapped vision tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        using var text = c.AsModelType(TextModelType(c)!);
        var weights = new Dictionary<string, WeightInfo>(s_text.MapWeights(text, textTensors, options), StringComparer.Ordinal);
        if (!weights.ContainsKey("lm_head.weight") && textTensors.TryGetValue("lm_head.weight", out var head))
        {
            // The config may claim tied embeddings (the PretrainedConfig default) while the checkpoint stores its own head, which transformers
            // loads untied (the text config decides); a stored head is always the one the model uses.
            weights["lm_head.weight"] = WeightTransforms.Plain(head.ToWeightInfo(), "lm_head.weight");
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

    // The language model's tensors under the names a Qwen2 / Qwen3 checkpoint uses.
    private static string TextName(string name)
        => name.StartsWith("language_model.model.", StringComparison.Ordinal) ? "model." + name["language_model.model.".Length..]
            : name.StartsWith("language_model.lm_head.", StringComparison.Ordinal) ? "lm_head." + name["language_model.lm_head.".Length..]
            : name.StartsWith("model.language_model.", StringComparison.Ordinal) ? "model." + name["model.language_model.".Length..]
            : name;
}
