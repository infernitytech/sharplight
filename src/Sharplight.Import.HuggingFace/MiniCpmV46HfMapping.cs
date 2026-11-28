using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// MiniCPM-V 4.6 (HF <c>minicpmv4_6</c>, <c>MiniCPMV4_6ForConditionalGeneration</c>; also MiniCPM-V-4.6-Thinking) → canonical <c>qwen3_5</c>: the
/// Qwen3.5 language model of <see cref="Qwen35HfMapping"/> (tensors under <c>model.language_model.</c>, the <c>qwen3_5_text</c> <c>text_config</c>)
/// plus the SigLIP tower with its ViT merger and final merger (<see cref="MiniCpmVVisionHfMapping"/>), the same canonical tower the GGUF
/// <c>minicpmv4_6</c> mmproj gives.
/// </summary>
internal sealed class MiniCpmV46HfMapping : IHfArchitectureMapping
{
    private readonly Qwen35HfMapping _text = new() { QwenVision = false };

    /// <inheritdoc/>
    public string Architecture => _text.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["minicpmv4_6"];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        var md = new Dictionary<string, object>(_text.MapHyperParameters(config, options), StringComparer.Ordinal);
        MiniCpmVVisionHfMapping.AddVisionHyperParameters(config, md, Architecture, config.Int("hidden_size"));
        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var text = tensors.Where(t => !MiniCpmVVisionHfMapping.IsVisionTensor(t.Key)).ToDictionary(t => t.Key, t => t.Value, StringComparer.Ordinal);
        var weights = new Dictionary<string, WeightInfo>(_text.MapWeights(config, text, options), StringComparer.Ordinal);
        var unmapped = new List<string>();
        foreach (var (name, tensor) in tensors)
        {
            if (!MiniCpmVVisionHfMapping.IsVisionTensor(name) || MiniCpmVVisionHfMapping.IsUnusedTensor(config, name))
            {
                continue;
            }

            if (MiniCpmVVisionHfMapping.MapVisionTensor(name, tensor) is { } w)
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
            throw new NotSupportedException($"minicpmv4_6: unmapped vision tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        return weights;
    }
}
