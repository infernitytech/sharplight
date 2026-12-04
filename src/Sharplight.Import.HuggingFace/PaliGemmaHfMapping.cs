using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face <c>paligemma</c> (PaliGemma, PaliGemma 2): the text decoder, a Gemma (<c>text_config.model_type</c> <c>gemma</c>) or Gemma 2
/// (<c>gemma2</c>) decoder mapped by that family's mapping, plus the SigLIP tower and the linear projector (<see cref="PaliGemmaVisionHfMapping"/>).
/// The language model's tensors sit below <c>language_model.</c> (<c>language_model.model.*</c>, or <c>model.language_model.*</c> as
/// transformers 5 saves them). The text configs omit <c>head_dim</c> and rely on the Gemma default of 256, which differs from hidden size over
/// head count in PaliGemma 2; PaliGemma 2's final logits keep Gemma 2's soft cap (as transformers 5 applies it). Image prompts
/// are prefix-LM prompts as transformers' <c>token_type_ids</c> mask them: the images' rows first, then <c>&lt;bos&gt;</c>, the prompt and a
/// newline, every row of that prefix attending to every other (<c>image_attention</c> <c>prefix</c>), the generated rows causal. Text-only
/// prompts are decoded causally (transformers' eager path without <c>token_type_ids</c>). Checkpoints without a chat template get PaliGemma's
/// prompt format as one (<see cref="PromptTemplate"/>).
/// </summary>
internal sealed class PaliGemmaHfMapping : IHfArchitectureMapping
{
    private const int GemmaDefaultHeadDim = 256;
    private static readonly Gemma1HfMapping s_gemma = new();
    private static readonly DecoderHfMapping s_gemma2 = new();

    /// <inheritdoc/>
    public string Architecture => "decoder";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["paligemma"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        if (TextModelType(config) is not (null or "gemma" or "gemma2"))
        {
            yield return $"paligemma: text model type '{TextModelType(config)}' is not supported (gemma, gemma2)";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string textType = TextModelType(c) ?? "gemma";
        using var text = c.AsModelType(textType);
        var md = new Dictionary<string, object>(TextMapping(textType).MapHyperParameters(text, options), StringComparer.Ordinal);
        if (c.GetInt("head_dim") is null)
        {
            md["decoder.attention.head_dim"] = GemmaDefaultHeadDim;
            md["decoder.rope.dim"] = GemmaDefaultHeadDim;
        }

        // transformers sets use_bidirectional_attention in PaliGemma's text config for its prefix; the decoder itself is causal, with the
        // configured (causal) sliding window.
        if (md.Remove("decoder.attention.causal") && c.GetInt("sliding_window") is { } window && md.ContainsKey("decoder.attention.sliding_window"))
        {
            md["decoder.attention.sliding_window"] = window;
        }

        // PaliGemma 2 keeps Gemma 2's final logit soft cap (transformers 5's PaliGemmaForConditionalGeneration applies it, as big_vision does;
        // older transformers releases did not, which changes no greedy choice).
        PaliGemmaVisionHfMapping.AddVisionHyperParameters(c, md, Architecture, text.Int("hidden_size"));
        return md;
    }

    /// <summary>
    /// PaliGemmaProcessor's prompt as a chat template, for checkpoints that ship none: <c>&lt;bos&gt;</c>, the user messages' text with an
    /// <c>&lt;image&gt;</c> placeholder per image part (the prompt assembly moves the images' rows before every text row), and a newline; the
    /// answer follows directly.
    /// </summary>
    internal const string PromptTemplate =
        "{{- bos_token -}}{%- for message in messages -%}{%- if message['role'] == 'user' -%}{%- if message['content'] is string -%}{{- message['content'] -}}"
        + "{%- else -%}{%- for item in message['content'] -%}{%- if item['type'] == 'image' -%}<image>{%- elif item['type'] == 'text' -%}{{- item['text'] -}}"
        + "{%- endif -%}{%- endfor -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{- '\\n' -}}";

    /// <inheritdoc/>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
        metadata.TryAdd(CanonicalKeys.ChatTemplate, PromptTemplate);
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        string textType = TextModelType(c) ?? "gemma";
        var textTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var unmapped = new List<string>();
        var vision = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        foreach (var (name, tensor) in tensors)
        {
            if (TextName(name) is { } textName)
            {
                textTensors[textName] = tensor;
            }
            else if (PaliGemmaVisionHfMapping.IsVisionTensor(name) && !PaliGemmaVisionHfMapping.IsUnusedTensor(name))
            {
                if (PaliGemmaVisionHfMapping.MapVisionTensor(name, tensor) is { } w)
                {
                    vision[w.Name] = w;
                }
                else
                {
                    unmapped.Add(name);
                }
            }
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"paligemma: unmapped vision tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        using var text = c.AsModelType(textType);
        var weights = new Dictionary<string, WeightInfo>(TextMapping(textType).MapWeights(text, textTensors, options), StringComparer.Ordinal);
        foreach (var (name, w) in vision)
        {
            weights[name] = w;
        }

        return weights;
    }

    private static IHfArchitectureMapping TextMapping(string textType) => textType == "gemma2" ? s_gemma2 : s_gemma;

    private static string? TextModelType(HfConfig c)
        => c.Root.TryGetProperty("text_config", out var text) && text.ValueKind == JsonValueKind.Object
           && text.TryGetProperty("model_type", out var type) && type.ValueKind == JsonValueKind.String
            ? type.GetString()
            : null;

    // The language model's tensors under the names a Gemma checkpoint uses; null for the vision tower and the projector.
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

    private static readonly (string Prefix, string Replacement)[] s_prefixes =
    [
        ("language_model.model.", "model."),
        ("language_model.lm_head.", "lm_head."),
        ("model.language_model.", "model."),
        ("lm_head.", "lm_head."),
    ];
}
