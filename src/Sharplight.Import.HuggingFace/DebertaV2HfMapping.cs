using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face <c>deberta-v2</c> (DeBERTa-v2 / v3 and their fine-tunes: NLI / zero-shot classifiers, token classifiers, EdgeCoder
/// embeddings) → canonical <c>encoder</c> with disentangled relative attention (vocabulary documented on <c>EncoderAdapter</c> and
/// <c>DisentangledPositions</c>). The BERT-style layers keep their names' canonical forms; <c>encoder.rel_embeddings</c> and
/// <c>encoder.LayerNorm</c> (applied to them when <c>norm_rel_ebd</c> has <c>layer_norm</c>) become <c>relative_embedding</c> /
/// <c>relative_embedding_norm</c>, <c>pos_key_proj</c> / <c>pos_query_proj</c> (without <c>share_att_key</c>) <c>attention.pos_k</c> /
/// <c>pos_q</c>, <c>embeddings.embed_proj</c> (embedding_size below hidden_size) <c>token_embedding_projection</c>. Sequence classifiers'
/// ContextPooler (<c>pooler.dense</c> + <c>pooler_hidden_act</c>) and <c>classifier</c> become <c>classifier.pre</c> / <c>classifier.out</c>,
/// token classifiers' <c>classifier</c> <c>token_classifier</c>. The position table is only used with <c>position_biased_input</c>;
/// masked-LM / replaced-token heads are dropped. The convolution layer of DeBERTa-v2 xlarge / xxlarge (<c>conv_kernel_size</c>) is not
/// supported.
/// </summary>
internal sealed partial class DebertaV2HfMapping : IHfArchitectureMapping
{
    private const string Relative = "encoder.attention.relative.";

    /// <inheritdoc/>
    public string Architecture => "encoder";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["deberta-v2"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if ((c.GetInt("conv_kernel_size") ?? 0) > 0)
        {
            yield return "deberta-v2: the convolution layer (conv_kernel_size, DeBERTa-v2 xlarge / xxlarge) is not supported";
        }

        if (c.GetBool("relative_attention") != true && c.GetBool("position_biased_input") == false)
        {
            yield return "deberta-v2: a model without relative attention needs position_biased_input";
        }
    }

    private static bool IsSequenceClassifier(HfConfig c) => c.Architectures.Any(a => a.EndsWith("ForSequenceClassification", StringComparison.Ordinal));

    private static bool IsTokenClassifier(HfConfig c) => c.Architectures.Any(a => a.EndsWith("ForTokenClassification", StringComparison.Ordinal));

    private static bool PositionBiasedInput(HfConfig c) => c.GetBool("position_biased_input") ?? true;

    /// <summary>transformers' <c>max_relative_positions</c>, where values below 1 mean <c>max_position_embeddings</c>.</summary>
    private static int MaxRelativePositions(HfConfig c)
        => c.GetInt("max_relative_positions") is > 0 and var m ? m : c.GetInt("max_position_embeddings") ?? 512;

    /// <summary>The relative attention terms ("c2p", "p2c") of <c>pos_att_type</c> (a "|"-separated string or a list).</summary>
    private static string[] Terms(HfConfig c)
    {
        IEnumerable<string> raw = c.Get("pos_att_type") switch
        {
            { ValueKind: JsonValueKind.String } s => (s.GetString() ?? "").Split('|'),
            { ValueKind: JsonValueKind.Array } a => a.EnumerateArray().Select(v => v.GetString() ?? ""),
            _ => [],
        };
        return [.. raw.Select(t => t.Trim().ToLowerInvariant()).Where(t => t is "c2p" or "p2c").Distinct()];
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        const string a = "encoder.";
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = c.Int("num_hidden_layers"),
            [a + "hidden_size"] = c.Int("hidden_size"),
            [a + "ffn_hidden_size"] = c.Int("intermediate_size"),
            [a + "attention.head_count"] = c.Int("num_attention_heads"),
            [a + "norm_eps"] = (float)(c.GetDouble("layer_norm_eps") ?? 1e-7),
            [a + "context_length"] = c.GetInt("max_position_embeddings") ?? 512,
            [a + "mlp.activation"] = Activation(c, c.GetString("hidden_act") ?? "gelu"),
        };
        if (c.GetInt("attention_head_size") is { } headSize && headSize != c.Int("hidden_size") / c.Int("num_attention_heads"))
        {
            throw new NotSupportedException("deberta-v2: attention_head_size other than hidden_size / num_attention_heads is not supported.");
        }

        if (c.GetBool("relative_attention") == true)
        {
            var terms = Terms(c);
            if (terms.Length == 0)
            {
                throw new NotSupportedException("deberta-v2: relative attention without c2p / p2c terms (pos_att_type) is not supported.");
            }

            int buckets = c.GetInt("position_buckets") ?? -1;
            int maxRelative = MaxRelativePositions(c);
            md[Relative + "span"] = buckets > 0 ? buckets : maxRelative;
            md[Relative + "buckets"] = Math.Max(0, buckets);
            md[Relative + "max_distance"] = maxRelative;
            md[Relative + "terms"] = string.Join(',', terms);
        }

        if (IsSequenceClassifier(c))
        {
            md[CanonicalKeys.ClassifierHeadActivation] = Activation(c, c.GetString("pooler_hidden_act") ?? "gelu");
        }

        if ((IsSequenceClassifier(c) || IsTokenClassifier(c)) && c.Get("id2label") is { ValueKind: JsonValueKind.Object } map)
        {
            md[CanonicalKeys.ClassifierLabels] = map.EnumerateObject()
                .Select(p => (Index: int.Parse(p.Name, CultureInfo.InvariantCulture), Label: p.Value.GetString() ?? ""))
                .OrderBy(p => p.Index).Select(p => p.Label).ToArray();
        }

        return md;
    }

    private static string Activation(HfConfig c, string name) => name switch
    {
        "gelu" => "gelu",
        "gelu_new" or "gelu_pytorch_tanh" or "gelu_fast" => "gelu_tanh",
        "relu" => "relu",
        "silu" or "swish" => "silu",
        "tanh" => "tanh",
        var other => throw new NotSupportedException($"{c.ModelType}: activation '{other}' is not supported."),
    };

    [GeneratedRegex(@"^encoder\.layer\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex LayerName();

    /// <summary>Per-layer modules, HF module path to canonical module.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["attention.self.query_proj"] = "attention.q",
        ["attention.self.key_proj"] = "attention.k",
        ["attention.self.value_proj"] = "attention.v",
        ["attention.self.pos_key_proj"] = "attention.pos_k",
        ["attention.self.pos_query_proj"] = "attention.pos_q",
        ["attention.output.dense"] = "attention.o",
        ["attention.output.LayerNorm"] = "attention_norm",
        ["intermediate.dense"] = "mlp.up",
        ["output.dense"] = "mlp.down",
        ["output.LayerNorm"] = "mlp_norm",
    };

    /// <summary>Tensors outside the layers (after the <c>deberta.</c> prefix is dropped), HF name to canonical name.</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["embeddings.word_embeddings.weight"] = "token_embedding.weight",
        ["embeddings.token_type_embeddings.weight"] = "token_type_embedding.weight",
        ["embeddings.embed_proj.weight"] = "token_embedding_projection.weight",
        ["embeddings.LayerNorm.weight"] = "embedding_norm.weight",
        ["embeddings.LayerNorm.bias"] = "embedding_norm.bias",
        ["encoder.rel_embeddings.weight"] = "relative_embedding.weight",
        ["encoder.LayerNorm.weight"] = "relative_embedding_norm.weight",
        ["encoder.LayerNorm.bias"] = "relative_embedding_norm.bias",
    };

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var collector = new HfWeightCollector();
        bool sequence = IsSequenceClassifier(c);
        bool token = IsTokenClassifier(c);
        bool relative = c.GetBool("relative_attention") == true;
        bool normRelative = (c.GetString("norm_rel_ebd") ?? "none").Split('|').Any(p => p.Trim().Equals("layer_norm", StringComparison.OrdinalIgnoreCase));
        foreach (var (rawName, tensor) in tensors)
        {
            string name = rawName.StartsWith("deberta.", StringComparison.Ordinal) ? rawName["deberta.".Length..] : rawName;
            var info = tensor.ToWeightInfo();
            switch (name)
            {
                case "embeddings.position_embeddings.weight":
                    if (PositionBiasedInput(c))
                    {
                        collector.Add(info.As("position_embedding.weight"));
                    }

                    continue;
                case "pooler.dense.weight" or "pooler.dense.bias":
                    if (sequence)
                    {
                        collector.Add(info.As("classifier.pre." + name[(name.LastIndexOf('.') + 1)..]));
                    }

                    continue;
                case "classifier.weight" or "classifier.bias":
                    if (sequence || token)
                    {
                        collector.Add(info.As((token ? "token_classifier." : "classifier.out.") + name[(name.LastIndexOf('.') + 1)..]));
                    }

                    continue;
                case "encoder.LayerNorm.weight" or "encoder.LayerNorm.bias" when !normRelative:
                case "encoder.rel_embeddings.weight" when !relative:
                    continue;
            }

            if (IsIgnored(name))
            {
                continue;
            }

            if (s_global.TryGetValue(name, out var globalName))
            {
                collector.Add(info.As(globalName));
                continue;
            }

            var m = LayerName().Match(name);
            if (!m.Success || !s_layer.TryGetValue(m.Groups[2].Value, out var module))
            {
                throw new NotSupportedException($"{c.ModelType}: tensor '{rawName}' has no canonical mapping.");
            }

            collector.Add(info.As($"layers.{m.Groups[1].Value}.{module}.{m.Groups[3].Value}"));
        }

        return collector.Weights;
    }

    /// <summary>Buffers and the pre-training heads (masked LM, replaced-token detection, discriminator) that inference does not use.</summary>
    private static bool IsIgnored(string name)
        => name.EndsWith("position_ids", StringComparison.Ordinal)
        || name.EndsWith("._weight", StringComparison.Ordinal)   // stray copies in microsoft/deberta-v3-xsmall
        || name.StartsWith("lm_predictions.", StringComparison.Ordinal)
        || name.StartsWith("mask_predictions.", StringComparison.Ordinal)
        || name.StartsWith("cls.", StringComparison.Ordinal)
        || name.StartsWith("lm_head.", StringComparison.Ordinal)
        || name.StartsWith("discriminator", StringComparison.Ordinal)
        || name.StartsWith("generator", StringComparison.Ordinal)
        || name.StartsWith("pooler.", StringComparison.Ordinal)
        || name.StartsWith("classifier.", StringComparison.Ordinal);
}
