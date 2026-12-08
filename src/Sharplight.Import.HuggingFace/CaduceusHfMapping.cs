using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Caduceus (<c>model_type</c> <c>caduceus</c>, the remote-code <c>CaduceusForMaskedLM</c> of kuleshov-group/caduceus-ps_* / caduceus-ph_*) → canonical
/// <c>caduceus</c> (documented on <c>CaduceusAdapter</c>): BiMamba blocks (<c>mixer[.submodule].mamba_fwd</c> → <c>ssm.*</c>, <c>mamba_rev</c> →
/// <c>ssm_rev.*</c>, its tied in / out projections left out), RMS norms, the token embeddings (<c>word_embeddings[.embedding]</c>) that the masked-LM
/// head reuses, and with RCPS the complement map of <c>config.json</c> (padded like the model pads its vocabulary). The tokenizer is the
/// character tokenizer of <c>tokenization_caduceus.py</c> (<see cref="HfTokenizerTranslator"/>). Rejected: untied BiMamba projections, biased Mamba
/// projections, convolutions without bias, LayerNorm instead of RMSNorm, and RCPS without the fused add + norm (a different stream order).
/// </summary>
internal sealed partial class CaduceusHfMapping : IHfArchitectureMapping
{
    /// <summary>The model type.</summary>
    public const string ModelType = "caduceus";

    private static readonly Dictionary<string, string> s_mixer = new(StringComparer.Ordinal)
    {
        ["x_proj.weight"] = "x.weight",
        ["dt_proj.weight"] = "dt.weight",
    };

    /// <inheritdoc/>
    public string Architecture => "caduceus";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ModelType];

    [GeneratedRegex(@"^(?:caduceus\.)?backbone\.layers\.(\d+)\.(?:mixer\.(?:submodule\.)?mamba_(fwd|rev)\.(.+)|norm\.weight)$")]
    private static partial Regex LayerName();

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        var ssm = Ssm(config);
        if (ssm?.Bool("bias", false) == true)
        {
            yield return "caduceus: Mamba projections with a bias (ssm_cfg.bias) are not supported.";
        }

        if (ssm?.Bool("conv_bias", true) == false)
        {
            yield return "caduceus: Mamba convolutions without a bias (ssm_cfg.conv_bias false) are not supported.";
        }

        if (config.GetBool("rms_norm") == false)
        {
            yield return "caduceus: LayerNorm blocks (rms_norm false) are not supported.";
        }

        if (config.GetBool("bidirectional") != false && config.GetBool("bidirectional_weight_tie") == false)
        {
            yield return "caduceus: BiMamba without tied projections (bidirectional_weight_tie false) is not supported.";
        }

        if (config.GetString("bidirectional_strategy") is { } strategy && strategy is not ("add" or "ew_multiply"))
        {
            yield return $"caduceus: bidirectional_strategy '{strategy}' is not supported.";
        }

        if (config.GetBool("rcps") == true && config.GetBool("fused_add_norm") == false)
        {
            yield return "caduceus: RCPS without fused_add_norm is not supported (its blocks keep the strands in place instead of swapping them).";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        bool rcps = c.GetBool("rcps") ?? false;
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = c.Int("n_layer"),
            [a + "hidden_size"] = c.Int("d_model"),
            [a + "norm_eps"] = (float)(c.GetDouble("norm_epsilon") ?? 1e-5),
            [a + "ssm.conv_kernel"] = Ssm(c)?.Int("d_conv", 4) ?? 4,
            [a + "rcps"] = rcps,
            [a + "bidirectional"] = c.GetBool("bidirectional") ?? true,
            [a + "bidirectional.strategy"] = c.GetString("bidirectional_strategy") ?? "add",
            [CanonicalKeys.BioSequenceAlphabet] = "dna",
        };
        if (rcps)
        {
            md[a + "complement_map"] = ComplementMap(c);
        }

        return md;
    }

    /// <inheritdoc/>
    /// <remarks>The context length is the tokenizer's <c>model_max_length</c> (the checkpoint names' <c>seqlen-131k</c>); config.json has none.</remarks>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
        string path = Path.Combine(directory, "tokenizer_config.json");
        if (File.Exists(path) && JsonValues.ReadFile(path) is { ValueKind: JsonValueKind.Object } tokenizer && tokenizer.IntOrNull("model_max_length") is int length and > 0)
        {
            metadata[Architecture + ".context_length"] = length;
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var collector = new HfWeightCollector();
        foreach (var (name, tensor) in tensors.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            var w = tensor.ToWeightInfo();
            var m = LayerName().Match(name);
            bool mapped = m.Success ? MapLayerTensor($"layers.{m.Groups[1].Value}.", m.Groups[2].Value, m.Groups[3].Value, w, collector) : MapGlobalTensor(name, w, collector);
            if (!mapped)
            {
                collector.AddUnmapped(name);
            }
        }

        collector.ThrowIfUnmapped("caduceus");
        return collector.Weights;
    }

    private static bool MapGlobalTensor(string name, WeightInfo w, HfWeightCollector collector)
    {
        string bare = name.StartsWith("caduceus.", StringComparison.Ordinal) ? name["caduceus.".Length..] : name;
        switch (bare)
        {
            case "backbone.embeddings.word_embeddings.weight" or "backbone.embeddings.word_embeddings.embedding.weight":
                collector.Add(WeightTransforms.Plain(w, "token_embedding.weight"));
                return true;
            case "backbone.norm_f.weight":
                collector.Add(WeightTransforms.Plain(w, "output_norm.weight"));
                return true;
            case "backbone.embeddings.word_embeddings.complement_map" or "lm_head.complement_map":
                return true;   // buffers; the complement map comes from config.json
            case "lm_head.weight" or "lm_head.lm_head.weight":
                return true;   // tied to the token embeddings (CaduceusForMaskedLM.tie_weights)
            default:
                return false;
        }
    }

    private static bool MapLayerTensor(string prefix, string direction, string suffix, WeightInfo w, HfWeightCollector collector)
    {
        if (direction.Length == 0)
        {
            collector.Add(WeightTransforms.Plain(w, prefix + "input_norm.weight"));
            return true;
        }

        string mixer = prefix + (direction == "fwd" ? "ssm." : "ssm_rev.");
        if (s_mixer.TryGetValue(suffix, out var renamed))
        {
            collector.Add(WeightTransforms.Plain(w, mixer + renamed));
            return true;
        }

        switch (suffix)
        {
            case "in_proj.weight" or "out_proj.weight":
                if (direction == "fwd")
                {
                    collector.Add(WeightTransforms.Plain(w, mixer + (suffix == "in_proj.weight" ? "in.weight" : "out.weight")));
                }

                return true;   // the reverse mixer's copies are the tied forward ones
            case "A_log":
                collector.Add(WeightValues.ToF32(w, mixer + "a", map: static v => -MathF.Exp(v)));   // A = -exp(A_log), [inner, N]
                return true;
            case "D":
                collector.Add(WeightValues.ToF32(w, mixer + "d"));
                return true;
            case "dt_proj.bias":
                collector.Add(WeightValues.ToF32(w, mixer + "dt_bias"));
                return true;
            case "conv1d.bias":
                collector.Add(WeightValues.ToF32(w, mixer + "conv1d.bias"));
                return true;
            case "conv1d.weight":
                collector.Add(WeightValues.ToF32(w, mixer + "conv1d.weight", new Shape(w.Shape[0].Fixed, w.Shape[w.Shape.Rank - 1].Fixed)));
                return true;
            default:
                return false;
        }
    }

    private static JsonElement? Ssm(HfConfig c) => c.Get("ssm_cfg") is { ValueKind: JsonValueKind.Object } v ? v : null;

    // The complement of every token id over the padded vocabulary (Caduceus.__init__ pads vocab_size to pad_vocab_size_multiple and maps the
    // padding rows to themselves).
    private static int[] ComplementMap(HfConfig c)
    {
        int vocabulary = c.Int("vocab_size");
        int multiple = c.GetInt("pad_vocab_size_multiple") ?? 1;
        if (multiple > 1 && vocabulary % multiple != 0)
        {
            vocabulary += multiple - (vocabulary % multiple);
        }

        var map = Enumerable.Range(0, vocabulary).ToArray();
        if (c.Get("complement_map") is { ValueKind: JsonValueKind.Object } configured)
        {
            foreach (var entry in configured.EnumerateObject())
            {
                if (int.TryParse(entry.Name, System.Globalization.CultureInfo.InvariantCulture, out int id) && id >= 0 && id < vocabulary && entry.Value.ValueKind == JsonValueKind.Number)
                {
                    map[id] = entry.Value.GetInt32();
                }
            }
        }

        return map;
    }
}
