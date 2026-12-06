using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// StripedHyena (<c>model_type</c> <c>stripedhyena</c>, the remote-code <c>StripedHyenaModelForCausalLM</c> of togethercomputer/evo-1-8k-base,
/// evo-1-131k-base) → canonical <c>striped_hyena</c> (documented on <c>StripedHyenaAdapter</c>). Hyena blocks: the projections, short filter and its
/// bias are reordered from the training layout's per-head column split (<c>column_split_hyena</c>: per head x2 | x1 | v of head_dim channels each)
/// into three contiguous blocks; poles and residues [H, N, 1, 2] become [H, N, 2] f32. Attention blocks: the fused <c>Wqkv</c> (q | k | v) and the
/// output projection; the stored rotary <c>inv_freq</c> (bf16 in the published checkpoints, which the remote code recomputes in f32) is dropped and
/// the rotary frequencies come from <c>rotary_emb_base</c>, with the linear position scale of <c>use_interpolated_rotary_pos_emb</c>. Evo's byte
/// tokenizer (<c>ByteTokenizer</c>) marks a DNA model (<see cref="CanonicalKeys.BioSequenceAlphabet"/> "dna"), served as a causal
/// <c>IBioSequenceModel</c> as well as a language model. Rejected: grouped Hyena filters, grouped-query attention, untied output embeddings
/// stored in another layout, unknown block indices.
/// </summary>
internal sealed partial class StripedHyenaHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => "striped_hyena";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["stripedhyena"];

    [GeneratedRegex(@"^(?:backbone\.)?blocks\.(\d+)\.(.+)$")]
    private static partial Regex BlockName();

    private static readonly Dictionary<string, string> s_plain = new(StringComparer.Ordinal)
    {
        ["pre_norm.scale"] = "input_norm.weight",
        ["post_norm.scale"] = "post_norm.weight",
        ["mlp.l1.weight"] = "mlp.gate.weight",
        ["mlp.l2.weight"] = "mlp.up.weight",
        ["mlp.l3.weight"] = "mlp.down.weight",
        ["out_filter_dense.weight"] = "hyena.out.weight",
        ["out_filter_dense.bias"] = "hyena.out.bias",
        ["inner_mha_cls.Wqkv.weight"] = "attention.qkv.weight",
        ["inner_mha_cls.Wqkv.bias"] = "attention.qkv.bias",
        ["inner_mha_cls.out_proj.weight"] = "attention.o.weight",
        ["inner_mha_cls.out_proj.bias"] = "attention.o.bias",
    };

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        // One filter per channel is hyena_filter_groups 1 (num_systems = hidden_size / groups); the remote code's default is hidden_size.
        if ((config.GetInt("hyena_filter_groups") ?? config.GetInt("hidden_size")) != 1)
        {
            yield return "stripedhyena: grouped Hyena filters (hyena_filter_groups other than 1) are not supported.";
        }

        if ((config.GetInt("proj_groups") ?? 1) != 1)
        {
            yield return "stripedhyena: grouped-query attention (proj_groups other than 1) is not supported.";
        }

        if (config.GetBool("smeared_gqa") == true)
        {
            yield return "stripedhyena: smeared_gqa is not supported.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var kinds = Kinds(c);
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = kinds.Length,
            [a + "hidden_size"] = c.Int("hidden_size"),
            [a + "norm_eps"] = (float)(c.GetDouble("eps") ?? 1e-5),
            [a + "block_kinds"] = kinds,
            [a + "attention.head_count"] = c.Int("num_attention_heads"),
            [a + "rope.base"] = (float)(c.GetDouble("rotary_emb_base") ?? 10000),
            [a + "hyena.short_filter_length"] = c.GetInt("short_filter_length") ?? 3,
            [a + "mlp.activation"] = c.GetString("mlp_activation") ?? "silu",
            [a + "context_length"] = c.GetInt("max_seqlen") ?? 8192,
        };
        if (c.GetBool("use_interpolated_rotary_pos_emb") == true && c.GetDouble("rotary_emb_scaling_factor") is { } factor and > 0)
        {
            md[a + "rope.freq_scale"] = (float)(1 / factor);
        }

        return md;
    }

    /// <inheritdoc/>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
        // Evo's byte tokenizer over nucleotide letters: a DNA language model (the bio client scores sequences with it).
        if (HfTokenizerTranslator.IsByteTokenizer(directory, config))
        {
            metadata[CanonicalKeys.BioSequenceAlphabet] = "dna";
        }
    }

    /// <summary>Per layer "attention" (<c>attn_layer_idxs</c>) or "hyena" (<c>hyena_layer_idxs</c>).</summary>
    private static string[] Kinds(HfConfig c)
    {
        int layers = c.Int("num_layers");
        var attention = Indices(c, "attn_layer_idxs");
        var hyena = Indices(c, "hyena_layer_idxs");
        var kinds = new string[layers];
        for (int i = 0; i < layers; i++)
        {
            kinds[i] = attention.Contains(i) ? "attention"
                : hyena.Contains(i) ? "hyena"
                : throw new NotSupportedException($"stripedhyena: block {i} is in neither attn_layer_idxs nor hyena_layer_idxs.");
        }

        return kinds;
    }

    private static HashSet<int> Indices(HfConfig c, string key)
        => c.Get(key) is { ValueKind: System.Text.Json.JsonValueKind.Array } list ? [.. list.EnumerateArray().Select(v => v.GetInt32())] : [];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        int heads = c.Int("num_attention_heads");
        int hidden = c.Int("hidden_size");
        bool columnSplit = c.GetBool("column_split_hyena") ?? true;
        var collector = new HfWeightCollector();
        foreach (var (name, tensor) in tensors.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            var w = tensor.ToWeightInfo();
            switch (name)
            {
                case "backbone.embedding_layer.weight" or "embedding_layer.weight":
                    collector.Add(WeightTransforms.Plain(w, "token_embedding.weight"));
                    continue;
                case "backbone.norm.scale" or "norm.scale":
                    collector.Add(WeightTransforms.Plain(w, "output_norm.weight"));
                    continue;
                case "backbone.unembed.weight" or "unembed.weight":
                    if (!(c.GetBool("tie_embeddings") ?? true))
                    {
                        collector.Add(WeightTransforms.Plain(w, "lm_head.weight"));
                    }

                    continue;
            }

            var m = BlockName().Match(name);
            if (!m.Success || !TryMapBlockTensor($"layers.{m.Groups[1].Value}.", m.Groups[2].Value, w, collector, heads, hidden, columnSplit))
            {
                collector.AddUnmapped(name);
            }
        }

        collector.ThrowIfUnmapped("stripedhyena");
        return collector.Weights;
    }

    private static bool TryMapBlockTensor(string prefix, string suffix, WeightInfo w, HfWeightCollector collector, int heads, int hidden, bool columnSplit)
    {
        if (s_plain.TryGetValue(suffix, out var renamed))
        {
            collector.Add(WeightTransforms.Plain(w, prefix + renamed));
            return true;
        }

        int headDim = hidden / heads;
        switch (suffix)
        {
            case "inner_mha_cls.rotary_emb.inv_freq":
                return true;   // recomputed from rotary_emb_base, as the remote code does for a bf16 copy
            case "projections.weight":
                collector.Add(columnSplit ? w.GatherRows(prefix + "hyena.in.weight", SplitBlocks(heads, headDim)) : WeightTransforms.Plain(w, prefix + "hyena.in.weight"));
                return true;
            case "projections.bias":
                collector.Add(SplitF32(w, prefix + "hyena.in.bias", new Shape(3L * hidden), heads, headDim, 1, columnSplit));
                return true;
            case "filter.short_filter_weight":
                long taps = w.Shape[w.Shape.Rank - 1].Fixed;
                collector.Add(SplitF32(w, prefix + "hyena.conv.weight", new Shape(3L * hidden, taps), heads, headDim, taps, columnSplit));
                return true;
            case "filter.short_filter_bias":
                collector.Add(SplitF32(w, prefix + "hyena.conv.bias", new Shape(3L * hidden), heads, headDim, 1, columnSplit));
                return true;
            case "filter.D":
                collector.Add(WeightValues.ToF32(w, prefix + "hyena.d"));
                return true;
            case "filter.poles" or "filter.residues":
                // [H, N, 1, 2] (complex as (re, im)) → [H, N, 2].
                var shape = new Shape(w.Shape[0].Fixed, w.Shape[1].Fixed, 2);
                collector.Add(WeightValues.ToF32(w, prefix + (suffix == "filter.poles" ? "hyena.poles" : "hyena.residues"), shape));
                return true;
            default:
                return false;
        }
    }

    /// <summary>The row blocks of the column split, in the order x2 (all heads) | x1 | v: source rows head · 3·d + part · d.</summary>
    private static IEnumerable<(long FirstRow, long Rows)> SplitBlocks(int heads, int headDim)
    {
        for (int part = 0; part < 3; part++)
        {
            for (int head = 0; head < heads; head++)
            {
                yield return ((long)(head * 3 + part) * headDim, headDim);
            }
        }
    }

    /// <summary>A small tensor with rows of <paramref name="inner"/> values, in f32 and (with the column split) in the order of <see cref="SplitBlocks"/>.</summary>
    private static WeightInfo SplitF32(WeightInfo w, string name, Shape shape, int heads, int headDim, long inner, bool columnSplit)
    {
        if (!columnSplit)
        {
            return WeightValues.ToF32(w, name, shape);
        }

        return WeightInfo.Derived(name, DataType.F32, shape, () =>
            WeightTransforms.ReorderVHeads(WeightValues.ToBytes(WeightValues.ReadFloats(w)), 4, 1, heads, 3, headDim * inner));
    }
}
