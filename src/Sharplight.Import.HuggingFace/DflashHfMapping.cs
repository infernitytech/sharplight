using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// z-lab DFlash / DFlash2 drafter checkpoints (<c>DFlashDraftModel</c>, <c>DFlash2DraftModel</c>: a <c>qwen3</c> config with a
/// <c>dflash_config</c> block; <see cref="HfConfig.ModelType"/> reports them as <c>dflash</c>) → canonical <c>dflash</c> (vocabulary on
/// <c>DflashDraftHead</c>, the same description as llama.cpp's <c>dflash</c> GGUF form). The drafters have no tokenizer, token embedding or LM
/// head: they use their target's. Target layers: <c>target_layer_ids</c> name layer outputs, the canonical ids layer inputs (id + 1, as llama.cpp's
/// converter writes them), except for drafters of looped Inkling 2 targets, whose ids count layer visits and end at the visit count
/// (<c>num_target_layers</c>, the target's final-norm output): those are kept as they are. DFlash2 adds the convolutions
/// (<c>conv_kernel_size</c>, <c>conv_group_size</c>) and the selector (<c>selector_rank</c>, <c>selector_top_k</c>,
/// <c>selector_softcap_mode</c>); <c>final_logit_softcapping</c> caps the selector's logits, or with <c>after_correction</c> its scores.
/// DSpark drafters on the plain backbone (#558; <c>Qwen3DSparkModel</c> as deepseek-ai's <c>dspark_*_block7</c>, speculators'
/// <c>DSparkDraftModel</c> with its <c>transformer_layer_config</c> and <c>aux_hidden_state_layer_ids</c>, which already are layer-input ids) add
/// the vanilla Markov head (<c>markov_head.markov_w{1,2}</c>), the confidence head (<c>confidence_head.proj</c>) and a reduced vocabulary
/// (<c>d2t</c> offsets, <c>draft_vocab_size</c>); <c>sample_from_anchor</c> defaults as llama.cpp's converter (true unless the config is a
/// speculators / EAGLE-3-style export). As llama.cpp, a full-vocabulary drafter's own <c>lm_head</c> is dropped in favour of its target's.
/// </summary>
internal sealed class DflashHfMapping : IHfArchitectureMapping
{
    /// <summary>The model type <see cref="HfConfig.ModelType"/> reports for DFlash drafters.</summary>
    public const string ModelType = "dflash";

    /// <inheritdoc/>
    public string Architecture => "dflash";

    /// <inheritdoc/>
    public bool IsDraftModel => true;

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ModelType];

    /// <summary>Whether <paramref name="c"/> describes a DFlash drafter (its class name, or a <c>dflash_config</c> block).</summary>
    internal static bool IsDrafter(HfConfig c)
        => c.Architectures.Any(a => a is "DFlashDraftModel" or "DFlash2DraftModel") || IsDspark(c)
            || (c.Root.TryGetProperty("dflash_config", out var d) && d.ValueKind == JsonValueKind.Object);

    /// <summary>Whether <paramref name="c"/> is a DSpark drafter on the plain (Qwen3-style) backbone (llama.cpp's <c>DSparkModel</c> classes).</summary>
    internal static bool IsDspark(HfConfig c)
        => c.Architectures.Any(a => a is "Qwen3DSparkModel" or "DSparkDraftModel" or "DSparkSpeculator" or "Lfm2DSparkDraftModel" or "LingDSparkModel")
            || c.GetString("speculators_model_type") == "dspark";

    /// <summary>The DSpark pending row is a prediction slot: the config's <c>sample_from_anchor</c>, else true except for speculators / EAGLE-3-style exports.</summary>
    private static bool SampleFromAnchor(HfConfig c)
        => c.Root.TryGetProperty("sample_from_anchor", out var s) && s.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? s.ValueKind == JsonValueKind.True
            : !c.Root.TryGetProperty("transformer_layer_config", out _) && !c.Root.TryGetProperty("aux_hidden_state_layer_ids", out _);

    // A reduced draft vocabulary: draft_vocab_size below vocab_size.
    private static bool ReducedVocabulary(HfConfig c)
        => c.GetInt("draft_vocab_size") is { } draft && c.GetInt("vocab_size") is { } vocab && draft < vocab;

    private static JsonElement? DflashConfig(HfConfig c)
        => c.Root.TryGetProperty("dflash_config", out var d) && d.ValueKind == JsonValueKind.Object ? d : null;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        var d = DflashConfig(c);
        if (TargetLayerIds(c).Length == 0)
        {
            yield return "The DFlash drafter names no target_layer_ids.";
        }

        if (HfMappingHelpers.OptionalNumber(d, "mask_token_id") is null && c.GetInt("mask_token_id") is null)
        {
            yield return "The DFlash drafter has no mask_token_id.";
        }

        if (d is { } cfg && cfg.TryGetProperty("selector_softcap_mode", out var mode) && mode.GetString() is not ("before_correction" or "after_correction"))
        {
            yield return $"DFlash2 selector_softcap_mode '{mode.GetString()}' is not supported.";
        }

        if (c.GetString("hidden_act") is { } act && act is not ("silu" or "gelu_pytorch_tanh"))
        {
            yield return $"DFlash hidden activation '{act}' is not supported.";
        }

        if (IsDspark(c) && c.GetString("markov_head_type") is { } markov && markov != "vanilla")
        {
            yield return $"DSpark Markov head type '{markov}' is not supported (only 'vanilla').";
        }
    }

    // target_layer_ids from dflash_config, else the root.
    private static int[] TargetLayerIds(HfConfig c)
    {
        JsonElement? ids = DflashConfig(c) is { } d && d.TryGetProperty("target_layer_ids", out var nested) ? nested : c.Get("target_layer_ids");
        if (ids is null && c.Get("aux_hidden_state_layer_ids") is { ValueKind: JsonValueKind.Array } aux)
        {
            // speculators: layer-input ids (llama.cpp's converter subtracts 1 and its DFlash base adds it back).
            return [.. aux.EnumerateArray().Select(e => e.GetInt32() - 1)];
        }

        return ids is { ValueKind: JsonValueKind.Array } array ? [.. array.EnumerateArray().Select(e => e.GetInt32())] : [];
    }

    /// <summary>
    /// The canonical target layers (layer-input ids): <c>target_layer_ids</c> + 1, or the ids themselves when they end at
    /// <c>num_target_layers</c> (Inkling 2: layer-visit ids whose last is the final-norm output; an output id cannot reach the layer count).
    /// </summary>
    internal static int[] CanonicalTargetLayers(HfConfig c)
    {
        var ids = TargetLayerIds(c);
        return ids.Length > 0 && c.GetInt("num_target_layers") is { } targetLayers && ids[^1] == targetLayers ? ids : [.. ids.Select(i => i + 1)];
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var d = DflashConfig(c);
        int hidden = c.GetInt("hidden_size") ?? throw new InvalidDataException("dflash: hidden_size is missing.");
        int heads = c.GetInt("num_attention_heads") ?? throw new InvalidDataException("dflash: num_attention_heads is missing.");
        int layers = c.GetInt("num_hidden_layers") ?? throw new InvalidDataException("dflash: num_hidden_layers is missing.");
        int headDim = c.GetInt("head_dim") ?? hidden / heads;
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "hidden_size"] = hidden,
            [a + "layer_count"] = layers,
            [a + "head_count"] = heads,
            [a + "kv_head_count"] = c.GetInt("num_key_value_heads") ?? heads,
            [a + "head_dim"] = headDim,
            [a + "ffn_hidden_size"] = c.GetInt("intermediate_size") ?? throw new InvalidDataException("dflash: intermediate_size is missing."),
            [a + "norm_eps"] = (float)(c.GetDouble("rms_norm_eps") ?? 1e-6),
            [a + "rope.base"] = DecoderHfMapping.RopeBase(c),
            [a + "rope.dims"] = DecoderHfMapping.RopeDim(c, headDim),
            [a + "target_layers"] = CanonicalTargetLayers(c),
            [a + "block_size"] = (int)HfMappingHelpers.NumberOr(d, "block_size", c.GetInt("block_size") ?? 16),
            [a + "causal"] = c.GetBool("is_causal") ?? HfMappingHelpers.OptionalBool(d, "causal") ?? false,
            [a + "mlp.activation"] = c.GetString("hidden_act") is { } act && act.StartsWith("gelu", StringComparison.Ordinal) ? "gelu_tanh" : "silu",
        };
        if ((HfMappingHelpers.OptionalNumber(d, "mask_token_id") ?? c.GetInt("mask_token_id")) is { } mask)
        {
            md[a + "mask_token_id"] = (int)mask;
        }

        if (IsDspark(c))
        {
            md[a + "sample_from_anchor"] = SampleFromAnchor(c);
        }

        // The cos / sin magnitude of the scaled rope (#878): llama.cpp's GGUF always carries it for YaRN (DecoderGgufMapping.AddRopeScaling), whose
        // default 0.1 ln(factor) + 1 transformers applies too; the frequency factors are the rope.freq_factors weight (MapWeights).
        if (DecoderHfMapping.ComputeScaling(c, DecoderHfMapping.RopeDim(c, headDim), DecoderHfMapping.RopeBase(c)) is { } scaling
            && (scaling.AttentionScale != 1f || DecoderHfMapping.IsYarn(c)))
        {
            md[a + "rope.attention_scale"] = scaling.AttentionScale;
        }

        // Sliding layers: layer_types with use_sliding_window, or every layer with dflash_config.use_swa (llama.cpp's converter).
        bool useSwa = HfMappingHelpers.OptionalBool(d, "use_swa") ?? false;
        int window = (int)(HfMappingHelpers.OptionalNumber(d, "swa_window_size") ?? c.GetInt("sliding_window") ?? 0);
        if ((c.GetBool("use_sliding_window") == true || useSwa) && window > 0)
        {
            var types = c.Get("layer_types") is { ValueKind: JsonValueKind.Array } t ? t.EnumerateArray().Select(e => e.GetString() ?? "").ToArray() : [];
            md[a + "sliding_window"] = window;
            md[a + "sliding_layers"] = useSwa ? Enumerable.Repeat(1, layers).ToArray() : HfMappingHelpers.SlidingFlags(types);
        }

        if (HfMappingHelpers.OptionalNumber(d, "conv_kernel_size") is { } kernel && kernel > 0)
        {
            md[a + "conv.kernel_size"] = (int)kernel;
            md[a + "conv.group_size"] = (int)HfMappingHelpers.NumberOr(d, "conv_group_size", 1);
        }

        if (HfMappingHelpers.OptionalNumber(d, "selector_top_k") is { } topK && topK > 0)
        {
            md[a + "selector.top_k"] = (int)topK;
            md[a + "selector.rank"] = (int)HfMappingHelpers.NumberOr(d, "selector_rank", 0);
            if (d is { } cfg && cfg.TryGetProperty("selector_softcap_mode", out var mode) && mode.GetString() == "after_correction")
            {
                md[a + "selector.softcap_after_correction"] = true;
            }
        }

        foreach (var (key, canonical) in s_optionalFloats)
        {
            if ((HfMappingHelpers.OptionalNumber(d, key) ?? c.GetDouble(key)) is { } value && value != 0)
            {
                md[a + canonical] = (float)value;
            }
        }

        if (HfMappingHelpers.OptionalNumber(d, "attention_value_scale") is { } valueScale)
        {
            md[a + "attention.value_scale"] = (float)valueScale;
        }

        HfMappingHelpers.AddContextLength(md, a, c);
        return md;
    }

    // dflash_config (or root) keys whose 0 means "not set".
    private static readonly (string Key, string Canonical)[] s_optionalFloats =
    [
        ("input_embedding_scale", "embedding_scale"),
        ("output_multiplier", "logit_scale"),
        ("final_logit_softcapping", "final_logit_softcap"),
    ];

    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["fc.weight"] = "fc.weight",
        ["hidden_norm.weight"] = "context_norm.weight",
        ["norm.weight"] = "output_norm.weight",
        ["embed_tokens.weight"] = "token_embedding.weight",
        ["lm_head.weight"] = "lm_head.weight",
        ["candidate_selector.predecessor_codebook"] = "selector.predecessor.weight",
        ["candidate_selector.successor_codebook"] = "selector.successor.weight",
        ["candidate_selector.hidden_projection.weight"] = "selector.hidden.weight",
        ["markov_head.markov_w1.weight"] = "markov.w1.weight",
        ["markov_head.markov_w2.weight"] = "markov.w2.weight",
        ["markov_head.markov_w2.bias"] = "markov.w2.bias",
        ["confidence_head.proj.weight"] = "confidence.weight",
        ["confidence_head.proj.bias"] = "confidence.bias",
    };

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["input_layernorm.weight"] = "input_norm.weight",
        ["self_attn.q_proj.weight"] = "attention.q.weight",
        ["self_attn.k_proj.weight"] = "attention.k.weight",
        ["self_attn.v_proj.weight"] = "attention.v.weight",
        ["self_attn.o_proj.weight"] = "attention.o.weight",
        ["self_attn.q_norm.weight"] = "attention.q_norm.weight",
        ["self_attn.k_norm.weight"] = "attention.k_norm.weight",
        ["self_attn.sinks"] = "attention.sinks",
        ["post_attention_layernorm.weight"] = "post_attention_norm.weight",
        ["mlp.gate_proj.weight"] = "mlp.gate.weight",
        ["mlp.up_proj.weight"] = "mlp.up.weight",
        ["mlp.down_proj.weight"] = "mlp.down.weight",
        ["attention_conv.base_kernel"] = "attention.conv.base",
        ["attention_conv.kernel_projection.weight"] = "attention.conv.proj.weight",
        ["mlp_conv.base_kernel"] = "mlp.conv.base",
        ["mlp_conv.kernel_projection.weight"] = "mlp.conv.proj.weight",
    };

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        bool dspark = IsDspark(c);
        foreach (var (name, tensor) in tensors)
        {
            string local = name.StartsWith("model.", StringComparison.Ordinal) ? name["model.".Length..] : name;
            if (dspark && local == "d2t")
            {
                weights["draft_to_target"] = Eagle3HfMapping.AbsoluteTargetIds(tensor.ToWeightInfo());
                continue;
            }

            if (dspark && (local == "t2d" || (local == "lm_head.weight" && !ReducedVocabulary(c))))
            {
                continue;   // the inverse map; a full-vocabulary head is the target's (llama.cpp's converter drops it)
            }

            string? canonical = s_global.GetValueOrDefault(local);
            if (canonical is null && local.StartsWith("layers.", StringComparison.Ordinal))
            {
                int dot = local.IndexOf('.', "layers.".Length);
                if (dot > 0 && s_layer.TryGetValue(local[(dot + 1)..], out var layer))
                {
                    canonical = local[..(dot + 1)] + layer;
                }
            }

            if (canonical is null)
            {
                throw new InvalidDataException($"dflash: unexpected tensor '{name}'.");
            }

            // Norms, sinks and the convolution base kernels are element-wise operands: f32, as llama.cpp's converter writes them.
            var info = tensor.ToWeightInfo();
            weights[canonical] = info.Shape.Rank <= 1 || canonical.EndsWith(".conv.base", StringComparison.Ordinal)
                ? WeightValues.ToF32(info, canonical) : info.As(canonical);
        }

        if (weights.GetValueOrDefault("markov.w1.weight") is { } w1 && weights.GetValueOrDefault("draft_to_target") is { } map)
        {
            weights[DflashDraftHead.MarkovDraftRowsWeight] = DflashDraftHead.MarkovDraftRows(w1, map);
        }

        var ropeDim = DecoderHfMapping.RopeDim(c, c.GetInt("head_dim") ?? c.GetInt("hidden_size")!.Value / c.GetInt("num_attention_heads")!.Value);
        if (DecoderHfMapping.ComputeScaling(c, ropeDim, DecoderHfMapping.RopeBase(c)) is { } scaling)
        {
            weights["rope.freq_factors"] = HfMappingHelpers.F32Weight("rope.freq_factors", scaling.Factors);
        }

        return weights;
    }
}
