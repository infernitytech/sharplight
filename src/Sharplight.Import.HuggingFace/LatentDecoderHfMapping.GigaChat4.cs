using System.Text.Json;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// GigaChat4 (HF <c>gigachat4</c>, ai-sage's remote code): Qwen3-Next-style Gated DeltaNet layers (fused <c>in_proj_qkvz</c> / <c>in_proj_ba</c>,
/// value heads grouped by key head, output norm gated by sigmoid and scaled by <c>linear_sigmoid_gate_scale</c>) and, at
/// <c>full_attention_layers</c>, DeepSeek multi-head latent attention with a sigmoid output gate (<c>gated_attention</c>), the alpha scaling of
/// the compressed query / latent (<c>use_mla_scaling_factor</c>: sqrt(hidden / rank)) and a DSA indexer whose key norm is an RMS norm. Every
/// norm is a <c>GatedNorm</c> (RMS norm times <c>layernorm_gating_weight</c> · sigmoid of a rank-16 projection), the layers have sandwich norms
/// (<c>layernorm_type</c> <c>pre_post</c>), every MLP the clamped SwiGLU (<c>swiglu_limit</c>), the routing is DeepSeek-V3's, and the logits are
/// soft-capped. The multi-token-prediction layer (after <c>num_hidden_layers</c>, <c>nextn_is_linear</c> false) maps below <c>mtp.layers.0.</c> as the
/// NextN draft head: a latent-attention layer with a dense MLP, its <c>enorm</c> / <c>hnorm</c> / <c>shared_head.norm</c> gated like every other norm;
/// its indexer is dropped (<c>nextn_is_sparse</c> false: the draft attends densely), and its embedding / LM head copies equal the trunk's (checked
/// on ai-sage/GigaChat4-37B-A4B), which the head uses instead.
/// </summary>
internal sealed partial class LatentDecoderHfMapping
{
    private static bool IsGigaChat4(HfConfig c) => c.ModelType == "gigachat4";

    /// <summary>
    /// Whether layer <paramref name="layer"/> of a GigaChat4 config is a Gated DeltaNet layer (a trunk layer not in <c>full_attention_layers</c>;
    /// the imported multi-token-prediction layer has latent attention).
    /// </summary>
    private static bool IsGigaChat4DeltaLayer(HfConfig c, int layer)
        => layer < c.Int("num_hidden_layers") && !GigaChat4Layers(c, "full_attention_layers").Contains(layer);

    /// <summary>Whether the multi-token-prediction layer is imported as the draft head: a latent-attention one (not <c>nextn_is_linear</c>).</summary>
    private static bool GigaChat4ImportsNextn(HfConfig c) => c.GetBool("nextn_is_linear") != true;

    private static int[] GigaChat4Layers(HfConfig c, string key)
        => c.Get(key) is { ValueKind: JsonValueKind.Array } v ? [.. v.EnumerateArray().Select(e => e.GetInt32())] : [];

    private static IEnumerable<string> ValidateGigaChat4(HfConfig c)
    {
        if (c.GetString("norm_type") is { } norm && norm is not ("GatedNorm" or "LlamaRMSNorm"))
        {
            yield return $"gigachat4: norm_type '{norm}' is not supported (GatedNorm, LlamaRMSNorm).";
        }

        if (c.GetString("layernorm_type") is { } layout && layout is not ("pre" or "pre_post"))
        {
            yield return $"gigachat4: layernorm_type '{layout}' is not supported (pre, pre_post).";
        }

        if (c.GetString("linear_gating_type") is { } gating && gating is not ("gated_rmsnorm" or "gated_rmsnorm_sigmoid"))
        {
            yield return $"gigachat4: linear_gating_type '{gating}' is not supported (gated_rmsnorm, gated_rmsnorm_sigmoid).";
        }

        if (c.GetBool("use_shared_expert_sigmoid") == true)
        {
            yield return "gigachat4: use_shared_expert_sigmoid is not supported.";
        }

        if (c.GetBool("indexer_rotate_activation_enabled") == true)
        {
            yield return "gigachat4: indexer_rotate_activation_enabled is not supported.";
        }

        if (c.GetString("indexer_norm_type") is { } indexerNorm && indexerNorm != "LlamaRMSNorm")
        {
            yield return $"gigachat4: indexer_norm_type '{indexerNorm}' is not supported (LlamaRMSNorm).";
        }

        if (GigaChat4Layers(c, "dense_attention_layers").Length != 0 && c.GetInt("index_topk") is not null)
        {
            // The engine's indexed layers without an indexer reuse the previous selection; these would have to attend densely.
            yield return "gigachat4: dense_attention_layers next to indexed layers are not supported.";
        }
    }

    private static void AddGigaChat4HyperParameters(Dictionary<string, object> md, string a, HfConfig c)
    {
        int layers = c.Int("num_hidden_layers");
        int hidden = c.Int("hidden_size");
        if ((c.GetString("norm_type") ?? "LlamaRMSNorm") == "GatedNorm")
        {
            md[a + "norm.gate_scale"] = (float)(c.GetDouble("layernorm_gating_weight") ?? 2.0);
        }

        if (c.GetBool("use_mla_scaling_factor") == true)
        {
            if (c.GetInt("q_lora_rank") is { } queryRank and > 0)
            {
                md[a + "attention.q_latent_scale"] = (float)Math.Sqrt((double)hidden / queryRank);
            }

            md[a + "attention.latent_scale"] = (float)Math.Sqrt((double)hidden / c.Int("kv_lora_rank"));
        }

        md[a + "linear_attention.key_head_count"] = c.Int("linear_num_key_heads");
        md[a + "linear_attention.key_head_dim"] = c.Int("linear_key_head_dim");
        md[a + "linear_attention.value_head_count"] = c.Int("linear_num_value_heads");
        md[a + "linear_attention.value_head_dim"] = c.Int("linear_value_head_dim");
        md[a + "linear_attention.conv_kernel"] = c.GetInt("linear_conv_kernel_dim") ?? 4;
        md[a + "linear_attention.grouped_value_heads"] = true;   // repeat_interleave of the q/k heads
        md[a + "linear_attention.l2_eps"] = 1e-6f;
        if ((c.GetString("linear_gating_type") ?? "gated_rmsnorm") == "gated_rmsnorm_sigmoid")
        {
            md[a + "linear_attention.gate_activation"] = "sigmoid";
            md[a + "linear_attention.output_scale"] = (float)(c.GetDouble("linear_sigmoid_gate_scale") ?? 1.0);
        }

        if (c.GetDouble("swiglu_limit") is { } limit and > 0)
        {
            // min(gate, limit) before the SiLU, up clamped to ±limit, in the dense MLPs, the shared and the routed experts alike.
            md[a + "mlp.swiglu_clamp"] = Enumerable.Repeat((float)limit, layers).ToArray();
            md[a + "mlp.swiglu_clamp_input"] = true;
            md[a + "moe.swiglu_clamp"] = Enumerable.Repeat((float)limit, layers).ToArray();
            md[a + "moe.swiglu_clamp_input"] = true;
            md[a + "mtp.mlp.swiglu_clamp"] = (float)limit;   // the draft layer's dense MLP
        }

        if (c.GetDouble("final_logit_softcapping") is { } cap and > 0)
        {
            md[a + "final_logit_softcap"] = (float)cap;
        }

        if (c.GetInt("index_topk") is { } budget)
        {
            md[a + "attention.indexer.token_budget"] = budget;
            md[a + "attention.indexer.rope_style"] = "neox";   // non-interleaved, on the first rope dimensions, regardless of rope_interleave
        }
    }

    /// <summary>GatedNorm module names (HF) → canonical norm base names, per layer.</summary>
    private static readonly Dictionary<string, string> s_gigaChat4Norms = new(StringComparer.Ordinal)
    {
        ["input_layernorm"] = "input_norm",
        ["post_attention_layernorm"] = "post_attention_norm",
        ["post_self_attn_layernorm"] = "attention.out_norm",
        ["post_feedforward_layernorm"] = "mlp.out_norm",
        ["self_attn.q_a_layernorm"] = "attention.q_down_norm",
        ["self_attn.kv_a_layernorm"] = "attention.kv_down_norm",
        // The NextN norms of the multi-token-prediction layer (their weights map through HfNextnTensors, their gates here).
        ["enorm"] = "embedding_norm",
        ["hnorm"] = "hidden_norm",
        ["shared_head.norm"] = "output_norm",
    };

    /// <summary>The canonical name of a GatedNorm tensor below <paramref name="module"/> → <paramref name="canonicalBase"/>, or null.</summary>
    private static string? GigaChat4NormTensor(string suffix, string module, string canonicalBase)
    {
        if (!suffix.StartsWith(module + ".", StringComparison.Ordinal))
        {
            return null;
        }

        return suffix[(module.Length + 1)..] switch
        {
            "weight" => canonicalBase + ".weight",
            "gate_up_projection.weight" => canonicalBase + ".gate_up.weight",
            "gate_down_projection.weight" => canonicalBase + ".gate_down.weight",
            _ => null,
        };
    }

    /// <summary>The final norm (<c>model.norm.*</c>) with its gate; false for other names.</summary>
    private static bool TryMapGigaChat4Global(string name, WeightInfo w, HfWeightCollector collector)
    {
        if (GigaChat4NormTensor(name, "model.norm", "output_norm") is not { } canonical)
        {
            return false;
        }

        collector.Add(WeightTransforms.Plain(w, canonical));
        return true;
    }

    /// <summary>
    /// Maps one GigaChat4 tensor of trunk layer <paramref name="layer"/> that differs from DeepSeek's (gated norms, the attention output gate, the
    /// Gated DeltaNet layers); false for the tensors <see cref="TryMapLayer"/> and the indexer mapping know.
    /// </summary>
    private static bool TryMapGigaChat4Layer(HfConfig c, int layer, string prefix, string suffix, WeightInfo w, HfWeightCollector collector)
    {
        foreach (var (module, canonicalBase) in s_gigaChat4Norms)
        {
            if (GigaChat4NormTensor(suffix, module, canonicalBase) is { } norm)
            {
                collector.Add(WeightTransforms.Plain(w, prefix + norm));
                return true;
            }
        }

        if (!IsGigaChat4DeltaLayer(c, layer))
        {
            if (suffix != "self_attn.gate_proj.weight")
            {
                return false;
            }

            collector.Add(WeightTransforms.Plain(w, prefix + "attention.gate.weight"));   // sigmoid gate per value channel
            return true;
        }

        int keyHeads = c.Int("linear_num_key_heads");
        long keyDim = c.Int("linear_key_head_dim");
        int perKey = c.Int("linear_num_value_heads") / keyHeads;
        long valueGroup = (long)perKey * c.Int("linear_value_head_dim");
        switch (suffix)
        {
            case "self_attn.in_proj_qkvz.weight":
            {
                // Rows per key head [q (dk), k (dk), v (r·dv), z (r·dv)] → qkv [all q | all k | all v] and z, value heads in grouped order.
                long stride = (2 * keyDim) + (2 * valueGroup);
                var heads = Enumerable.Range(0, keyHeads).Select(h => h * stride).ToArray();
                var qkv = heads.Select(s => (s, keyDim)).Concat(heads.Select(s => (s + keyDim, keyDim))).Concat(heads.Select(s => (s + (2 * keyDim), valueGroup)));
                collector.Add(w.GatherRows(prefix + "linear_attention.qkv.weight", qkv));
                collector.Add(w.GatherRows(prefix + "linear_attention.z.weight", heads.Select(s => (s + (2 * keyDim) + valueGroup, valueGroup))));
                return true;
            }
            case "self_attn.in_proj_ba.weight":
            {
                // Rows per key head [b (r), a (r)].
                var heads = Enumerable.Range(0, keyHeads).Select(h => (long)h * 2 * perKey).ToArray();
                collector.Add(w.GatherRows(prefix + "linear_attention.beta.weight", heads.Select(s => (s, (long)perKey))));
                collector.Add(w.GatherRows(prefix + "linear_attention.alpha.weight", heads.Select(s => (s + perKey, (long)perKey))));
                return true;
            }
            case "self_attn.conv1d.weight":
                collector.Add(WeightValues.ToF32(w, prefix + "linear_attention.conv1d.weight", new Shape(w.Shape[0].Fixed, w.Shape[-1].Fixed)));
                return true;
            case "self_attn.A_log":
                collector.Add(WeightValues.ToF32(w, prefix + "linear_attention.a", new Shape(w.Shape.Elements()), static v => -MathF.Exp(v)));
                return true;
            case "self_attn.dt_bias":
                collector.Add(WeightValues.ToF32(w, prefix + "linear_attention.dt_bias", new Shape(w.Shape.Elements())));
                return true;
            case "self_attn.norm.weight":
                collector.Add(WeightTransforms.Plain(w, prefix + "linear_attention.norm.weight"));
                return true;
            case "self_attn.out_proj.weight":
                collector.Add(WeightTransforms.Plain(w, prefix + "linear_attention.out.weight"));
                return true;
            default:
                return false;
        }
    }
}
