using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp <c>dflash</c> drafters → canonical <c>dflash</c> (vocabulary on <c>DflashDraftHead</c>): block drafters that write the fused
/// features of several target layers (<c>target_layers</c>, the inputs of those layers) into their own KV cache and denoise a block of mask
/// tokens after the pending token in one bidirectional pass. Plain DFlash and DFlash2 (a short per-row convolution around attention and MLP,
/// <c>conv_kernel_size</c> / <c>conv_group_size</c>, and a candidate-lattice selector, <c>selector_rank</c> / <c>selector_top_k</c>) are mapped,
/// and DSpark drafters on the plain backbone (a Markov head over the block, <c>markov_w1</c> / <c>markov_w2</c>, optionally gated by
/// <c>joint_proj</c> with the target-feature mix <c>markov_ctx_mix</c>; per-layer context K / V from <c>ctx_mix</c>; per-position mask embeddings
/// <c>mask_embd</c>; Inkling 2's DSpark, #512), with or without <c>sample_from_anchor</c> (missing: true, as llama.cpp), a confidence head
/// (<c>conf_proj</c>) and a reduced draft vocabulary (<c>d2t</c>; #558). Mistral Large 4's DSpark backbone (<c>attention.kv_lora_rank</c>, #740:
/// dense stages with multi-head latent attention, <c>attn_kv_a_mqa</c> / <c>attn_kv_a_norm</c> / <c>attn_k_b</c> / <c>attn_v_b</c>, interleaved rope
/// with YaRN, one sliding window that llama.cpp widens by one for the block's anchor) is mapped too, and so is DSpark's DeepSeek-V4 / V4.1
/// backbone (<c>hyper_connection.count</c>, #813, llama.cpp <c>graph_dsv4</c> / <c>graph_dsv41</c>: hyper-connection streams, DeepSeek-V4
/// attention at compression ratio 0 with one K = V row per position, routed experts with a shared expert and clamped SwiGLU; V4.1's
/// <c>hyper_connection.single_pass</c> streams and a window widened by one, V4's learned final collapse <c>output_hc_*</c> and per-head query
/// norm). The LiLiCorr correction head is rejected by <see cref="Validate"/>.
/// The mask token is the tokenizer's <c>tokenizer.ggml.mask_token_id</c>; drafters without an LM head or token embedding use the target's.
/// </summary>
internal sealed class DflashGgufMapping : IGgufArchitectureMapping
{
    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["dflash"];

    /// <inheritdoc/>
    public string Architecture => "dflash";

    /// <inheritdoc/>
    public bool IsDraftModel => true;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        if (g.All.ContainsKey("lilicorr.candidate_topk") || g.Tensor("lilicorr.out_head.weight") is not null)
        {
            yield return "The LiLiCorr correction head of this DFlash drafter is not supported (only plain DFlash and DFlash2 drafters run).";
        }

        if (IsHyperConnected(g))
        {
            foreach (var problem in ValidateHyperConnected(g))
            {
                yield return problem;
            }
        }

        bool latent = IsLatent(g);
        if (latent)
        {
            // llama.cpp load_hparams_mistral_large4: a sliding window, keys = latent + the shared rotary key.
            if (g.Int("attention.sliding_window", 0) <= 0)
            {
                yield return "The Mistral Large 4 DSpark drafter has no sliding window.";
            }

            if (g.Int("attention.key_length", 0) != g.Int("attention.kv_lora_rank") + g.Int("rope.dimension_count", 0))
            {
                yield return "The Mistral Large 4 DSpark drafter's key_length is not kv_lora_rank + the rope dimensions.";
            }

            if (!g.Has("attention.key_length_mla") || !g.Has("attention.value_length_mla"))
            {
                yield return "The Mistral Large 4 DSpark drafter names no key_length_mla / value_length_mla.";
            }

            if (g.Tensor("markov_w1.weight") is null || g.Tensor("mask_embd.weight") is null)
            {
                yield return "Latent-attention DFlash drafters need a DSpark Markov head and mask embeddings (Mistral Large 4's form).";
            }
        }

        if (g.Tensor("markov_w1.weight") is not null)
        {
            // ggml order: markov_w1 {rank, vocab}, conf_proj {hidden + rank, 1}.
            if (g.Tensor("conf_proj.weight") is { } conf && conf.Ne.Aggregate(1L, (x, y) => x * y) != g.Int("embedding_length") + g.Tensor("markov_w1.weight")!.Ne[0])
            {
                yield return "The DSpark confidence head does not read [hidden, Markov rank].";
            }
        }
        else if (g.Tensor("blk.0.ctx_mix.weight") is not null)
        {
            yield return "DFlash drafters with per-layer context K / V (ctx_mix) but no DSpark Markov head are not supported.";
        }

        if (g.Raw("target_layers") is not Array)
        {
            yield return "The DFlash drafter names no target_layers.";
        }

        if (g.All.GetValueOrDefault("tokenizer.ggml.mask_token_id") is null)
        {
            yield return "The DFlash drafter's tokenizer has no mask token (tokenizer.ggml.mask_token_id).";
        }

        if (g.Int("selector_top_k", 0) > 0 && g.Tensor("d2t") is not null)
        {
            yield return "A DFlash2 selector over a reduced draft vocabulary (d2t) is not supported.";
        }

        if (IsHyperConnected(g))
        {
            // checked above
        }
        else if (latent ? g.Tensor("blk.0.attn_kv_a_mqa.weight") is null || g.Tensor("blk.0.attn_k_b.weight") is null : g.Tensor("blk.0.attn_v.weight") is null)
        {
            yield return latent ? "The latent-attention DFlash drafter has no attn_kv_a_mqa / attn_k_b (unsplit attn_kv_b is not supported)."
                : "DFlash drafters whose values share the key projection (no attn_v) are not supported.";
        }

        if (g.Raw("hidden_activation") is string act && act is not ("silu" or "gelu" or "gelu_pytorch_tanh"))
        {
            yield return $"DFlash hidden activation '{act}' is not supported.";
        }
    }

    // llama.cpp load_hparams_dsv4 / load_tensors_layers_dsv4: sqrt-softplus routing, only uncompressed (ratio 0) attention, four streams.
    private static IEnumerable<string> ValidateHyperConnected(GgufMetadataView g)
    {
        int layers = g.Int("block_count");
        if (g.Int("expert_gating_func", 0) != GatingSqrtSoftplus)
        {
            yield return "The DeepSeek-V4 DSpark drafter's experts are not routed by sqrt-softplus (expert_gating_func 4).";
        }

        if (g.Has("attention.compress_ratios") && GgufMappingHelpers.PerLayer(g, "attention.compress_ratios", layers).Any(r => r != 0))
        {
            yield return "DeepSeek-V4 DSpark stages with compressed attention (compress_ratios ≠ 0) are not supported.";
        }

        if (g.Int("attention.sliding_window", 0) <= 0 || g.Int("attention.output_group_count", 0) <= 0)
        {
            yield return "The DeepSeek-V4 DSpark drafter names no sliding_window / output_group_count.";
        }

        if (g.Int("hyper_connection.count") != 4)
        {
            yield return "DeepSeek-V4 DSpark stages need four hyper-connection streams (llama.cpp asserts hc_mult 4).";
        }

        if (g.Tensor("markov_w1.weight") is null || g.Tensor("joint_proj.weight") is not null)
        {
            yield return "The DeepSeek-V4 DSpark drafter needs the plain DSpark Markov head (markov_w1 / markov_w2, no joint_proj).";
        }

        foreach (var tensor in s_hyperConnectedRequired)
        {
            if (g.Tensor("blk.0." + tensor) is null)
            {
                yield return $"The DeepSeek-V4 DSpark drafter has no blk.0.{tensor}.";
            }
        }

        if (!g.Bool("hyper_connection.single_pass", false) && g.Tensor("output_hc_fn.weight") is null)
        {
            yield return "The DeepSeek-V4 DSpark drafter has no output_hc_fn (the final stream collapse).";
        }
    }

    private const int GatingSqrtSoftplus = 4;

    private static readonly string[] s_hyperConnectedRequired =
    [
        "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv.weight", "attn_kv_a_norm.weight", "attn_sinks.weight",
        "attn_output_a.weight", "attn_output_b.weight", "hc_attn_fn.weight", "hc_ffn_fn.weight", "ffn_gate_inp.weight", "ffn_gate_exps.weight",
        "ffn_up_exps.weight", "ffn_down_exps.weight",
    ];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        int hidden = g.Int("embedding_length");
        int heads = g.Int("attention.head_count");
        int layers = g.Int("block_count");
        int headDim = g.Int("attention.key_length", hidden / heads);
        int window = g.Int("attention.sliding_window", 0);
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "hidden_size"] = hidden,
            [a + "layer_count"] = layers,
            [a + "head_count"] = heads,
            [a + "kv_head_count"] = g.Int("attention.head_count_kv", heads),
            [a + "head_dim"] = headDim,
            [a + "ffn_hidden_size"] = g.Int("feed_forward_length"),
            [a + "norm_eps"] = g.Float("attention.layer_norm_rms_epsilon"),
            [a + "rope.base"] = g.Float("rope.freq_base", GgufMappingHelpers.DefaultRopeBase),
            [a + "rope.dims"] = g.Int("rope.dimension_count", headDim),
            [a + "target_layers"] = ((Array)(g.Raw("target_layers") ?? throw new InvalidDataException("dflash: target_layers is missing.")))
                .Cast<object>().Select(Convert.ToInt32).ToArray(),
            [a + "block_size"] = g.Int("block_size", 16),
            [a + "causal"] = g.Bool("attention.causal", false),
            [a + "mlp.activation"] = g.Raw("hidden_activation") is string act && act.StartsWith("gelu", StringComparison.Ordinal) ? "gelu_tanh" : "silu",
        };
        if (g.All.GetValueOrDefault("tokenizer.ggml.mask_token_id") is { } mask)
        {
            md[a + "mask_token_id"] = Convert.ToInt32(mask);
        }

        if (g.Tensor("markov_w1.weight") is not null)
        {
            // llama.cpp: a DSpark file without the key samples from the anchor.
            md[a + "sample_from_anchor"] = g.Bool("sample_from_anchor", true);
        }

        if (IsLatent(g))
        {
            // Mistral Large 4's DSpark stages: multi-head latent attention (one cache row of latent + rotary key per position), interleaved rope.
            md[a + "mla.kv_rank"] = g.Int("attention.kv_lora_rank");
            md[a + "mla.key_dim"] = g.Int("attention.key_length_mla");
            md[a + "mla.value_dim"] = g.Int("attention.value_length_mla");
            md[a + "rope.style"] = "gptj";
            // llama.cpp load_hparams_mistral_large4: n_swa + 1, so the block's anchor (whose mask row the block shares) sees window_size positions back.
            window += 1;
        }

        if (IsHyperConnected(g))
        {
            AddHyperConnected(md, a, g, layers);
            // llama.cpp load_hparams_dsv4: V4.1 widens the window by one (block-uniform mask of the anchor), V4 keeps n_swa (standard per-row
            // windows: DflashDraftHead.RowWindow).
            if (g.Bool("hyper_connection.single_pass", false))
            {
                window += 1;
            }
        }

        if (window > 0)
        {
            // llama.cpp: sliding_window_pattern[il] = true for sliding layers (every layer when the file has no pattern).
            md[a + "sliding_window"] = window;
            md[a + "sliding_layers"] = g.Raw("attention.sliding_window_pattern") is Array pattern && pattern.Length == layers
                ? Enumerable.Range(0, layers).Select(i => Convert.ToBoolean(pattern.GetValue(i)) ? 1 : 0).ToArray()
                : Enumerable.Repeat(1, layers).ToArray();
        }

        if (g.Int("conv_kernel_size", 0) is > 0 and var kernel && g.Tensor("blk.0.attn_conv_proj.weight") is not null)
        {
            md[a + "conv.kernel_size"] = kernel;
            md[a + "conv.group_size"] = g.Int("conv_group_size");
        }

        if (g.Int("selector_top_k", 0) is > 0 and var topK)
        {
            md[a + "selector.top_k"] = topK;
            md[a + "selector.rank"] = g.Int("selector_rank");
            if (g.Bool("selector_softcap_after_correction", false))
            {
                md[a + "selector.softcap_after_correction"] = true;
            }
        }

        foreach (var (key, canonical) in s_optionalFloats)
        {
            if (g.Float(key, 0f) is var value && value != 0f)
            {
                md[a + canonical] = value;
            }
        }

        if (!IsHyperConnected(g))
        {
            // DeepSeek-V4 DSpark stages rotate at the plain base (llama.cpp drops the file's YaRN for them).
            DecoderGgufMapping.AddRopeScaling(md, a, g);
        }

        GgufMappingHelpers.AddContextLength(md, a, g);
        return md;
    }

    /// <summary>DSpark's DeepSeek-V4 / V4.1 backbone (llama.cpp <c>BACKBONE_DSV4</c>): hyper-connection streams.</summary>
    private static bool IsHyperConnected(GgufMetadataView g) => g.Int("hyper_connection.count", 0) > 0;

    // The DeepSeek-V4 stage keys (as DeepSeek4GgufMapping's): one K = V head, interleaved rope on the head's tail, grouped output, MoE.
    private static void AddHyperConnected(Dictionary<string, object> md, string a, GgufMetadataView g, int layers)
    {
        bool singlePass = g.Bool("hyper_connection.single_pass", false);
        md[a + "kv_head_count"] = 1;
        md[a + "rope.style"] = "gptj";
        md[a + "attention.output_groups"] = g.Int("attention.output_group_count");
        md[a + "attention.query_norm"] = !singlePass;
        md[a + "hyper_connections.streams"] = g.Int("hyper_connection.count");
        md[a + "hyper_connections.eps"] = g.Float("hyper_connection.epsilon", 1e-6f);
        md[a + "hyper_connections.magnitude"] = 2f;
        md[a + "hyper_connections.post_offset"] = 0f;
        md[a + "hyper_connections.sinkhorn_iterations"] = g.Int("hyper_connection.sinkhorn_iterations", 20);
        md[a + "hyper_connections.lagged_collapse"] = singlePass;
        md[a + "moe.expert_count"] = g.Int("expert_count");
        md[a + "moe.expert_used_count"] = g.Int("expert_used_count");
        md[a + "moe.router_activation"] = "sqrt_softplus";
        md[a + "moe.normalize_weights"] = g.Bool("expert_weights_norm", false) && g.Int("expert_used_count") > 1;
        md[a + "moe.weights_scale"] = g.Float("expert_weights_scale", 1f);
        if (g.Has("swiglu_clamp_exp"))
        {
            md[a + "moe.swiglu_clamp"] = GgufMappingHelpers.PerLayerFloat(g, "swiglu_clamp_exp", layers);
            md[a + "mlp.swiglu_clamp"] = GgufMappingHelpers.PerLayerFloat(g, g.Has("swiglu_clamp_shexp") ? "swiglu_clamp_shexp" : "swiglu_clamp_exp", layers);
            md[a + "moe.swiglu_clamp_input"] = true;
        }
    }

    /// <summary>Mistral Large 4's DSpark backbone: latent-attention stages (llama.cpp <c>BACKBONE_MISTRAL_LARGE4</c>).</summary>
    private static bool IsLatent(GgufMetadataView g) => !g.Has("hyper_connection.count") && g.Int("attention.kv_lora_rank", 0) > 0;

    // llama.cpp keys whose 0 means "not set".
    private static readonly (string Key, string Canonical)[] s_optionalFloats =
    [
        ("embedding_scale", "embedding_scale"),
        ("attention.scale", "attention.scale"),
        ("attention.value_scale", "attention.value_scale"),
        ("logit_scale", "logit_scale"),
        ("final_logit_softcapping", "final_logit_softcap"),
    ];

    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["token_embd.weight"] = "token_embedding.weight",
        ["token_embd_norm.weight"] = "embedding_norm.weight",
        ["output_norm.weight"] = "output_norm.weight",
        ["output.weight"] = "lm_head.weight",
        ["rope_freqs.weight"] = "rope.freq_factors",
        ["fc.weight"] = "fc.weight",
        ["enc.output_norm.weight"] = "context_norm.weight",
        ["d2t"] = "draft_to_target",
        ["selector_predecessor.weight"] = "selector.predecessor.weight",
        ["selector_successor.weight"] = "selector.successor.weight",
        ["selector_hidden.weight"] = "selector.hidden.weight",
        ["markov_w1.weight"] = "markov.w1.weight",
        ["markov_w2.weight"] = "markov.w2.weight",
        ["markov_w2.bias"] = "markov.w2.bias",
        ["joint_proj.weight"] = "markov.joint.weight",
        ["joint_proj.bias"] = "markov.joint.bias",
        ["markov_ctx_mix.weight"] = "markov.context_mix",
        ["markov_ctx_norm.weight"] = "markov.context_norm.weight",
        ["mask_embd.weight"] = "mask_embedding.weight",
        ["conf_proj.weight"] = "confidence.weight",
        ["conf_proj.bias"] = "confidence.bias",
        ["output_hc_fn.weight"] = "output_hc.fn.weight",
        ["output_hc_base.weight"] = "output_hc.base",
        ["output_hc_scale.weight"] = "output_hc.scale",
    };

    // DeepSeek-V4 stage tensors (DeepSeek4GgufMapping's names); attn_kv_a_norm is the K = V norm there, not the latent's.
    private static readonly Dictionary<string, string> s_hyperConnectedLayer = new(StringComparer.Ordinal)
    {
        ["attn_q_a.weight"] = "attention.q_down.weight",
        ["attn_q_a_norm.weight"] = "attention.q_down_norm.weight",
        ["attn_q_b.weight"] = "attention.q_up.weight",
        ["attn_kv.weight"] = "attention.kv.weight",
        ["attn_kv_a_norm.weight"] = "attention.kv_norm.weight",
        ["attn_output_a.weight"] = "attention.o_group.weight",
        ["attn_output_b.weight"] = "attention.o.weight",
        ["hc_attn_fn.weight"] = "attention_hc.fn.weight",
        ["hc_attn_base.weight"] = "attention_hc.base",
        ["hc_attn_scale.weight"] = "attention_hc.scale",
        ["hc_ffn_fn.weight"] = "mlp_hc.fn.weight",
        ["hc_ffn_base.weight"] = "mlp_hc.base",
        ["hc_ffn_scale.weight"] = "mlp_hc.scale",
        ["ffn_gate_inp.weight"] = "mlp.router.weight",
        ["exp_probs_b.bias"] = "mlp.router_bias",
        ["ffn_gate_exps.weight"] = "mlp.experts.gate.weight",
        ["ffn_up_exps.weight"] = "mlp.experts.up.weight",
        ["ffn_down_exps.weight"] = "mlp.experts.down.weight",
        ["ffn_gate_shexp.weight"] = "mlp.shared.gate.weight",
        ["ffn_up_shexp.weight"] = "mlp.shared.up.weight",
        ["ffn_down_shexp.weight"] = "mlp.shared.down.weight",
    };

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["attn_norm.weight"] = "input_norm.weight",
        ["attn_q.weight"] = "attention.q.weight",
        ["attn_k.weight"] = "attention.k.weight",
        ["attn_v.weight"] = "attention.v.weight",
        ["attn_output.weight"] = "attention.o.weight",
        ["attn_kv_a_mqa.weight"] = "attention.kv_down.weight",
        ["attn_kv_a_norm.weight"] = "attention.kv_down_norm.weight",
        ["attn_k_b.weight"] = "attention.k_up.weight",
        ["attn_v_b.weight"] = "attention.v_up.weight",
        ["attn_q_norm.weight"] = "attention.q_norm.weight",
        ["attn_k_norm.weight"] = "attention.k_norm.weight",
        ["attn_sinks.weight"] = "attention.sinks",
        ["post_attention_norm.weight"] = "attention.post_norm.weight",
        ["ffn_norm.weight"] = "post_attention_norm.weight",
        ["ffn_gate.weight"] = "mlp.gate.weight",
        ["ffn_up.weight"] = "mlp.up.weight",
        ["ffn_down.weight"] = "mlp.down.weight",
        ["post_ffw_norm.weight"] = "mlp.post_norm.weight",
        ["layer_output_scale.weight"] = "output_scale",
        ["attn_conv_base"] = "attention.conv.base",
        ["attn_conv_proj.weight"] = "attention.conv.proj.weight",
        ["ffn_conv_base"] = "mlp.conv.base",
        ["ffn_conv_proj.weight"] = "mlp.conv.proj.weight",
        ["ctx_mix.weight"] = "context.mix",
        ["ctx_norm.weight"] = "context.norm.weight",
        ["attn_k_ctx.weight"] = "attention.context_k.weight",
        ["attn_v_ctx.weight"] = "attention.context_v.weight",
        ["attn_k_ctx_norm.weight"] = "attention.context_k_norm.weight",
    };

    /// <inheritdoc/>
    public string? MapWeightName(string name, GgufMetadataView g)
    {
        if (s_global.TryGetValue(name, out var global))
        {
            return global;
        }

        var m = GgufTensorNames.Block().Match(name);
        if (!m.Success)
        {
            return null;
        }

        string tensor = m.Groups[2].Value;
        return (IsHyperConnected(g) && s_hyperConnectedLayer.TryGetValue(tensor, out var stage)) || s_layer.TryGetValue(tensor, out stage)
            ? $"layers.{m.Groups[1].Value}.{stage}" : null;
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
    {
        if (!weight.Name.EndsWith(".attention.o_group.weight", StringComparison.Ordinal) || weight.Shape.Rank != 2)
        {
            return weight;
        }

        // [G·R, H·D/G] → [G, R, H·D/G]: one "expert" per output group (as DeepSeek4GgufMapping).
        int groups = g.Int("attention.output_group_count");
        return weight.As(weight.Name, new Shape(groups, weight.Shape[0].Fixed / groups, weight.Shape[1].Fixed));
    }

    /// <inheritdoc/>
    public IEnumerable<WeightInfo> SyntheticWeights(GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        // DeepSeek-V4 DSpark stages rotate at the plain base: the file's YaRN keys give no factors (they would be an unread weight).
        foreach (var w in IsHyperConnected(g) ? [] : DecoderGgufMapping.RopeFrequencyFactors(g, weights))
        {
            yield return w;
        }

        // A DSpark Markov head over a reduced vocabulary chains its drafts through w1 at their target tokens.
        if (weights.GetValueOrDefault("markov.w1.weight") is { } w1 && weights.GetValueOrDefault("draft_to_target") is { } map)
        {
            yield return DflashDraftHead.MarkovDraftRows(w1, map);
        }
    }
}
