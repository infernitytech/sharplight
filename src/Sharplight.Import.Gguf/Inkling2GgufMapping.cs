using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp <c>inkling2</c> (Thinking Machines Inkling-2-Small) and <c>inkling2_loop</c> (Inkling 2 Mini) → canonical
/// <c>block_residual_decoder</c> (documented on <c>BlockResidualDecoderAdapter</c>), the same vocabulary as the Hugging Face mapping
/// (<c>Inkling2HfMapping</c>): block attention residuals (<c>attn_res_query</c> [1 or 3, H], <c>ffn_res_query</c>, <c>output_res_query</c>),
/// rope-less attention with per-token sinks (<c>attn_sink_proj</c>), an output gate (<c>attn_gate</c>), L2 clips (<c>attn_q_clip</c>,
/// <c>attention.qk_clip</c>, <c>attn_rel_clip</c>), the relative position bias (<c>attn_rel</c>, <c>attn_rel_bias</c>), the log-floor scaling
/// of the full layers, short convolutions (<c>attn_{k,v}_conv</c>, per-token taps <c>attn_{k,v}_conv_proj</c> on the full layers,
/// <c>attn_post_conv</c>, <c>ffn_post_conv</c>), sigmoid-routed fused gate/up experts with the soft-capped SwiGLU (<c>activation.situ_*</c>),
/// the final logit soft cap and the padded vocabulary (<c>vocab_size_unpadded</c>); for <c>inkling2_loop</c> also the loop
/// (<c>loop.start</c>, <c>loop.end</c>, <c>loop.count</c>) with its per-layer message queries (<c>loop_msg_query</c> [4, H]: query, key, value,
/// MLP) and message gates (<c>loop_{q,k,v,ffn}_ctrl_{down,gain,forget}</c>).
/// </summary>
/// <remarks>
/// The unsloth/Inkling-2-Small-GGUF files come from unsloth's converter: the same tensors under other hyper-parameter names
/// (<c>qk_clip_threshold</c>, <c>rel_clip_threshold</c>, <c>mlp_gate_softcap</c>, <c>mlp_up_softcap</c>, <c>log_scaling_n_floor</c>,
/// <c>unpadded_vocab_size</c>, <c>shortconv_kernel</c>, scalar head counts), read as fallbacks. NVFP4 tensors with a <c>.scale</c> multiplier per tensor or per expert (the unsloth NVFP4 files) arrive as <see cref="DataType.NVFP4_GS"/>
/// weights (GgufNvfp4Scales). The tap projections are stored like the checkpoint's (rows distance-major per head) and are reordered into
/// convolution order as in the Hugging Face mapping; the static kernels are already in convolution order (the converter flips them).
/// </remarks>
internal sealed class Inkling2GgufMapping : IGgufArchitectureMapping
{
    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["inkling2", "inkling2_loop"];

    /// <inheritdoc/>
    public string Architecture => "block_residual_decoder";

    /// <summary>Per-layer tensors, GGUF suffix to canonical suffix.</summary>
    /// <summary>The per-layer tensors, GGUF suffix to canonical suffix (the importance matrix's llama.cpp names, <see cref="GgufLayerNames"/>).</summary>
    internal static IReadOnlyDictionary<string, string> LayerTensors => s_layer;

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["attn_norm.weight"] = "input_norm.weight",
        ["attn_q_inp_norm.weight"] = "q_input_norm.weight",
        ["attn_k_inp_norm.weight"] = "k_input_norm.weight",
        ["attn_v_inp_norm.weight"] = "v_input_norm.weight",
        ["ffn_norm.weight"] = "post_attention_norm.weight",
        ["attn_q.weight"] = "attention.q.weight",
        ["attn_k.weight"] = "attention.k.weight",
        ["attn_v.weight"] = "attention.v.weight",
        ["attn_rel.weight"] = "attention.relative.weight",
        ["attn_output.weight"] = "attention.o.weight",
        ["attn_gate.weight"] = "attention.gate.weight",
        ["attn_sink_proj.weight"] = "attention.sinks.weight",
        ["attn_q_clip.weight"] = "attention.q_clip.scale",
        ["attn_rel_clip.weight"] = "attention.relative_clip.scale",
        ["attn_rel_bias.weight"] = "attention.relative_bias.weight",
        ["attn_k_conv.weight"] = "attention.k_conv.weight",
        ["attn_v_conv.weight"] = "attention.v_conv.weight",
        ["attn_k_conv_proj.weight"] = "attention.k_conv.taps.weight",
        ["attn_v_conv_proj.weight"] = "attention.v_conv.taps.weight",
        ["attn_post_conv.weight"] = "post_mixer_conv.weight",
        ["ffn_post_conv.weight"] = "mlp.out_conv.weight",
        ["attn_res_query.weight"] = "attention_res.score.weight",
        ["ffn_res_query.weight"] = "mlp_res.score.weight",
        ["ffn_gate_inp.weight"] = "mlp.router.weight",
        ["exp_probs_b.bias"] = "mlp.router_bias",
        ["ffn_gate_up_exps.weight"] = "mlp.experts.gate_up.weight",
        ["ffn_down_exps.weight"] = "mlp.experts.down.weight",
        ["ffn_down_exps.scale"] = "mlp.experts.output_scale",
        ["loop_msg_query.weight"] = "message_queries.weight",
        ["loop_q_ctrl_down.weight"] = "message_gate.q.down.weight",
        ["loop_q_ctrl_gain.weight"] = "message_gate.q.gain.weight",
        ["loop_q_ctrl_forget.weight"] = "message_gate.q.forget.weight",
        ["loop_k_ctrl_down.weight"] = "message_gate.k.down.weight",
        ["loop_k_ctrl_gain.weight"] = "message_gate.k.gain.weight",
        ["loop_k_ctrl_forget.weight"] = "message_gate.k.forget.weight",
        ["loop_v_ctrl_down.weight"] = "message_gate.v.down.weight",
        ["loop_v_ctrl_gain.weight"] = "message_gate.v.gain.weight",
        ["loop_v_ctrl_forget.weight"] = "message_gate.v.forget.weight",
        ["loop_ffn_ctrl_down.weight"] = "message_gate.mlp.down.weight",
        ["loop_ffn_ctrl_gain.weight"] = "message_gate.mlp.gain.weight",
        ["loop_ffn_ctrl_forget.weight"] = "message_gate.mlp.forget.weight",
    };

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        if (g.Int("attention.key_length_swa", g.Int("attention.key_length", 0)) != g.Int("attention.key_length", 0))
        {
            yield return "inkling2: sliding-window layers with another head size than the full layers are not supported.";
        }

        if (g.Bool("loop.varying", false))
        {
            yield return "inkling2: variable loop counts (loop.varying) are not supported.";
        }

        if (!g.Bool("attn_res_normalize_values", true) || !g.Bool("value_norm", true))
        {
            yield return "inkling2: only the published variant (normalized attention-residual values, value norms) is supported.";
        }
    }

    /// <summary>
    /// The key of a hyper-parameter: llama.cpp's name, or the name unsloth's converter wrote into the unsloth/Inkling-2-Small-GGUF files
    /// (which llama.cpp HEAD does not read; same tensors).
    /// </summary>
    private static string Key(GgufMetadataView g, string upstream, string fork) => g.Has(upstream) || !g.Has(fork) ? upstream : fork;

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        int layers = g.Int("block_count");
        int hidden = g.Int("embedding_length");
        int[] heads = GgufMappingHelpers.PerLayer(g, "attention.head_count", layers);
        int[] kvHeads = GgufMappingHelpers.PerLayer(g, "attention.head_count_kv", layers);
        int[] sliding = GgufMappingHelpers.SlidingLayers(g, layers, 6, denseFirst: false);
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = layers,
            [a + "hidden_size"] = hidden,
            [a + "norm_eps"] = g.Float("attention.layer_norm_rms_epsilon", 1e-6f),
            [a + "attention.head_count"] = heads.Max(),
            [a + "attention.kv_head_count"] = kvHeads.Max(),
            [a + "attention.head_dim"] = g.Int("attention.key_length"),
            [a + "attention.sliding_window"] = g.Int("attention.sliding_window"),
            [a + "attention.sliding_layers"] = sliding,
            [a + "attention.layer_head_counts"] = heads,
            [a + "attention.layer_kv_head_counts"] = kvHeads,
            [a + "attention.qk_clip"] = g.Float(Key(g, "attention.qk_clip", "qk_clip_threshold")),
            [a + "attention.relative_clip"] = g.Float(Key(g, "attention.relative_clip", "rel_clip_threshold")),
            [a + "attention_residuals.block_size"] = g.Int("attn_res.block_size"),
            [a + "attention_residuals.normalized_values"] = true,
            [a + "attention_residuals.score_scale"] = (float)(1.0 / Math.Sqrt(hidden)),
            [a + "mlp.activation"] = "situ",
            [a + "mlp.situ_beta"] = g.Float(Key(g, "activation.situ_beta", "mlp_gate_softcap")),
            [a + "mlp.situ_linear_beta"] = g.Float(Key(g, "activation.situ_linear_beta", "mlp_up_softcap")),
            [a + "moe.expert_count"] = g.Int("expert_count"),
            [a + "moe.expert_used_count"] = g.Int("expert_used_count"),
            [a + "moe.router_activation"] = "sigmoid",
            [a + "moe.normalize_weights"] = true,
            [a + "moe.weights_scale"] = g.Float("expert_weights_scale", 1f),
            [a + "logits.softcap"] = g.Float("final_logit_softcapping", 0f),
        };
        if (g.Int(Key(g, "attention.log_scale_floor", "log_scaling_n_floor"), 0) is var floor and > 0)
        {
            md[a + "attention.log_scaling_floor"] = (float)floor;
            md[a + "attention.log_scaling_alpha"] = g.Float(Key(g, "attention.log_scale_alpha", "log_scaling_alpha"), 0f);
        }

        if (g.Int("loop.count", 1) > 1)
        {
            md[a + "loop.first_layer"] = g.Int("loop.start");
            md[a + "loop.end_layer"] = g.Int("loop.end");
            md[a + "loop.passes"] = g.Int("loop.count");
        }

        int vocab = g.Int("vocab_size", 0);
        int unpadded = g.Int(Key(g, "vocab_size_unpadded", "unpadded_vocab_size"), vocab);
        if (unpadded > 0 && unpadded < vocab)
        {
            md[a + "logits.suppressed_ranges"] = new[] { unpadded, vocab };
        }

        GgufMappingHelpers.AddContextLength(md, a, g);
        return md;
    }

    /// <inheritdoc/>
    public string? MapWeightName(string name, GgufMetadataView g)
    {
        switch (name)
        {
            case "token_embd_norm.weight":
                return "embedding_norm.weight";
            case "output_res_query.weight":
                return "output_res.score.weight";
        }

        if (GgufTensorNames.MapGlobal(name) is { } globalName)
        {
            return globalName;
        }

        var m = GgufTensorNames.Block().Match(name);
        return m.Success && s_layer.TryGetValue(m.Groups[2].Value, out var canonical) ? $"layers.{m.Groups[1].Value}.{canonical}" : null;
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
    {
        string name = weight.Name;
        if (weight.Shape.Rank == 1 && name.StartsWith("layers.", StringComparison.Ordinal) && name.EndsWith("_res.score.weight", StringComparison.Ordinal))
        {
            // [H] → [1, H]: the one-query form of the attention-residual scores (every MLP input, the sliding layers' attention input).
            return weight.As(name, new Shape(1, weight.Shape[0].Fixed));
        }

        if (name.EndsWith("_conv.taps.weight", StringComparison.Ordinal))
        {
            // [heads·K, H], rows distance-major per head (lag 0 = the current row) → each head's rows in convolution order (oldest first).
            int kernel = g.Int(Key(g, "shortconv.l_cache", "shortconv_kernel"));
            long heads = weight.Shape[0].Fixed / kernel;
            var blocks = new List<(long FirstRow, long Rows)>();
            for (long h = 0; h < heads; h++)
            {
                for (long j = 0; j < kernel; j++)
                {
                    blocks.Add((h * kernel + (kernel - 1 - j), 1));
                }
            }

            return weight.GatherRows(name, blocks);
        }

        return weight;
    }
}
