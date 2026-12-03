namespace Sharplight.Package;

/// <summary>
/// llama.cpp's <c>tensor_allows_quantization</c> (src/llama-quant.cpp, HEAD 98cc730) on canonical weight names: the weights llama-quantize
/// keeps at their source type with any target type, <c>--pure</c> included. Only weights a package's graphs read as product weights or
/// embedding tables matter here (the others are kept by <see cref="PackageTools.Quantize"/> anyway); the table still lists every mapped
/// pattern so a new graph that reads one of them as a MatMul weight does not start quantizing it. MoE routers (<c>ffn_gate_inp</c>) are
/// handled by the quantizer itself. Patterns of tensors no importer maps (LFM3-Audio <c>a.conv1d.</c> / <c>a.gen.wav.quant.</c>,
/// <c>a.rvq.codebook</c>, <c>mm.a.code_embd</c>, the SAM neck of mmproj files) have no entry.
/// </summary>
internal static class QuantizationExclusions
{
    // Weight names (or name tails after "layers.N." / "mtp.layers.N.") kept for every architecture.
    private static readonly string[] s_names =
    [
        "engram.gate",                              // engram_gate (elementwise)
        "mlp.router.token_experts",                 // ffn_gate_tid2eid (DeepSeek-V4)
        "per_layer.model_projection.weight",        // per_layer_model_proj
        "position_embedding.weight",                // position_embd (BERT, GPT-2 style), v.position_embd
        "token_type_embedding.weight",              // token_types (BERT)
        "type_embedding.weight",                    // token_types (Clef)
        "shortconv.conv.weight",                    // LFM2
        "conv.spatial.weight",                      // conv2d_spatial (LFM3-VL)
        "attention.block_indexer.q.weight",         // indexer.q_proj (MiniMax)
        "attention.block_indexer.k.weight",         // indexer.k_proj
        "attention.indexer.q.weight",               // indexer.q_proj (Qwen3.5 family; its k_proj: see Reason)
    ];

    // Name segments (a whole dotted component prefix) kept for every architecture.
    private static readonly string[] s_segments =
    [
        "altup.",                                   // altup (Gemma 3n)
        "laurel.",                                  // laurel
        "ssm.conv1d.",                              // ssm_conv1d (Mamba, Jamba, Nemotron-H, Metis16)
        "linear_attention.conv1d",                  // ssm_conv1d / ssm_conv1d_{q,k,v} (delta attention)
        "attention.cca.conv.",                      // ssm_conv1d (ZAYA)
        "attention.relative_bias.",                 // attn_rel_b (T5)
        "vision.patch_embed.",                      // .patch_embd
        "vision.sam.patch_embed.",                  // v.sam.patch_embd
        "vision.sam.position_embedding.",           // sam.pos_embd
    ];

    // RWKV's small 2-D time-mix weights (time_mix_first / w0-w2 / a0-a2 / v0-v2 / g1-g2 / decay_w1-w2 / lerp_fused).
    private static readonly string[] s_timeMix =
    [
        "bonus", "mix_down.weight", "mix_up.", "decay_down.weight", "decay_up.weight", "lerp", "decay_bias", "iclr_bias", "iclr_down.weight",
        "iclr_up.weight", "value_mix_bias", "value_mix_down.weight", "value_mix_up.weight", "gate_down.weight", "gate_up.weight",
    ];

    private static readonly string[] s_hyperConnections = ["attention_hc.", "mlp_hc.", "output_hc."];

    private static readonly string[] s_indexer = ["attention.indexer.q_up.weight", "attention.indexer.k.weight", "attention.indexer.head_weights.weight"];

    /// <summary>
    /// Why llama.cpp keeps <paramref name="name"/> unquantized in <paramref name="architecture"/>, or <see langword="null"/> when it may be
    /// quantized.
    /// </summary>
    /// <param name="name">The canonical weight name.</param>
    /// <param name="architecture">The source architecture.</param>
    /// <param name="projectionIndexer">
    /// Whether the model's indexers are the <c>indexer.q_proj</c> / <c>k_proj</c> kind (canonical <c>attention.indexer.q.weight</c>, the
    /// Qwen3.5 family): its <c>attention.indexer.k.weight</c> is then <c>indexer.k_proj</c>, which llama.cpp keeps, while the DSA indexers'
    /// <c>indexer.attn_k</c> of the same canonical name is only kept for Kimi K3.1 and GLM-5-Next.
    /// </param>
    public static string? Reason(string name, QuantizationArchitecture architecture, bool projectionIndexer)
    {
        string tail = Tail(name);
        if (Array.IndexOf(s_names, tail) >= 0 || (projectionIndexer && tail == "attention.indexer.k.weight")|| s_segments.Any(s => HasSegment(name, s)) || name.StartsWith("vision.position_embedding.", StringComparison.Ordinal))
        {
            return "kept by llama.cpp";
        }

        if (tail.StartsWith("time_mix.", StringComparison.Ordinal) && s_timeMix.Any(s => tail.AsSpan(9).StartsWith(s, StringComparison.Ordinal)))
        {
            return "kept by llama.cpp (RWKV)";
        }

        bool kept = architecture switch
        {
            QuantizationArchitecture.HyV4Flash => tail is "engram.kv.bias" or "engram.hc_scale" or "attention.indexer.pool_position.weight",
            QuantizationArchitecture.Limite => tail is "attention.gate.weight" or "attention.value_embedding_gate.weight" || HasSegment(name, "dense."),
            QuantizationArchitecture.Inkling2 => tail is "post_mixer_conv.weight" or "mlp.out_conv.weight" or "attention.q_clip.scale"
                    or "attention.relative_clip.scale" or "attention_res.score.weight" or "mlp_res.score.weight" or "attention.relative_bias.weight"
                    or "message_queries.weight"
                || HasSegment(name, "attention.k_conv") || HasSegment(name, "attention.v_conv") || HasSegment(name, "message_gate."),
            QuantizationArchitecture.Zaya1 => HasSegment(name, "mlp.router.") || HasSegment(name, "attention.cca.group_conv."),
            QuantizationArchitecture.Metis16 => HasSegment(name, "depth_memory.") || HasSegment(name, "continuation.") || HasSegment(name, "streams.")
                || HasSegment(name, "attention.pass_lora.") || tail == "mlp.expert_embedding",
            QuantizationArchitecture.KimiK31 => Array.IndexOf(s_indexer, tail) >= 0,
            QuantizationArchitecture.Glm5Next => HyperConnection(name) || Array.IndexOf(s_indexer, tail) >= 0
                || tail is "attention.indexer.pool_gate.weight" or "attention.indexer.pool_position.weight"
                    or "linear_attention.decay_down.weight" or "linear_attention.decay_up.weight" or "linear_attention.gate_down.weight"
                    or "linear_attention.gate_up.weight" or "linear_attention.beta.weight"
                    or "attention.kv_down.weight" or "attention.k_up.weight" or "attention.v_up.weight",
            QuantizationArchitecture.Xing40 => HyperConnection(name),
            QuantizationArchitecture.Raon1Mini => HyperConnection(name)
                || tail is "linear_attention.decay_down.weight" or "linear_attention.decay_up.weight" or "linear_attention.beta.weight"
                    or "linear_attention.write.weight",
            QuantizationArchitecture.VllmDecision2 => name.StartsWith("span_head.", StringComparison.Ordinal),
            _ => false,
        };
        return kept ? $"kept by llama.cpp ({architecture})" : null;
    }

    private static bool HyperConnection(string name) => s_hyperConnections.Any(s => HasSegment(name, s));

    /// <summary>Whether <paramref name="name"/> starts with <paramref name="segment"/> or has it right after a dot.</summary>
    private static bool HasSegment(string name, string segment)
        => name.StartsWith(segment, StringComparison.Ordinal) || name.Contains("." + segment, StringComparison.Ordinal);

    /// <summary>The name after a <c>layers.N.</c> or <c>mtp.layers.N.</c> prefix (or after any <c>.layers.N.</c> of a stack), else the name.</summary>
    internal static string Tail(string name)
    {
        int at = name.LastIndexOf("layers.", StringComparison.Ordinal);
        if (at < 0 || (at > 0 && name[at - 1] != '.'))
        {
            return name;
        }

        int dot = name.IndexOf('.', at + 7);
        return dot < 0 ? name : name[(dot + 1)..];
    }
}
