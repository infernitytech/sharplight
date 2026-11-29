namespace Sharplight.Package;

/// <summary>llama.cpp's tensor categories (<c>tensor_get_category</c>), read from canonical weight names.</summary>
internal enum WeightCategory
{
    Other,
    TokenEmbedding,
    Output,
    AttentionQ,
    AttentionK,
    AttentionV,
    AttentionQkv,
    AttentionOutput,
    FfnUp,
    FfnGate,
    FfnDown,

    /// <summary>A latent-space MoE projection (llama.cpp's <c>ffn_latent</c>).</summary>
    FfnLatent,

    /// <summary>A per-channel attention output gate (llama.cpp's <c>attn_gate</c>).</summary>
    AttentionGate,
}
