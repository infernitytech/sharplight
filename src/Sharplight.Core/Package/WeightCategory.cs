namespace Sharplight.Package;

/// <summary>
/// The role of a weight as llama.cpp's quantization mixes see it (llama-quant.cpp's tensor_category), found from the canonical weight
/// name by <see cref="WeightCategories.Of"/>.
/// </summary>
internal enum WeightCategory
{
    /// <summary>Anything else.</summary>
    Other,

    /// <summary>The vocabulary head (<c>lm_head.weight</c>; llama.cpp <c>output.weight</c>).</summary>
    Output,

    /// <summary>The token embedding table (<c>token_embedding.weight</c>; llama.cpp <c>token_embd.weight</c>).</summary>
    TokenEmbedding,

    /// <summary>A fused query / key / value projection (<c>attn_qkv</c>).</summary>
    AttentionQkv,

    /// <summary>The value projection (<c>attn_v</c>).</summary>
    AttentionV,

    /// <summary>The key projection (<c>attn_k</c>).</summary>
    AttentionK,

    /// <summary>The query projection (<c>attn_q</c>).</summary>
    AttentionQ,

    /// <summary>The attention output projection (<c>attn_output</c>).</summary>
    AttentionOutput,

    /// <summary>An MLP up projection, dense, expert or shared (<c>ffn_up*</c>).</summary>
    FfnUp,

    /// <summary>An MLP gate projection, dense, expert or shared (<c>ffn_gate*</c>).</summary>
    FfnGate,

    /// <summary>An MLP down projection, dense, expert or shared (<c>ffn_down*</c>).</summary>
    FfnDown,
}
