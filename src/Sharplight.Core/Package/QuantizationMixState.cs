namespace Sharplight.Package;

/// <summary>
/// What llama.cpp's mix rules read besides the weight itself (llama-quant.cpp's quantize_state_impl and the model's hyper-parameters):
/// model facts and the running counters of value projections and MLP down projections, advanced in tensor order (layer, then name).
/// </summary>
internal sealed class QuantizationMixState
{
    /// <summary>Query heads per key / value head (llama.cpp n_gqa(): n_head / n_head_kv; 0 without key / value heads).</summary>
    public required int HeadsPerKvHead { get; init; }

    /// <summary>Routed experts per MoE layer (0 for dense models).</summary>
    public required int ExpertCount { get; init; }

    /// <summary>Layers of the model (llama.cpp n_layer_all; the denominator of the MLP down rules).</summary>
    public required int LayerCount { get; init; }

    /// <summary>Weights of the value-projection categories in the model (llama.cpp n_attention_wv).</summary>
    public required int AttentionVCount { get; init; }

    /// <summary>Whether an importance matrix is used (llama.cpp has_imatrix).</summary>
    public required bool HasImportance { get; init; }

    /// <summary>Whether the model has no separate vocabulary head (the token embedding table is the output).</summary>
    public required bool TiedEmbeddings { get; init; }

    /// <summary>Value projections that went through the rules so far (llama.cpp i_attention_wv).</summary>
    public int AttentionVIndex { get; set; }

    /// <summary>MLP down projections that went through the rules so far (llama.cpp i_ffn_down).</summary>
    public int FfnDownIndex { get; set; }
}
