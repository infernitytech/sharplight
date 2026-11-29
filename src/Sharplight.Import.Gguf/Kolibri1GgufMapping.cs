namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp <c>kolibri1</c> (Kolibri-1): sliding-window layers from the per-layer pattern with the rotary embedding on those layers only
/// (the global layers are NoPE), per-head q/k norms, sandwich norms around both sub-layers, and routed SwiGLU experts plus a shared expert.
/// The experts are selected by the top-k of the router logits plus the selection bias (<c>exp_probs_b</c>), their weights are the router
/// activation of the unbiased logits.
/// </summary>
/// <remarks>
/// Kolibri 1.1 files (Aleph-Alpha/Kolibri-1.1-GGUF, llama.cpp PR 32891) add dense leading layers (<c>leading_dense_block_count</c>), sparse
/// attention in the global layers once <c>attention.indexer.top_k</c> is set (the decoder's key indexer: <c>attention.indexer.types</c> marks
/// the layers that select pools of <c>attention.indexer.candidate_top_k_blocks</c> blocks of <c>attention.indexer.candidate_block_size</c>
/// positions, NVFP4 keys and values) and layers reading an earlier layer's keys and values (<c>attention.kv_source_map</c>). llama.cpp fixes the
/// 8 sink and 128 latest positions and scores with the query heads of key head 0; tiny test files may override them with
/// <c>attention.indexer.sink_tokens</c>, <c>attention.indexer.local_tokens</c> and <c>attention.indexer.head_count</c>.
/// </remarks>
internal sealed class Kolibri1GgufMapping : GgufDecoderFamilyMapping
{
    /// <inheritdoc/>
    public override IReadOnlyList<string> GgufArchitectures { get; } = ["kolibri1"];

    /// <inheritdoc/>
    protected override void AddHyperParameters(Dictionary<string, object> md, GgufMetadataView g)
    {
        string prefix = GgufDecoderHyperParameters.Prefix;
        int[] sliding = GgufMappingHelpers.SlidingLayers(g, g.Int("block_count"), 0, denseFirst: false);
        md[prefix + "attention.sliding_window"] = g.Int("attention.sliding_window");
        md[prefix + "attention.sliding_layers"] = sliding;
        md[prefix + "rope.layers"] = sliding;
        md[prefix + "moe.selection_bias_on_logits"] = true;
        if (g.Int("attention.indexer.top_k", 0) is > 0 and int topK)
        {
            int layers = g.Int("block_count");
            int[] pools = GgufMappingHelpers.PerLayer(g, "attention.indexer.types", layers, 0);
            md[prefix + "attention.kv_source_layers"] = g.Has("attention.kv_source_map")
                ? GgufMappingHelpers.PerLayer(g, "attention.kv_source_map", layers)
                : Enumerable.Range(0, layers).ToArray();
            md[prefix + "attention.key_indexer.layers"] = Enumerable.Range(0, layers).Select(il => sliding[il] != 0 ? 0 : pools[il] != 0 ? 2 : 1).ToArray();
            md[prefix + "attention.key_indexer.top_k"] = topK;
            md[prefix + "attention.key_indexer.sink"] = g.Int("attention.indexer.sink_tokens", 8);
            md[prefix + "attention.key_indexer.local"] = g.Int("attention.indexer.local_tokens", 128);
            md[prefix + "attention.key_indexer.heads"] = g.Int("attention.indexer.head_count", g.Int("attention.head_count") / g.Int("attention.head_count_kv"));
            int blockSize = g.Int("attention.indexer.candidate_block_size");
            md[prefix + "attention.key_indexer.pool_size"] = blockSize * g.Int("attention.indexer.candidate_top_k_blocks");
            md[prefix + "attention.key_indexer.block_size"] = blockSize;
            md[prefix + "attention.key_indexer.nvfp4"] = true;
        }
    }
}
