namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp <c>kolibri1</c> (Kolibri-1): sliding-window layers from the per-layer pattern with the rotary embedding on those layers only
/// (the global layers are NoPE), per-head q/k norms, sandwich norms around both sub-layers, and routed SwiGLU experts plus a shared expert.
/// The experts are selected by the top-k of the router logits plus the selection bias (<c>exp_probs_b</c>), their weights are the router
/// activation of the unbiased logits.
/// </summary>
internal sealed class Kolibri1GgufMapping : GgufDecoderFamilyMapping, IGgufArchitectureMapping
{
    /// <inheritdoc/>
    public override IReadOnlyList<string> GgufArchitectures { get; } = ["kolibri1"];

    /// <summary>
    /// Kolibri 1.1 files (Aleph-Alpha/Kolibri-1.1-GGUF) add layers that reuse another layer's keys and values
    /// (<c>attention.kv_source_map</c>) and a block-sparse attention indexer on some layers (<c>attention.indexer.types</c>); neither is
    /// mapped yet, so such a file failed only when the graph was built (a missing k weight) after the header check had accepted it.
    /// </summary>
    public IEnumerable<string> Validate(GgufMetadataView gguf)
    {
        if (gguf.Raw("attention.kv_source_map") is Array sources && Enumerable.Range(0, sources.Length).Any(i => Convert.ToInt32(sources.GetValue(i)) != i))
        {
            yield return "kolibri1: layers sharing another layer's keys and values (attention.kv_source_map, Kolibri 1.1) are not supported yet.";
        }

        if (gguf.Raw("attention.indexer.types") is Array types && types.Cast<object>().Any(Convert.ToBoolean))
        {
            yield return "kolibri1: the block-sparse attention indexer (attention.indexer.types, Kolibri 1.1) is not supported yet.";
        }
    }

    /// <inheritdoc/>
    protected override void AddHyperParameters(Dictionary<string, object> md, GgufMetadataView g)
    {
        string prefix = GgufDecoderHyperParameters.Prefix;
        int[] sliding = GgufMappingHelpers.SlidingLayers(g, g.Int("block_count"), 0, denseFirst: false);
        md[prefix + "attention.sliding_window"] = g.Int("attention.sliding_window");
        md[prefix + "attention.sliding_layers"] = sliding;
        md[prefix + "rope.layers"] = sliding;
        md[prefix + "moe.selection_bias_on_logits"] = true;
    }
}
