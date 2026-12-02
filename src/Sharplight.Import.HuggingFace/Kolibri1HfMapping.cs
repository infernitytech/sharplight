using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face <c>kolibri1</c> (Kolibri-1): sandwich norms around both sub-layers (<c>post_self_attn_layernorm</c>,
/// <c>post_mlp_layernorm</c>), per-head q/k norms, sliding-window layers from <c>layer_types</c> that alone carry the rotary embedding (the
/// global layers are NoPE when the model has a window), and sigmoid-routed experts selected by the top-k of the logits plus
/// <c>e_score_correction_bias</c> (weights from the unbiased logits, renormalized with <c>norm_topk_prob</c>) plus a shared expert.
/// </summary>
/// <remarks>
/// <c>kolibri1_1</c> (Kolibri 1.1) adds dense leading layers (<c>mlp_only_layers</c>), sparse attention in the <c>indexed_attention</c> layers
/// (the decoder's key indexer, <c>attention.key_indexer.*</c>: <c>index_layers</c> select pools, <c>index_topk</c>, <c>index_num_sink_tokens</c>,
/// <c>index_num_local_tokens</c>, <c>index_num_heads</c>, <c>index_pool_size</c>, <c>index_compression</c>, NVFP4 keys and values with
/// <c>kv_cache_qat</c>) and layers reading an earlier layer's keys and values (<c>kv_source_layers</c>); the checkpoint's unused key / value
/// projections of those layers are dropped.
/// </remarks>
internal sealed class Kolibri1HfMapping : HfMoeFamilyMapping
{
    private static readonly IReadOnlyDictionary<string, string> s_layerTensors = With(LlamaLayerTensors,
        ("post_self_attn_layernorm.weight", "attention.out_norm.weight"),
        ("post_mlp_layernorm.weight", "mlp.out_norm.weight"),
        // The original checkpoint names (transformers saves them back this way).
        ("post_attn_norm.weight", "attention.out_norm.weight"),
        ("post_ffn_norm.weight", "mlp.out_norm.weight"),
        ("moe.router.expert_bias", "mlp.router_bias"));

    /// <inheritdoc/>
    public override IReadOnlyList<string> ModelTypes { get; } = ["kolibri1", "kolibri1_1"];

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, string> LayerTensors => s_layerTensors;

    /// <inheritdoc/>
    /// <remarks>The dense MLP of the leading layers (Kolibri 1.1), else the shared expert (every layer of Kolibri 1 is a MoE layer).</remarks>
    protected override int FeedForwardSize(HfConfig c)
        => IntArray(c, "mlp_only_layers") is { Length: > 0 } ? c.Int("mlp_only_intermediate_size") : c.Int("shared_expert_intermediate_size");

    /// <inheritdoc/>
    /// <remarks>Layers reading another layer's keys and values keep unused key / value projections in the checkpoint: dropped.</remarks>
    protected override bool TryMapFamilyTensor(HfConfig c, string layerPrefix, string suffix, WeightInfo w, HfWeightCollector collector)
        => suffix is "self_attn.k_proj.weight" or "self_attn.v_proj.weight" or "self_attn.k_norm.weight"
            && KvSources(c) is { } sources && int.TryParse(layerPrefix["layers.".Length..^1], out int il) && il < sources.Length && sources[il] != il;

    /// <inheritdoc/>
    protected override MoeRouting Routing(HfConfig c)
        => new(c.Int("num_local_experts", "num_experts"), c.Int("num_experts_per_tok"), c.Int("moe_intermediate_size"), "sigmoid",
            Normalize: c.GetBool("norm_topk_prob") ?? false);

    /// <inheritdoc/>
    protected override void AddFamilyHyperParameters(Dictionary<string, object> md, HfConfig c)
    {
        md["decoder.moe.selection_bias_on_logits"] = true;
        if (c.GetInt("sliding_window") is > 0 and var window)
        {
            var sliding = c.GetStringArray("layer_types") is { } layerTypes
                ? HfMappingHelpers.SlidingFlags(layerTypes)
                : Enumerable.Range(0, LayerCount(c)).Select(il => (il + 1) % 5 != 0 ? 1 : 0).ToArray();
            md["decoder.attention.sliding_window"] = window;
            md["decoder.attention.sliding_layers"] = sliding;
            md["decoder.rope.layers"] = sliding;
        }

        if (c.ModelType == "kolibri1_1")
        {
            AddSparseAttention(md, c);
        }
    }

    // Kolibri 1.1's sparse layout, with transformers' defaults for the keys a config leaves out.
    private void AddSparseAttention(Dictionary<string, object> md, HfConfig c)
    {
        int layers = LayerCount(c);
        string[] types = c.GetStringArray("layer_types") ?? [.. Enumerable.Range(0, layers).Select(il => (il + 1) % 5 == 0 ? "indexed_attention" : "sliding_attention")];
        int[] sparse = [.. Enumerable.Range(0, layers).Where(il => types[il] is "indexed_attention" or "full_attention")];
        int[] poolLayers = IntArray(c, "index_layers") ?? [.. new[] { 0, 2, 3, 5 }.Where(i => i < sparse.Length).Select(i => sparse[i])];
        md["decoder.attention.kv_source_layers"] = KvSources(c) ?? throw new InvalidDataException("kolibri1_1: kv_source_layers missing.");
        md["decoder.attention.key_indexer.layers"] = Enumerable.Range(0, layers).Select(il => poolLayers.Contains(il) ? 2 : sparse.Contains(il) ? 1 : 0).ToArray();
        md["decoder.attention.key_indexer.top_k"] = c.GetInt("index_topk") ?? 2048;
        md["decoder.attention.key_indexer.sink"] = c.GetInt("index_num_sink_tokens") ?? 8;
        md["decoder.attention.key_indexer.local"] = c.GetInt("index_num_local_tokens") ?? 128;
        md["decoder.attention.key_indexer.heads"] = c.GetInt("index_num_heads") ?? 12;
        md["decoder.attention.key_indexer.pool_size"] = c.GetInt("index_pool_size") ?? 16384;
        md["decoder.attention.key_indexer.block_size"] = c.GetInt("index_compression") ?? 16;
        md["decoder.attention.key_indexer.nvfp4"] = c.GetBool("kv_cache_qat") ?? true;
    }

    // kv_source_layers of a kolibri1_1 config (transformers' default layout when it is left out); null for Kolibri 1.
    private int[]? KvSources(HfConfig c)
    {
        if (c.ModelType != "kolibri1_1")
        {
            return null;
        }

        if (IntArray(c, "kv_source_layers") is { } sources)
        {
            return sources;
        }

        int layers = LayerCount(c);
        string[] types = c.GetStringArray("layer_types") ?? [.. Enumerable.Range(0, layers).Select(il => (il + 1) % 5 == 0 ? "indexed_attention" : "sliding_attention")];
        int[] sparse = [.. Enumerable.Range(0, layers).Where(il => types[il] == "indexed_attention")];
        int[] defaults = [0, 0, 0, 3, 4, 5, 5, 5, 5, 0];
        if (sparse.Length > defaults.Length)
        {
            throw new InvalidDataException("kolibri1_1: the default kv_source_layers covers 10 indexed-attention layers; the config must set it.");
        }

        int[] result = [.. Enumerable.Range(0, layers)];
        for (int i = 0; i < sparse.Length; i++)
        {
            result[sparse[i]] = sparse[defaults[i]];
        }

        return result;
    }

    private static new int[]? IntArray(HfConfig c, string key) => c.Get(key) is { ValueKind: JsonValueKind.Array } values
        ? [.. values.EnumerateArray().Select(e => e.GetInt32())]
        : null;
}
