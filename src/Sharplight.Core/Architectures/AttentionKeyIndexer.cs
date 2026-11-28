using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// A weightless sparse-attention indexer that scores keys with the attention's own queries and keys (Kolibri 1.1), as a reusable block. The score
/// of key position j for a query row is the mean over the first <see cref="AttentionKeyIndexerOptions.Heads"/> query heads of
/// relu(q_h · k_j) / √D, with k the keys of key head 0. A query attends its first <see cref="AttentionKeyIndexerOptions.Sink"/> and latest
/// <see cref="AttentionKeyIndexerOptions.Local"/> positions and the <see cref="AttentionKeyIndexerOptions.TopK"/> best of the others in its pool;
/// a query that sees at most that many keys attends all of them.
/// </summary>
/// <remarks>
/// The pool of a query is every key it sees, or, once it sees more than <see cref="AttentionKeyIndexerOptions.PoolSize"/> keys, the best
/// pool_size / block_size complete blocks of <see cref="AttentionKeyIndexerOptions.BlockSize"/> positions scored by their mean key (IndexerTopK
/// "mean" groups). The layers that select a pool compute it, the other sparse layers reuse the latest one (with their own queries and keys).
/// With <see cref="AttentionKeyIndexerOptions.Nvfp4"/> the keys and values the sparse layers attend, the scoring queries, the keys and the block
/// means are rounded to NVFP4 (<c>RoundNvfp4</c>); the key cache of the indexer holds [rounded | raw] rows of key head 0, so that block means are
/// taken over the raw keys, as in training. The selection runs only when the context exceeds the budget, the pool only when it exceeds the pool size.
/// </remarks>
internal sealed class AttentionKeyIndexer(AttentionKeyIndexerOptions options)
{
    /// <summary>The settings.</summary>
    public AttentionKeyIndexerOptions Options => options;

    /// <summary>
    /// The key cache of a sparse layer that owns its keys: [ctx, 1, D] ([ctx, 1, 2D] with NVFP4: rounded | raw), f32 when the KV cache is f32,
    /// otherwise f16.
    /// </summary>
    public StateDefinition CreateKeyCache(string group, int headDim, DataType kvType) => new()
    {
        Name = $"{group}.key_indexer_cache",
        Type = kvType == DataType.F32 ? DataType.F32 : DataType.F16,
        Shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), 1, options.Nvfp4 ? 2 * headDim : headDim),
        Kind = StateKind.KeyCache,
        Group = group,
    };

    /// <summary>The keys and values a sparse layer attends: rounded to NVFP4 with <see cref="AttentionKeyIndexerOptions.Nvfp4"/>.</summary>
    public (Value K, Value V) AttendedKeyValues(GraphBuilder b, Value k, Value v, string prefix)
        => options.Nvfp4 ? (b.RoundNvfp4(k, $"{prefix}k_nvfp4"), b.RoundNvfp4(v, $"{prefix}v_nvfp4")) : (k, v);

    /// <summary>Writes key head 0 of <paramref name="rawKeys"/> [T, Hkv, D] (with NVFP4, [<paramref name="attendedKeys"/> | raw]) into the key cache.</summary>
    public void WriteKeys(GraphBuilder b, StateDefinition keyCache, Value rawKeys, Value attendedKeys)
    {
        var raw = b.Slice(rawKeys, 1, 0, 1);
        b.CacheWrite(b.State(keyCache), options.Nvfp4 ? b.Concat(2, b.Slice(attendedKeys, 1, 0, 1), raw) : raw);
    }

    /// <summary>
    /// Emits the selection of one sparse layer: i32 [T, <see cref="AttentionKeyIndexerOptions.Budget"/>] key positions for <c>CachedAttention</c>.
    /// </summary>
    /// <param name="b">Graph under construction.</param>
    /// <param name="q">The layer's queries [T, Hq, D] as the attention uses them.</param>
    /// <param name="keyCache">The key cache of the layer whose keys the layer attends.</param>
    /// <param name="pool">The latest pool (i32 [T, pool_size] positions of blocks), replaced when the layer selects one; null without pools.</param>
    /// <param name="selectsPool">Whether the layer selects a new pool.</param>
    /// <param name="pooled">Whether pools are selected at all (the context exceeds the pool size).</param>
    /// <param name="prefix">Weight name prefix of the layer (node names).</param>
    public Value Select(GraphBuilder b, Value q, StateDefinition keyCache, ref Value? pool, bool selectsPool, bool pooled, string prefix)
    {
        int dims = (int)q.Shape[2].Fixed;
        var routing = b.Slice(q, 1, 0, options.Heads, $"{prefix}key_indexer_q");
        if (options.Nvfp4)
        {
            routing = b.RoundNvfp4(routing, $"{prefix}key_indexer_q_nvfp4");
        }

        // The head weights are one constant, 1 / (heads · √D): the mean of the heads' scaled scores (0 · q + c keeps the row shape).
        var weights = b.Scale(b.Reshape(b.Slice(routing, 2, 0, 1), 0, options.Heads), 0f, 1f / (options.Heads * MathF.Sqrt(dims)), $"{prefix}key_indexer_w");
        var state = b.State(keyCache);
        b.RuntimeScalar(WellKnown.PastScalar);
        if (pooled && selectsPool)
        {
            pool = b.Emit1("IndexerTopK", [routing, state, weights], Attributes.From(("k", (long)options.PoolSize), ("offset", WellKnown.PastScalar),
                ("group", (long)options.BlockSize), ("group_score", "mean"), ("nvfp4", options.Nvfp4)), $"{prefix}key_indexer_pool");
        }

        var attributes = new List<(string, object)> { ("k", (long)options.Budget), ("offset", WellKnown.PastScalar), ("sink", (long)options.Sink),
            ("local", (long)options.Local), ("nvfp4", options.Nvfp4) };
        Value[] inputs = [routing, state, weights];
        if (pooled)
        {
            inputs = [.. inputs, pool ?? throw new InvalidOperationException($"{prefix}: a sparse layer reuses a pool before any layer selected one.")];
            attributes.Add(("candidate_group", (long)options.BlockSize));
        }

        return b.Emit1("IndexerTopK", inputs, Attributes.From([.. attributes]), $"{prefix}key_indexer_topk");
    }
}
