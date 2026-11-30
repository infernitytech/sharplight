using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The lightning indexer of DeepSeek sparse attention (DSA: DeepSeek-V3.2, GLM-5, Hunyuan v4) as a reusable block: a few small scoring heads
/// pick <see cref="SparseAttentionIndexerOptions.TokenBudget"/> key positions per query, and the layer's attention only attends to them
/// (<c>CachedAttention</c> with a selection). Its keys live in their own cache of one row per position.
/// </summary>
/// <remarks>
/// Per query row t and key position j: <c>score = Σ_h w[t, h] · relu(q[t, h] · k[j])</c> with q = the query input projected by
/// <c>attention.indexer.q_up.weight</c> [H·D, q_in] (DSA: the normalized compressed query), k = LayerNorm(<c>attention.indexer.k.weight</c>
/// [D, hidden] · h) with <c>attention.indexer.k_norm.{weight,bias}</c> (an RMS norm when there is no bias, GigaChat4), and w = <c>attention.indexer.head_weights.weight</c> [H, hidden] · h
/// scaled by 1/sqrt(H·D) (the reference's per-head and softmax scales; positive factors commute with the relu). The rotary part of q and k
/// (the layer's rope dimensions, at the start or at the end of each row) is rotated like the attention's, with the indexer's pairing style.
/// The selection is <c>IndexerTopK</c>; rows that see at most the budget keep every position.
/// Mistral Large 4: the query input is LayerNorm(h) with <c>attention.indexer.q_norm.{weight,bias}</c> instead of the attention's query input,
/// and <c>attention.indexer.ssmax.{weight,bias}</c> scale the indexer heads (<see cref="ScalableSoftmax"/>, before the relu).
/// Pooled keys (<see cref="SparseAttentionIndexerOptions.PoolSize"/> = G &gt; 1, GLM-5.3): the cache rows hold the key and a gate
/// <c>attention.indexer.pool_gate.weight</c> [D, hidden] · h; the indexer scores one key per G consecutive positions (per channel the softmax
/// over the members of gate + <c>attention.indexer.pool_position.weight</c> [G, D] weights their keys) and picks budget / G whole pools,
/// optionally followed by the query's incomplete pool.
/// Value-pooled keys (Hunyuan v4 Flash, <c>attention.indexer.pool_value.weight</c> [D, D] present): the token key is RMS-normed
/// (<c>attention.indexer.k_norm.weight</c>, no bias) and not rotated, the cache rows hold its projections [pool_value · k | pool_gate · k]
/// (<c>pool_gate</c> [D, D]), and the pooled key is RMS-normed (<c>attention.indexer.pool_norm.weight</c> [D]) and its rope dimensions rotated at
/// the position of the pool's first member (the layer's rope base and pairing). With <see cref="SparseAttentionIndexerOptions.PoolOwn"/> the
/// query's own pool is always attended and the budget's other pools are the best earlier ones. With M-RoPE (image rows, #478) a position cache
/// next to the key cache keeps every row's rotary positions [time, row, column, extra], and a pooled key rotates at its first row's positions
/// with the layer's sections (llama.cpp's <c>pool_pos</c>, transformers' <c>indexer_position_ids</c>), not at its first cache row.
/// </remarks>
internal sealed class SparseAttentionIndexer(SparseAttentionIndexerOptions options)
{
    /// <summary>The settings.</summary>
    public SparseAttentionIndexerOptions Options => options;

    /// <summary>Whether the layer below <paramref name="prefix"/> has its own indexer (other indexed layers reuse the previous selection).</summary>
    public static bool IsPresent(Func<string, WeightInfo?> weights, string prefix) => weights(prefix + "attention.indexer.k.weight") is not null;

    /// <summary>
    /// The key cache of the layer below <paramref name="prefix"/>: [ctx, 1, D] (pooled keys: [ctx, 1, 2·D], key and gate) in f32 when the KV cache
    /// is f32, otherwise f16 (block-quantized KV caches keep the indexer keys in f16).
    /// </summary>
    public StateDefinition CreateKeyCache(Func<string, WeightInfo?> weights, string prefix, string group, DataType kvType) => new()
    {
        Name = $"{group}.indexer_key_cache",
        Type = kvType == DataType.F32 ? DataType.F32 : DataType.F16,
        Shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), 1, weights(prefix + "attention.indexer.k.weight")!.Shape[0].Fixed * (options.Pooled ? 2 : 1)),
        Kind = StateKind.KeyCache,
        Group = group,
    };

    /// <summary>
    /// Whether the layer below <paramref name="prefix"/> needs a position cache (<see cref="CreatePositionCache"/>): value-pooled keys rotated
    /// with M-RoPE sections.
    /// </summary>
    public bool NeedsPositionCache(Func<string, WeightInfo?> weights, string prefix, int ropeDims, int[] sections)
        => options.Pooled && sections.Length == IndexerSelection.PositionAxes && ropeDims > 0 && options.RopeStyle != "none"
            && weights(prefix + "attention.indexer.pool_value.weight") is not null;

    /// <summary>
    /// The position cache of the layer below <paramref name="group"/>: f32 [ctx, 1, 4], the M-RoPE positions [time, row, column, extra] every key
    /// cache row was rotated at (exact integers in f32, written by a CacheWrite like the keys).
    /// </summary>
    public static StateDefinition CreatePositionCache(string group) => new()
    {
        Name = $"{group}.indexer_position_cache",
        Type = DataType.F32,
        Shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), 1, IndexerSelection.PositionAxes),
        Kind = StateKind.KeyCache,
        Group = group,
    };

    /// <summary>Emits the indexer of one layer: writes its key cache rows and returns the selected positions i32 [T, budget].</summary>
    /// <param name="b">Graph under construction.</param>
    /// <param name="h">Normalized layer input [T, hidden].</param>
    /// <param name="queryInput">Input of the indexer's query projection [T, q_in] (DSA: the normalized compressed query).</param>
    /// <param name="prefix">Weight name prefix of the layer.</param>
    /// <param name="keyCache">The layer's key cache (<see cref="CreateKeyCache"/>).</param>
    /// <param name="ropeDims">Rotary dimensions of each query and key.</param>
    /// <param name="rotate">Applies the indexer's rotary embedding to a [T, heads, <paramref name="ropeDims"/>] tensor.</param>
    /// <param name="logPositions">ln(pos + 1) of every row (<see cref="ScalableSoftmax.LogPositions"/>) when the model has SSMax factors.</param>
    /// <param name="ropeBase">Rotary base of the layer (value-pooled keys rotate at their first member's position with it).</param>
    /// <param name="mrope">
    /// M-RoPE pooled keys: the layer's position cache (<see cref="CreatePositionCache"/>), the rows' rotary positions i32 [T, 4] (as the
    /// <c>Rope</c> op sees them), the sections and whether they are interleaved; null rotates pooled keys at their first cache row.
    /// </param>
    public Value Select(GraphBuilder b, Value h, Value queryInput, string prefix, StateDefinition keyCache, int ropeDims, Func<Value, Value> rotate,
        Value? logPositions = null, float ropeBase = 10000f, (StateDefinition Cache, Value Positions, int[] Sections, bool Interleaved)? mrope = null)
    {
        bool valuePooled = options.Pooled && b.HasWeight(prefix + "attention.indexer.pool_value.weight");
        int heads = (int)b.Weight(prefix + "attention.indexer.head_weights.weight").Shape[0].Fixed;
        int dims = (int)b.Weight(prefix + "attention.indexer.k.weight").Shape[0].Fixed;
        if (b.HasWeight(prefix + "attention.indexer.q_norm.weight"))
        {
            queryInput = b.Emit1("LayerNorm", [h, b.Weight(prefix + "attention.indexer.q_norm.weight"), b.Weight(prefix + "attention.indexer.q_norm.bias")],
                Attributes.From(("eps", options.NormEps)), $"{prefix}indexer_q_norm");
        }

        var q = b.Reshape(b.Linear(queryInput, prefix + "attention.indexer.q_up.weight", name: $"{prefix}indexer_q"), 0, heads, dims);
        q = ScalableSoftmax.Apply(b, q, logPositions, prefix + "attention.indexer.ssmax");
        // The key norm is a LayerNorm with bias (DeepSeek), or an RMS norm without one (value-pooled keys, GigaChat4).
        var k = valuePooled || !b.HasWeight(prefix + "attention.indexer.k_norm.bias")
            ? b.RmsNorm(b.Linear(h, prefix + "attention.indexer.k.weight"), b.Weight(prefix + "attention.indexer.k_norm.weight"), options.NormEps, $"{prefix}indexer_k")
            : b.Emit1("LayerNorm", [b.Linear(h, prefix + "attention.indexer.k.weight"), b.Weight(prefix + "attention.indexer.k_norm.weight"),
                b.Weight(prefix + "attention.indexer.k_norm.bias")], Attributes.From(("eps", options.NormEps)), $"{prefix}indexer_k");
        q = Rotate(b, q, dims, ropeDims, rotate);
        if (valuePooled)
        {
            // The value and the gate are linear in the token key; the pooled key is normed and rotated inside the selection.
            k = b.Concat(2, b.Reshape(b.Linear(k, prefix + "attention.indexer.pool_value.weight", name: $"{prefix}indexer_value"), 0, 1, dims),
                b.Reshape(b.Linear(k, prefix + "attention.indexer.pool_gate.weight", name: $"{prefix}indexer_gate"), 0, 1, dims));
        }
        else
        {
            k = Rotate(b, b.Reshape(k, 0, 1, dims), dims, ropeDims, rotate);
        }

        if (options.Pooled && !valuePooled)
        {
            k = b.Concat(2, k, b.Reshape(b.Linear(h, prefix + "attention.indexer.pool_gate.weight", name: $"{prefix}indexer_gate"), 0, 1, dims));
        }

        var state = b.State(keyCache);
        b.CacheWrite(state, k);

        var weights = b.Scale(b.Linear(h, prefix + "attention.indexer.head_weights.weight"), 1f / MathF.Sqrt(heads * dims), name: $"{prefix}indexer_w");
        b.RuntimeScalar(WellKnown.PastScalar);
        // With the own pool always attended, the scored pools take the rest of the budget.
        long budget = options.PoolOwn ? options.TokenBudget - options.PoolSize : options.TokenBudget;
        var attributes = Attributes.From(("k", budget), ("offset", WellKnown.PastScalar));
        Value[] inputs = [q, state, weights];
        if (options.Pooled)
        {
            attributes = attributes.With("group", (long)options.PoolSize).With("group_score", "pooled").With("tail", options.PoolTail);
            inputs = [.. inputs, b.Weight(prefix + "attention.indexer.pool_position.weight")];
            if (options.PoolOwn)
            {
                attributes = attributes.With("own_group", true);
            }
        }

        if (valuePooled)
        {
            attributes = attributes.With("pool_norm_eps", options.NormEps);
            inputs = [.. inputs, b.Weight(prefix + "attention.indexer.pool_norm.weight")];
            if (ropeDims > 0)
            {
                attributes = attributes.With("pool_rope_dims", (long)ropeDims).With("pool_rope_base", ropeBase).With("pool_rope_style", options.RopeStyle)
                    .With("pool_rope_last", options.RopeLast);
                if (mrope is { } m)
                {
                    // Every row's rotary positions next to its key; a pool rotates at its first row's (as the query at its own).
                    var positions = b.State(m.Cache);
                    b.CacheWrite(positions, b.Reshape(b.Emit1("Cast", [m.Positions], Attributes.From(("type", "f32"))), 0, 1, IndexerSelection.PositionAxes));
                    attributes = attributes.With("pool_rope_sections", m.Sections).With("pool_rope_interleaved", m.Interleaved);
                    inputs = [.. inputs, positions];
                }
            }
        }

        return b.Emit1("IndexerTopK", inputs, attributes, $"{prefix}indexer_topk");
    }

    // The rotary part is the start (DeepSeek-V3.2, GLM-5) or the end (Hunyuan v4) of every row; GLM-5.3 has none.
    private Value Rotate(GraphBuilder b, Value x, int dims, int ropeDims, Func<Value, Value> rotate)
    {
        if (ropeDims == 0)
        {
            return x;
        }

        int start = options.RopeLast ? dims - ropeDims : 0;
        var rotated = rotate(b.Slice(x, 2, start, ropeDims));
        var pass = b.Slice(x, 2, options.RopeLast ? 0 : ropeDims, dims - ropeDims);
        return options.RopeLast ? b.Concat(2, pass, rotated) : b.Concat(2, rotated, pass);
    }
}
