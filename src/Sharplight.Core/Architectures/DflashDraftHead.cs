using System.Buffers.Binary;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// A DFlash block drafter (canonical architecture <c>dflash</c>, a separate checkpoint loaded as the <see cref="Vision.AuxiliaryRoles.Draft"/>
/// source of its target) as the target's <see cref="WellKnown.DraftGraph"/>. The target exports the inputs of several of its layers
/// (<c>dflash.target_layers</c>) as <see cref="TapsOutput"/>; the drafter fuses them, g = context_norm(fc(features)), and writes keys and values
/// of g into its KV cache at the target's positions. A draft pass then runs the pending token followed by <c>mask_token_id</c> tokens through
/// its decoder layers with bidirectional attention over the cache and the block, and every mask row predicts the token at its position.
/// </summary>
/// <remarks>
/// <para>
/// One pass serves both: the step rows of a sequence are its not yet written context rows (target features) followed by the block. The
/// <see cref="InputRole.HiddenStates"/> input is [T, F + 1 + 2·taps (+ 2)]: the target features F (zero on block rows), a context flag (1 on
/// context rows), per convolution tap j the step row j rows earlier and whether it lies in the same block, and with the selector the logits row
/// of the previous block row and whether that row is the pending token (<see cref="WellKnown.DraftBlockSize"/>). Every layer reads
/// a = n + flag·(g − n) in place of its normalized input n, so context rows store k_norm / rope(wk g) and wv g like llama.cpp's injection
/// pass, while their other results are unused; the caller cuts the block rows from the cache after the pass.
/// </para>
/// <para>
/// DFlash2 drafters add a dynamic depthwise convolution over the rows of the block around attention and MLP (coefficients
/// <c>conv.proj</c>(input) per group plus <c>conv.base</c>, input side before, output side after) and a candidate-lattice selector: the
/// <c>selector.top_k</c> best logits of every row with pairwise scores successorᵀ·(gate ⊙ predecessor) + logit from
/// <c>selector.{successor,predecessor,hidden}.weight</c>, output as the lattice rows of <see cref="WellKnown.DraftLatticeCandidates"/>. Without
/// the selector the logits output is the greedy token of every row (one column). The sliding window of a windowed layer counts from the last
/// row of the step's run (the block's last position), which shortens the window of earlier block rows by up to the block length.
/// </para>
/// <para>
/// Hyper-parameters (<c>dflash.*</c>): <c>hidden_size</c>, <c>layer_count</c>, <c>head_count</c>, <c>kv_head_count</c>, <c>head_dim</c>,
/// <c>ffn_hidden_size</c>, <c>norm_eps</c>, <c>rope.base</c>, <c>rope.dims</c>, optional <c>rope.attention_scale</c>, <c>target_layers</c>,
/// <c>block_size</c>, <c>mask_token_id</c>, <c>causal</c>, optional <c>sliding_window</c> with <c>sliding_layers</c> (int[] 0/1),
/// <c>conv.kernel_size</c> / <c>conv.group_size</c>, <c>selector.top_k</c> / <c>selector.rank</c>, optional
/// <c>selector.softcap_after_correction</c> (the soft cap applies to the lattice scores instead of the logits), <c>embedding_scale</c>,
/// <c>attention.scale</c>, <c>attention.value_scale</c>, <c>logit_scale</c>, <c>final_logit_softcap</c>, <c>mlp.activation</c> ("silu",
/// "gelu_tanh"). Weights: <c>fc.weight</c> [H, n·H_target], <c>context_norm.weight</c>, per layer <c>input_norm.weight</c>,
/// <c>attention.{q,k,v,o}.weight</c>, <c>attention.{q_norm,k_norm}.weight</c>, optional <c>attention.sinks</c>,
/// <c>attention.post_norm.weight</c>, <c>post_attention_norm.weight</c>, <c>mlp.{gate,up,down}.weight</c>, optional
/// <c>mlp.post_norm.weight</c>, <c>output_scale</c>, <c>{attention,mlp}.conv.base</c> [2, K, H] and <c>{attention,mlp}.conv.proj.weight</c>
/// [2·K·H/group, H]; <c>output_norm.weight</c>, optional <c>lm_head.weight</c>, <c>token_embedding.weight</c> (default the target's), <c>embedding_norm.weight</c> (an RMS norm of the token embeddings; default the
/// target's where the target names one, Inkling 2),
/// <c>rope.freq_factors</c>, <c>draft_to_target</c>, <c>selector.*.weight</c>.
/// </para>
/// <para>
/// DSpark drafters (#512, Inkling 2's: llama.cpp <c>src/models/dspark.cpp</c>, greedy, anchor not sampled) add a Markov head over the block
/// (<c>markov.w1.weight</c> [V, rank], <c>markov.w2.{weight,bias}</c>, optionally the gated head <c>markov.joint.{weight,bias}</c> with
/// <c>markov.context_mix</c> / <c>markov.context_norm.weight</c>; see <see cref="Markov"/>), may replace <c>fc</c> with a per-layer context
/// (<c>layers.N.context.mix</c> [taps], <c>context.norm.weight</c>, <c>attention.context_{k,v}.weight</c>, <c>attention.context_k_norm.weight</c>:
/// context rows write those keys and values, block rows the ones of their noise) and the mask token with per-position mask embeddings
/// (<c>mask_embedding.weight</c> [block − 1, H]; then the sliding window counts from the block's anchor, as llama.cpp's block-uniform mask).
/// #558: <c>sample_from_anchor</c> (bool; SpecForge / DFlash-lineage exports such as deepseek-ai's <c>dspark_*_block7</c>) makes the pending
/// token's row a prediction slot (the chain starts there, <see cref="WellKnown.DraftSampleFromAnchor"/>); a confidence head
/// (<c>confidence.{weight,bias}</c> [1, H + rank]) adds a second logits column, sigmoid(w · [hidden, markov] + b)
/// (<see cref="WellKnown.DraftConfidence"/>); a reduced draft vocabulary (<c>draft_to_target</c>, LM head and <c>markov.w2</c> over the draft
/// tokens) chains through <see cref="MarkovDraftRowsWeight"/>.
/// </para>
/// <para>
/// Mistral Large 4's DSpark backbone (#740, llama.cpp <c>graph_mistral_large4</c>): with <c>mla.kv_rank</c> (and <c>mla.key_dim</c>,
/// <c>mla.value_dim</c>, <c>rope.style</c> "gptj") every stage runs multi-head latent attention (<see cref="LatentAttention"/>: weights
/// <c>attention.{q,kv_down,kv_down_norm,k_up,v_up,o}.weight</c>, one latent cache per layer, non-causal) on a = n + flag·(g − n), so context rows
/// cache the latent of g. Its soft cap applies to the logits before the Markov bias, which stays uncapped.
/// </para>
/// </remarks>
internal static class DflashDraftHead
{
    /// <summary>Canonical architecture id of DFlash drafter sources.</summary>
    public const string Architecture = "dflash";

    /// <summary>The decode-graph output the drafter reads: the concatenated layer inputs of the target.</summary>
    public const string TapsOutput = Eagle3DraftHead.TapsOutput;

    /// <summary>
    /// Hidden-state input columns of a drafter with a DSpark Markov head (the last ones of a row): mask embedding index, mask flag (block rows
    /// after the pending token), and on logits rows the logits row of the previous block row, whether that row is the pending token, and the
    /// pending token (f32). Block rows carry the target features of the last committed token in their feature columns.
    /// </summary>
    public const int MarkovColumns = 5;

    /// <summary>
    /// The rows of <c>markov.w1.weight</c> at the target tokens of a reduced draft vocabulary (<c>draft_to_target</c>), [draft vocabulary, rank]:
    /// a Markov head over a reduced vocabulary chains its draft-vocabulary drafts through them. Importers add it (<see cref="MarkovDraftRows"/>).
    /// </summary>
    public const string MarkovDraftRowsWeight = "markov.w1_draft.weight";

    /// <summary>
    /// The <see cref="MarkovDraftRowsWeight"/> of a Markov head with token map <paramref name="draftToTarget"/> (i32 / i64 target ids), read lazily.
    /// </summary>
    /// <param name="w1">The Markov head's <c>markov.w1.weight</c> [target vocabulary, rank].</param>
    /// <param name="draftToTarget">The drafter's <c>draft_to_target</c> map.</param>
    /// <exception cref="ArgumentException">The map is not one-dimensional.</exception>
    public static WeightInfo MarkovDraftRows(WeightInfo w1, WeightInfo draftToTarget)
    {
        if (draftToTarget.Shape.Rank != 1 || w1.Shape.Rank != 2)
        {
            throw new ArgumentException($"dflash: draft_to_target {draftToTarget.Shape} / markov.w1 {w1.Shape} do not describe a reduced vocabulary.");
        }

        long rows = draftToTarget.Shape[0].Fixed;
        long targetRows = w1.Shape[0].Fixed;
        long rowBytes = w1.Type.ByteSize(w1.Shape[1].Fixed);
        return WeightInfo.Derived(MarkovDraftRowsWeight, w1.Type, new Shape(rows, w1.Shape[1]), () =>
        {
            using var mapBuffer = draftToTarget.ReadPooled();
            using var tableBuffer = w1.ReadPooled();
            ReadOnlySpan<byte> map = mapBuffer.Span;
            ReadOnlySpan<byte> table = tableBuffer.Span;
            var result = new byte[rows * rowBytes];
            for (long i = 0; i < rows; i++)
            {
                long id = draftToTarget.Type == DataType.I64 ? BinaryPrimitives.ReadInt64LittleEndian(map[(int)(i * 8)..])
                    : draftToTarget.Type == DataType.I32 ? BinaryPrimitives.ReadInt32LittleEndian(map[(int)(i * 4)..])
                    : throw new InvalidDataException($"dflash: draft_to_target must be i32 or i64, not {draftToTarget.Type}.");
                if ((ulong)id >= (ulong)targetRows)
                {
                    throw new InvalidDataException($"dflash: draft_to_target maps draft token {i} to {id}, outside the {targetRows} rows of markov.w1.");
                }

                table.Slice((int)(id * rowBytes), (int)rowBytes).CopyTo(result.AsSpan((int)(i * rowBytes), (int)rowBytes));
            }

            return result;
        });
    }

    /// <summary>Whether <paramref name="drafter"/> has a DSpark Markov head (<see cref="WellKnown.DraftMarkovHead"/>).</summary>
    public static bool HasMarkovHead(ModelSource drafter) => drafter.Weight("markov.w1.weight") is not null;

    /// <summary>Prefix of the drafter's weights in the target's definition.</summary>
    public const string WeightPrefix = "draft.";

    /// <summary>Whether <paramref name="source"/> is a DFlash drafter.</summary>
    public static bool IsDrafter(ModelSource? source) => source is not null && source.Architecture == Architecture;

    /// <summary>The target layers whose inputs the drafter fuses (<c>dflash.target_layers</c>).</summary>
    /// <exception cref="InvalidDataException">The drafter names no layers.</exception>
    public static int[] TargetLayers(ModelSource drafter)
    {
        var layers = drafter.Arch("target_layers", Array.Empty<int>());
        return layers.Length > 0 ? layers : throw new InvalidDataException("dflash: target_layers is empty.");
    }

    /// <summary>Earlier block rows the drafter's convolution reads (kernel size − 1; 0 without one).</summary>
    public static int ConvTaps(ModelSource drafter) => Math.Max(0, drafter.Arch("conv.kernel_size", 0) - 1);

    /// <summary>
    /// Whether every block row of the drafter sees its anchor's sliding window (llama.cpp's block-uniform DSpark mask: mask embeddings or
    /// DeepSeek-V4.1's single-pass hyper-connection stages), so the window of the draft graph is widened by the block's other rows
    /// (<see cref="WellKnown.DraftBlockWindowRows"/>). DeepSeek-V4's stages (llama.cpp <c>graph_dsv4</c>) use the standard per-row mask instead
    /// (<see cref="RowWindow"/>).
    /// </summary>
    public static bool BlockUniformWindow(ModelSource drafter)
        => drafter.Weight("mask_embedding.weight") is not null
           || (drafter.Arch("hyper_connections.streams", 0) > 0 && drafter.Arch("hyper_connections.lagged_collapse", false));

    /// <summary>
    /// Whether the drafter's sliding windows count from each block row's own position (llama.cpp's standard sliding-window mask of a non-causal
    /// batch: row p sees context key k when p − k &lt; window, and every later block row): DeepSeek-V4's hyper-connection stages without the
    /// single-pass collapse (<see cref="StandardOps.RowWindowAttribute"/>).
    /// </summary>
    public static bool RowWindow(ModelSource drafter)
        => drafter.Arch("sliding_window", 0) > 0 && drafter.Arch("hyper_connections.streams", 0) > 0 && !drafter.Arch("hyper_connections.lagged_collapse", false);

    /// <summary>Candidates per row of the drafter's selector lattice (0 without one).</summary>
    public static int LatticeCandidates(ModelSource drafter) => drafter.Arch("selector.top_k", 0);

    /// <summary>The draft properties of the target's definition (<see cref="WellKnown.DraftBlockSize"/> and the ones it refers to).</summary>
    /// <exception cref="InvalidDataException">The drafter has no mask token.</exception>
    public static Dictionary<string, object> Properties(ModelSource drafter)
    {
        var props = new Dictionary<string, object>
        {
            [WellKnown.DraftLayers] = drafter.Arch<int>("layer_count"),
            [WellKnown.DraftHiddenSource] = TapsOutput,
            [WellKnown.DraftBlockSize] = Math.Max(2, drafter.Arch("block_size", 16)),
            [WellKnown.DraftMaskToken] = drafter.Arch("mask_token_id", -1) is >= 0 and var mask ? mask
                : throw new InvalidDataException("dflash: the drafter has no mask_token_id."),
            [WellKnown.DraftConvTaps] = ConvTaps(drafter),
            [WellKnown.DraftLatticeCandidates] = LatticeCandidates(drafter),
        };
        if (HasMarkovHead(drafter))
        {
            props[WellKnown.DraftMarkovHead] = true;
            if (drafter.Arch("sample_from_anchor", false))
            {
                props[WellKnown.DraftSampleFromAnchor] = true;
            }

            if (drafter.Weight("confidence.weight") is not null)
            {
                props[WellKnown.DraftConfidence] = true;
            }
        }

        if (Eagle3DraftHead.TokenMap(drafter) is { } map)
        {
            props[WellKnown.DraftTokenMap] = map;
        }

        if (drafter.Arch("sliding_window", 0) > 0 && BlockUniformWindow(drafter))
        {
            props[WellKnown.DraftBlockWindowRows] = props[WellKnown.DraftBlockSize];
        }

        return props;
    }

    /// <summary>
    /// The drafter's states: a KV cache per layer (a latent cache per layer with latent-attention stages, one K = V row per position with
    /// hyper-connection stages).
    /// </summary>
    /// <param name="drafter">The drafter source.</param>
    /// <param name="options">Adapter options of the target (KV cache type).</param>
    public static IReadOnlyList<StateDefinition> States(ModelSource drafter, AdapterOptions options)
    {
        if (drafter.Arch("mla.kv_rank", 0) is > 0 and var rank)
        {
            int ropeDims = drafter.Arch<int>("rope.dims");
            int keyDims = drafter.Arch<int>("mla.key_dim");
            var attention = new LatentAttention(new LatentAttentionParameters(drafter.Arch<int>("head_count"), 0, rank, keyDims - ropeDims, ropeDims,
                drafter.Arch<int>("mla.value_dim"), 1f, 1f, 1e-6f));
            return [.. Enumerable.Range(0, drafter.Arch<int>("layer_count")).Select(il => attention.CreateCache($"dflash.{il}", options.KvCacheType))];
        }

        int kvHeads = drafter.Arch<int>("kv_head_count");
        int headDim = drafter.Arch<int>("head_dim");
        if (drafter.Arch("hyper_connections.streams", 0) > 0)
        {
            // DeepSeek-V4 attention: the key row is also the value (CompressedKvAttention at ratio 0).
            return [.. Enumerable.Range(0, drafter.Arch<int>("layer_count")).Select(il => new StateDefinition
            {
                Name = $"dflash.{il}.kv_cache",
                Type = AdapterOptions.KvRowType(options.KvCacheType, headDim),
                Shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), 1, headDim),
                Kind = StateKind.KeyCache,
                Group = "dflash",
            })];
        }

        var shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), kvHeads, headDim);
        var type = options.KvCacheTypeFor(headDim);
        var states = new List<StateDefinition>();
        for (int il = 0; il < drafter.Arch<int>("layer_count"); il++)
        {
            states.Add(new StateDefinition { Name = $"dflash.{il}.k_cache", Type = type, Shape = shape, Kind = StateKind.KeyCache, Group = "dflash" });
            states.Add(new StateDefinition { Name = $"dflash.{il}.v_cache", Type = type, Shape = shape, Kind = StateKind.ValueCache, Group = "dflash" });
        }

        return states;
    }

    /// <summary>The drafter's weights under <see cref="WeightPrefix"/>, to merge into the target's weights.</summary>
    public static IEnumerable<KeyValuePair<string, WeightInfo>> PrefixedWeights(ModelSource drafter) => Eagle3DraftHead.PrefixedWeights(drafter);

    /// <summary>Builds the <see cref="WellKnown.DraftGraph"/>.</summary>
    /// <param name="drafter">The drafter source.</param>
    /// <param name="weights">
    /// Weight lookup of the target with the drafter's weights merged in under <see cref="WeightPrefix"/>; the target's token embedding and LM head
    /// serve a drafter without its own.
    /// </param>
    /// <param name="targetHidden">The target's hidden size.</param>
    /// <param name="positionAxes">Position axes of the target's decode graph (only the first is used).</param>
    /// <param name="states">The drafter's states (<see cref="States"/>).</param>
    /// <param name="targetEmbeddingNorm">
    /// The target's token-embedding norm weight that also normalizes the drafter's embeddings when the drafter has none of its own
    /// (<c>embedding_norm.weight</c>; Inkling 2, whose drafters borrow its raw embeddings); null: none.
    /// </param>
    /// <exception cref="InvalidDataException">The drafter's hyper-parameters do not fit the target.</exception>
    public static ComputeGraph Build(ModelSource drafter, Func<string, WeightInfo?> weights, int targetHidden, int positionAxes,
        IReadOnlyList<StateDefinition> states, string? targetEmbeddingNorm = null)
    {
        var p = new DflashParameters(drafter, targetHidden);
        var b = new GraphBuilder(WellKnown.DraftGraph, weights);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        var tokens = b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T));
        var hiddenIn = b.Input("hidden_states", InputRole.HiddenStates, DataType.F32, new Shape(T, p.InputWidth));
        var positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, positionAxes));
        var outRows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
        var pos = positionAxes == 1 ? positions : b.Slice(positions, 1, 0, 1);
        Value x, features, contextFlag;
        Value? g;
        Value[] tapRows = new Value[p.ConvTaps];
        Value[] tapValid = new Value[p.ConvTaps];
        using (b.Group("input"))
        {
            features = b.Slice(hiddenIn, 1, 0, p.Features);
            g = p.LayerContext ? null
                : b.RmsNorm(b.Linear(features, D("fc.weight"), name: "dflash_fc"), b.Weight(D("context_norm.weight")), p.Eps, "dflash_context");
            contextFlag = b.Slice(hiddenIn, 1, p.Features, 1);
            for (int j = 0; j < p.ConvTaps; j++)
            {
                tapRows[j] = Index(b, b.Slice(hiddenIn, 1, p.Features + 1 + (2 * j), 1));
                tapValid[j] = b.Slice(hiddenIn, 1, p.Features + 2 + (2 * j), 1);
            }

            var table = b.TryWeight(D("token_embedding.weight")) ?? b.Weight("token_embedding.weight");
            x = b.Gather(table, tokens, "dflash_embd");
            if (p.HyperConnections is null
                && (b.TryWeight(D("embedding_norm.weight")) ?? (targetEmbeddingNorm is null ? null : b.TryWeight(targetEmbeddingNorm))) is { } embeddingNorm)
            {
                x = b.RmsNorm(x, embeddingNorm, p.Eps, "dflash_embd_norm");
            }

            if (p.MaskEmbeddings > 0)
            {
                // DSpark: block row i > 0 reads mask embedding i − 1 (unnormalized) instead of the mask token's embedding.
                int mc = MarkovColumn(p);
                var masks = b.Gather(b.Weight(D("mask_embedding.weight")), Index(b, b.Slice(hiddenIn, 1, mc, 1)), "dspark_mask_embd");
                x = b.Add(x, b.Mul(b.Slice(hiddenIn, 1, mc + 1, 1), b.Binary("Sub", masks, x)), "dspark_block_embd");
            }

            if (p.EmbeddingScale != 0f)
            {
                x = b.Scale(x, p.EmbeddingScale);
            }
        }

        var rope = Attributes.From(("dims", (long)p.RopeDims), ("base", p.RopeBase), ("style", p.RopeStyle));
        var rowRope = rope;   // the latent attention applies the magnitude itself
        if (p.RopeAttentionScale != 1f)
        {
            rope = rope.With("attn_factor", p.RopeAttentionScale);
        }

        var factors = b.TryWeight(D("rope.freq_factors"));
        Value Rotate(Value t) => b.Emit1("Rope", factors is null ? [t, pos] : [t, pos, factors], rope);
        Value RotateRows(Value t) => b.Emit1("Rope", factors is null ? [t, pos] : [t, pos, factors], rowRope);
        Value? headIds = null;
        b.RuntimeScalar(WellKnown.PastScalar);
        Value? collapsed = null;
        if (p.HyperConnections is not null)
        {
            (x, collapsed) = HyperConnectionStages(b, p, x, g!, contextFlag, pos, states);
        }

        for (int il = 0; il < p.Layers && p.HyperConnections is null; il++)
        {
            using var _ = b.Group($"dflash.layers.{il}");
            string l = $"layers.{il}.";
            var n = b.RmsNorm(x, b.Weight(D(l + "input_norm.weight")), p.Eps, $"dflash_noise_norm_{il}");
            Value? attnCoefficients = null;
            if (p.ConvTaps > 0)
            {
                attnCoefficients = b.Linear(n, D(l + "attention.conv.proj.weight"), name: $"dflash_attn_conv_proj_{il}");
                n = Convolve(b, p, n, attnCoefficients, D(l + "attention.conv.base"), 0, tapRows, tapValid);
            }

            Value o;
            if (p.LatentRank > 0)
            {
                // Mistral Large 4's DSpark stages (llama.cpp graph_mistral_large4): context rows cache the latent of g (no attention norm),
                // block rows the one of their normalized input; the absorbed latent attention reads both.
                var a = b.Add(n, b.Mul(contextFlag, b.Binary("Sub", g!, n)), $"dflash_attn_input_{il}");
                var attention = new LatentAttention(new LatentAttentionParameters(p.Heads, 0, p.LatentRank, p.LatentKeyDims - p.RopeDims, p.RopeDims,
                    p.LatentValueDims, p.AttentionScale, p.RopeAttentionScale, p.Eps, p.Window > 0 && p.SlidingLayers[il] ? p.AttentionWindow : 0));
                headIds ??= LatentAttention.HeadIndices(b, pos, p.Heads, "_dflash");
                o = attention.Build(b, a, D(l), states[il], headIds, RotateRows, causal: p.Causal);
            }
            else
            {
                Value q, k, v;
                if (g is not null)
                {
                    // Context rows: the fused target features; block rows: the normalized (convolved) noise.
                    var a = b.Add(n, b.Mul(contextFlag, b.Binary("Sub", g, n)), $"dflash_attn_input_{il}");
                    q = Rotate(b.RmsNorm(b.Reshape(b.Linear(a, D(l + "attention.q.weight"), name: $"dflash_q_{il}"), 0, p.Heads, p.HeadDim),
                        b.Weight(D(l + "attention.q_norm.weight")), p.Eps));
                    k = Rotate(b.RmsNorm(b.Reshape(b.Linear(a, D(l + "attention.k.weight"), name: $"dflash_k_{il}"), 0, p.KvHeads, p.HeadDim),
                        b.Weight(D(l + "attention.k_norm.weight")), p.Eps));
                    v = b.Reshape(b.Linear(a, D(l + "attention.v.weight"), name: $"dflash_v_{il}"), 0, p.KvHeads, p.HeadDim);
                }
                else
                {
                    // Per-layer context (DSpark, Inkling 2): context rows store keys and values of this layer's own mix of the target features through
                    // projections of their own, block rows those of the normalized noise.
                    var c = b.RmsNorm(Mix(b, p, features, D(l + "context.mix")), b.Weight(D(l + "context.norm.weight")), p.Eps, $"dspark_context_{il}");
                    var kc = b.RmsNorm(b.Reshape(b.Linear(c, D(l + "attention.context_k.weight"), name: $"dspark_k_ctx_{il}"), 0, p.KvHeads, p.HeadDim),
                        b.Weight(D(l + "attention.context_k_norm.weight")), p.Eps);
                    var vc = b.Reshape(b.Linear(c, D(l + "attention.context_v.weight"), name: $"dspark_v_ctx_{il}"), 0, p.KvHeads, p.HeadDim);
                    var kn = b.RmsNorm(b.Reshape(b.Linear(n, D(l + "attention.k.weight"), name: $"dflash_k_{il}"), 0, p.KvHeads, p.HeadDim),
                        b.Weight(D(l + "attention.k_norm.weight")), p.Eps);
                    var vn = b.Reshape(b.Linear(n, D(l + "attention.v.weight"), name: $"dflash_v_{il}"), 0, p.KvHeads, p.HeadDim);
                    var flag = b.Reshape(contextFlag, 0, 1, 1);
                    k = Rotate(b.Add(kn, b.Mul(flag, b.Binary("Sub", kc, kn))));
                    v = b.Add(vn, b.Mul(flag, b.Binary("Sub", vc, vn)), $"dspark_v_{il}");
                    q = Rotate(b.RmsNorm(b.Reshape(b.Linear(n, D(l + "attention.q.weight"), name: $"dflash_q_{il}"), 0, p.Heads, p.HeadDim),
                        b.Weight(D(l + "attention.q_norm.weight")), p.Eps));
                }

                var kState = b.State(states[2 * il]);
                var vState = b.State(states[(2 * il) + 1]);
                b.CacheWrite(kState, k);
                b.CacheWrite(vState, v);
                var attrs = Attributes.From(("scale", p.AttentionScale), ("offset", WellKnown.PastScalar), ("causal", p.Causal));
                if (p.Window > 0 && p.SlidingLayers[il])
                {
                    attrs = attrs.With("window", p.AttentionWindow);
                }

                Value[] attnIn = [q, kState, vState];
                if (b.TryWeight(D(l + "attention.sinks")) is { } sinks)
                {
                    attnIn = [q, kState, vState, sinks];
                    attrs = attrs.With("sinks", true);
                }

                var attended = b.Emit1("CachedAttention", attnIn, attrs, $"dflash_attn_{il}");
                o = b.Linear(b.Reshape(attended, 0, (long)p.Heads * p.HeadDim), D(l + "attention.o.weight"), name: $"dflash_attn_out_{il}");
                if (p.ValueScale != 0f)
                {
                    o = b.Scale(o, p.ValueScale);
                }

                if (attnCoefficients is not null)
                {
                    o = Convolve(b, p, o, attnCoefficients, D(l + "attention.conv.base"), 1, tapRows, tapValid);
                }
            }

            if (b.TryWeight(D(l + "attention.post_norm.weight")) is { } attnPost)
            {
                o = b.RmsNorm(o, attnPost, p.Eps);
            }

            var h = b.Add(o, x, $"dflash_ffn_input_{il}");
            var f = b.RmsNorm(h, b.Weight(D(l + "post_attention_norm.weight")), p.Eps, $"dflash_ffn_norm_{il}");
            Value? mlpCoefficients = null;
            if (p.ConvTaps > 0)
            {
                mlpCoefficients = b.Linear(f, D(l + "mlp.conv.proj.weight"), name: $"dflash_mlp_conv_proj_{il}");
                f = Convolve(b, p, f, mlpCoefficients, D(l + "mlp.conv.base"), 0, tapRows, tapValid);
            }

            var gate = b.Linear(f, D(l + "mlp.gate.weight"));
            var up = b.Linear(f, D(l + "mlp.up.weight"));
            var m = b.Linear(b.Mul(b.Unary(p.Activation, gate), up), D(l + "mlp.down.weight"), name: $"dflash_ffn_out_{il}");
            if (mlpCoefficients is not null)
            {
                m = Convolve(b, p, m, mlpCoefficients, D(l + "mlp.conv.base"), 1, tapRows, tapValid);
            }

            if (b.TryWeight(D(l + "mlp.post_norm.weight")) is { } mlpPost)
            {
                m = b.RmsNorm(m, mlpPost, p.Eps);
            }

            x = b.Add(m, h, $"dflash_out_{il}");
            if (b.TryWeight(D(l + "output_scale")) is { } outScale)
            {
                x = b.Mul(x, outScale);
            }
        }

        using (b.Group("output"))
        {
            var normed = b.RmsNorm(collapsed ?? x, b.Weight(D("output_norm.weight")), p.Eps, "dflash_result_norm");
            var rows = b.Gather(normed, outRows, "selected_rows");
            var head = b.TryWeight(D("lm_head.weight")) ?? b.TryWeight("lm_head.weight") ?? b.Weight("token_embedding.weight");
            var logits = b.MatMul(rows, head, "dflash_logits");
            if (p.LatticeCandidates > 0)
            {
                b.Output(WellKnown.LogitsOutput, Lattice(b, p, logits, rows, tokens, hiddenIn, outRows));
            }
            else if (p.MarkovRank > 0)
            {
                long vocab = head.Weight?.Shape[0].Fixed ?? p.MarkovVocab;
                if (vocab > p.MarkovVocab)
                {
                    // An LM head padded past the vocabulary (the target's): the Markov head's rows are the vocabulary.
                    logits = b.Slice(logits, 1, 0, p.MarkovVocab);
                }

                if (p.LatentRank > 0 && p.Softcap > 0f)
                {
                    // llama.cpp graph_mistral_large4 soft-caps the logits before the Markov bias, which stays uncapped.
                    logits = b.Scale(b.Unary("Tanh", b.Scale(logits, 1f / p.Softcap)), p.Softcap);
                }

                // The hyper-connection stages' confidence head reads the collapsed state before the output norm (llama.cpp t_embd).
                var confidenceRows = collapsed is null ? rows : b.Gather(collapsed, outRows, "dspark_confidence_rows");
                b.Output(WellKnown.LogitsOutput, Markov(b, p, logits, rows, features, hiddenIn, outRows, confidenceRows));
            }
            else
            {
                b.Output(WellKnown.LogitsOutput, b.Emit1("Cast", [b.Emit1("ArgMax", [logits])], Attributes.From(("type", "f32")), "dflash_greedy"));
            }
        }

        return b.Build();
    }

    private static string D(string name) => WeightPrefix + name;

    /// <summary>
    /// The drafter's context pass (<see cref="WellKnown.DraftContextGraph"/>): per layer the keys and values that <see cref="Build"/> writes for
    /// context rows — rope(k_norm(wk · g)) and wv · g of the fused features g = context_norm(fc(features)), or with per-layer context (DSpark)
    /// those of the layer's own mix of the taps through its context projections — written to the same <paramref name="states"/>, without the
    /// layers' attention, MLP and LM head, whose results the draft graph discards for context rows (llama.cpp's injection pass). Its input is
    /// the target features alone ([T, F]). Null for drafters whose context rows run through their stages (latent attention, hyper-connections).
    /// </summary>
    /// <param name="drafter">The drafter checkpoint.</param>
    /// <param name="weights">Weight lookup (the drafter's weights under <see cref="WeightPrefix"/>).</param>
    /// <param name="targetHidden">The target's hidden size.</param>
    /// <param name="positionAxes">Position axes of the target's decode graph (only the first is used).</param>
    /// <param name="states">The drafter's states (<see cref="States"/>), the same objects as <see cref="Build"/>'s.</param>
    public static ComputeGraph? BuildContext(ModelSource drafter, Func<string, WeightInfo?> weights, int targetHidden, int positionAxes,
        IReadOnlyList<StateDefinition> states)
    {
        var p = new DflashParameters(drafter, targetHidden);
        if (p.LatentRank > 0 || p.HyperConnections is not null)
        {
            return null;
        }

        var b = new GraphBuilder(WellKnown.DraftContextGraph, weights);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        var features = b.Input("hidden_states", InputRole.HiddenStates, DataType.F32, new Shape(T, p.Features));
        var positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, positionAxes));
        var outRows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
        var pos = positionAxes == 1 ? positions : b.Slice(positions, 1, 0, 1);
        var rope = Attributes.From(("dims", (long)p.RopeDims), ("base", p.RopeBase), ("style", p.RopeStyle));
        if (p.RopeAttentionScale != 1f)
        {
            rope = rope.With("attn_factor", p.RopeAttentionScale);
        }

        var factors = b.TryWeight(D("rope.freq_factors"));
        Value Rotate(Value t) => b.Emit1("Rope", factors is null ? [t, pos] : [t, pos, factors], rope);
        Value? g = null;
        if (!p.LayerContext)
        {
            using var _ = b.Group("input");
            g = b.RmsNorm(b.Linear(features, D("fc.weight"), name: "dflash_fc"), b.Weight(D("context_norm.weight")), p.Eps, "dflash_context");
        }

        for (int il = 0; il < p.Layers; il++)
        {
            using var _ = b.Group($"dflash.layers.{il}");
            string l = $"layers.{il}.";
            Value k, v;
            if (g is not null)
            {
                k = b.RmsNorm(b.Reshape(b.Linear(g, D(l + "attention.k.weight"), name: $"dflash_k_{il}"), 0, p.KvHeads, p.HeadDim),
                    b.Weight(D(l + "attention.k_norm.weight")), p.Eps);
                v = b.Reshape(b.Linear(g, D(l + "attention.v.weight"), name: $"dflash_v_{il}"), 0, p.KvHeads, p.HeadDim);
            }
            else
            {
                var c = b.RmsNorm(Mix(b, p, features, D(l + "context.mix")), b.Weight(D(l + "context.norm.weight")), p.Eps, $"dspark_context_{il}");
                k = b.RmsNorm(b.Reshape(b.Linear(c, D(l + "attention.context_k.weight"), name: $"dspark_k_ctx_{il}"), 0, p.KvHeads, p.HeadDim),
                    b.Weight(D(l + "attention.context_k_norm.weight")), p.Eps);
                v = b.Reshape(b.Linear(c, D(l + "attention.context_v.weight"), name: $"dspark_v_ctx_{il}"), 0, p.KvHeads, p.HeadDim);
            }

            b.CacheWrite(b.State(states[2 * il]), Rotate(k));
            b.CacheWrite(b.State(states[(2 * il) + 1]), v);
        }

        using (b.Group("output"))
        {
            // A placeholder output (graphs need one): the decoder skips its download.
            b.Output(WellKnown.LogitsOutput, b.Gather(b.Slice(features, 1, 0, 1), outRows, "dflash_context_rows"));
        }

        return b.Build();
    }

    /// <summary>
    /// DSpark's DeepSeek-V4 / V4.1 stages (llama.cpp <c>graph_dsv4</c> / <c>graph_dsv41</c>) over the embeddings x [T, H]: the rows run on
    /// <see cref="DflashParameters.HyperConnections"/> streams through attention (<see cref="CompressedKvAttention"/> at ratio 0, non-causal, on
    /// a = n + flag·(g − n), so context rows cache rope(kv_norm(kv · g))) and routed experts with a shared expert, each on a collapse of the
    /// streams merged back by its expansion and mixing weights. Returns the streams and their final collapse [T, H] (the learned
    /// <c>output_hc</c> head, or with the single-pass collapse the last FFN module's collapse weights).
    /// </summary>
    private static (Value Streams, Value Collapsed) HyperConnectionStages(GraphBuilder b, DflashParameters p, Value x, Value g, Value contextFlag,
        Value pos, IReadOnlyList<StateDefinition> states)
    {
        var hc = p.HyperConnections!;
        int hidden = p.Hidden;
        var options = new CompressedKvAttentionOptions(new int[p.Layers], p.Window > 0 ? p.AttentionWindow : 0, 0, p.OutputGroups, p.RopeBase,
            [.. Enumerable.Range(0, p.Layers)], [.. Enumerable.Repeat(-1, p.Layers)], -1, 0, 0, p.QueryNorm);
        var attention = new CompressedKvAttention(options, p.Heads, p.RopeDims, p.Eps);
        var groupIds = LatentAttention.HeadIndices(b, pos, p.OutputGroups, "_dflash_groups");
        var ropeAttributes = Attributes.From(("dims", (long)p.RopeDims), ("base", p.RopeBase), ("style", p.RopeStyle));
        Value Rotate(Value t, Value positions) => b.Emit1("Rope", [t, positions], ropeAttributes);
        var shared = new CompressedKvShared();
        x = StreamHyperConnections.Expand(b, x, hc.Streams);
        Value? lagged = null;
        for (int il = 0; il < p.Layers; il++)
        {
            using var _ = b.Group($"dflash.layers.{il}");
            string l = D($"layers.{il}.");
            var (attentionPre, post, mixing) = StreamHyperConnections.Weigh(b, x, l + "attention_hc.", hc);
            var input = !hc.LaggedCollapse ? StreamHyperConnections.Apply(b, x, attentionPre, hc, hidden, $"{l}attention_hc.input")
                : lagged is null ? StreamHyperConnections.Stream(b, x, 0, hidden)
                : StreamHyperConnections.Apply(b, x, lagged, hc, hidden, $"{l}attention_hc.input");
            var n = b.RmsNorm(input, b.Weight(l + "input_norm.weight"), p.Eps, $"dflash_noise_norm_{il}");
            var a = b.Add(n, b.Mul(contextFlag, b.Binary("Sub", g, n)), $"dflash_attn_input_{il}");
            var o = attention.Build(b, a, l, il, new CompressedKvLayerStates(states[il], null, null, null, null), pos, groupIds, Rotate, shared,
                causal: p.Causal, rowWindow: p.RowWindow);
            x = StreamHyperConnections.Merge(b, x, o, post, mixing, hc, hidden, $"dflash_attn_residual_{il}");

            (var mlpPre, post, mixing) = StreamHyperConnections.Weigh(b, x, l + "mlp_hc.", hc);
            // Single pass (V4.1): the FFN reads the attention module's collapse weights, its own collapse the next layer's attention input.
            var f = b.RmsNorm(StreamHyperConnections.Apply(b, x, hc.LaggedCollapse ? attentionPre : mlpPre, hc, hidden, $"{l}mlp_hc.input"),
                b.Weight(l + "post_attention_norm.weight"), p.Eps, $"dflash_ffn_norm_{il}");
            lagged = mlpPre;
            var m = MoeBlock.Build(b, f, l, "mlp.", p.Moe!, hidden, Clamped(p.MoeSwigluClamp, il), sharedActivation: Clamped(p.MlpSwigluClamp, il));
            x = StreamHyperConnections.Merge(b, x, m, post, mixing, hc, hidden, $"dflash_out_{il}");
        }

        var collapsed = hc.LaggedCollapse ? StreamHyperConnections.Apply(b, x, lagged!, hc, hidden, "dflash_hc_output")
            : StreamHyperConnections.Head(b, x, D("output_hc."), hc, hidden);
        return (x, collapsed);

        IMlpActivation Clamped(float[] limits, int il)
            => il < limits.Length && limits[il] > 0f ? new ClampedSwigluActivation(limits[il], p.SwigluClampInput) : MlpActivations.Create("silu");
    }

    /// <summary>First of the Markov head's hidden-state input columns (<see cref="MarkovColumns"/>).</summary>
    private static int MarkovColumn(DflashParameters p) => p.InputWidth - MarkovColumns;

    /// <summary>
    /// A learned mix of the target layers' features [T, n·H] → [T, H], Σᵢ mix[i] · featuresᵢ (llama.cpp's <c>ctx_mix</c> / <c>markov_ctx_mix</c>
    /// matmul over the taps).
    /// </summary>
    private static Value Mix(GraphBuilder b, DflashParameters p, Value features, string mixWeight)
    {
        var mix = b.Weight(mixWeight);
        int taps = p.Features / p.Hidden;
        Value? sum = null;
        for (int i = 0; i < taps; i++)
        {
            var term = b.Mul(b.Slice(features, 1, (long)i * p.Hidden, p.Hidden), b.Slice(mix, 0, i, 1));
            sum = sum is null ? term : b.Add(sum, term);
        }

        return sum!;
    }

    /// <summary>
    /// The DSpark Markov head over the block rows' logits (llama.cpp <c>build_dspark_markov_head</c>, greedy): block position i ≥ 1 adds
    /// bias = <c>markov.w2</c> · m + b to its logits, m = <c>markov.w1</c>[previous token], or with the gated head
    /// [gate | candidate | out] = <c>markov.joint</c> · [state, w1[previous], hidden_i, f] + b, state = candidate + gate · (state − candidate),
    /// m = tanh(out) (f: the mixed target features of the last committed token, the block rows' feature columns), and drafts the argmax
    /// (soft-capped with the target-feature mix). The previous token of position 1 is the pending token, of later positions the draft before.
    /// </summary>
    /// <remarks>
    /// The chain runs over the logits rows of all blocks at once: each of the block length − 1 steps computes every row from the carried state
    /// and draft of its previous row (host-provided, <see cref="MarkovColumns"/>), so after step s the rows up to block position s are final.
    /// Output: the draft of every row as one f32 column, followed by the confidence column with a confidence head. With
    /// <see cref="DflashParameters.SampleFromAnchor"/> the chain has one step more: its first position is the pending token's own row.
    /// </remarks>
    private static Value Markov(GraphBuilder b, DflashParameters p, Value logits, Value rows, Value features, Value hiddenIn, Value outRows,
        Value confidenceRows)
    {
        int rank = p.MarkovRank;
        var link = b.Slice(b.Gather(b.Slice(hiddenIn, 1, p.InputWidth - 8, 8), outRows), 1, 8 - 3, 3);   // [R, 3]
        var previous = Index(b, b.Slice(link, 1, 0, 1));
        var first = b.Slice(link, 1, 1, 1);
        var w1 = b.Weight(D("markov.w1.weight"));
        var anchorW1 = b.Gather(w1, Index(b, b.Slice(link, 1, 2, 1)), "dspark_anchor_w1");
        Value? context = null;
        if (p.MarkovContext)
        {
            context = b.RmsNorm(Mix(b, p, b.Gather(features, outRows), D("markov.context_mix")), b.Weight(D("markov.context_norm.weight")), p.Eps,
                "dspark_markov_context");
        }

        // Reduced vocabulary: the drafts are draft-vocabulary ids, so the chain reads w1 at their target tokens.
        var draftW1 = p.MarkovDraftRows ? b.Weight(D(MarkovDraftRowsWeight)) : w1;
        Value? carry = null;
        Value draft = null!;
        Value? confidence = null;
        for (int step = 1; step <= p.MarkovSteps; step++)
        {
            Value state, prevW1;
            if (carry is null)
            {
                state = b.Scale(anchorW1, 0f);
                prevW1 = anchorW1;
            }
            else
            {
                var carried = b.Gather(carry, previous);
                var s = b.Slice(carried, 1, 0, rank);
                var w = b.Slice(carried, 1, rank, rank);
                state = b.Mul(s, b.Scale(first, -1f, 1f));
                prevW1 = b.Add(w, b.Mul(first, b.Binary("Sub", anchorW1, w)));
            }

            Value markov = prevW1;
            if (p.MarkovJoint)
            {
                Value[] parts = context is null ? [state, prevW1, rows] : [state, prevW1, rows, context];
                var joint = b.Linear(b.Concat(1, parts), D("markov.joint.weight"), D("markov.joint.bias"), $"dspark_joint_{step}");
                var gate = b.Sigmoid(b.Slice(joint, 1, 0, rank));
                var candidate = b.Unary("Tanh", b.Slice(joint, 1, rank, rank));
                state = b.Add(candidate, b.Mul(gate, b.Binary("Sub", state, candidate)));
                markov = b.Unary("Tanh", b.Slice(joint, 1, 2 * rank, rank));
            }

            var column = b.Add(logits, b.Linear(markov, D("markov.w2.weight"), D("markov.w2.bias"), $"dspark_markov_bias_{step}"));
            if (context is not null && p.Softcap > 0f)
            {
                column = b.Scale(b.Unary("Tanh", b.Scale(column, 1f / p.Softcap)), p.Softcap);
            }

            draft = b.Emit1("ArgMax", [column]);   // [R, 1] i32
            if (step < p.MarkovSteps)
            {
                carry = b.Concat(1, state, b.Gather(draftW1, b.Reshape(draft, 0)));
            }
            else if (p.Confidence)
            {
                // llama.cpp: conf = sigmoid(conf_proj · [hidden; markov] + b), the acceptance the head predicts for the row's draft.
                confidence = b.Sigmoid(b.Linear(b.Concat(1, confidenceRows, markov), D("confidence.weight"), D("confidence.bias"), "dspark_confidence_proj"),
                    "dspark_confidence");
            }
        }

        var greedy = b.Emit1("Cast", [draft], Attributes.From(("type", "f32")), "dspark_greedy");
        return confidence is null ? greedy : b.Concat(1, greedy, confidence);
    }

    /// <summary>An i32 row index [T] from an f32 column [T, 1].</summary>
    private static Value Index(GraphBuilder b, Value column)
        => b.Emit1("Cast", [b.Reshape(column, 0)], Attributes.From(("type", "i32")));

    /// <summary>
    /// The DFlash2 dynamic depthwise convolution over the rows of a block: out[t, c] = Σ_tap (coefficients[t, side, tap, c / group] +
    /// base[side, tap, c]) · x[t − tap, c], rows before the block's first row reading zero.
    /// </summary>
    private static Value Convolve(GraphBuilder b, DflashParameters p, Value x, Value coefficients, string baseWeight, int side,
        Value[] tapRows, Value[] tapValid)
    {
        int groups = p.Hidden / p.ConvGroupSize;
        var bases = b.Weight(baseWeight);   // [2, K, H]
        Value? result = null;
        for (int tap = 0; tap <= p.ConvTaps; tap++)
        {
            var c = b.Slice(coefficients, 1, ((side * (p.ConvTaps + 1)) + tap) * groups, groups);   // [T, G]
            var perChannel = b.Reshape(b.Emit1("Tile", [b.Reshape(c, 0, groups, 1)], Attributes.From(("repeats", new long[] { 1, 1, p.ConvGroupSize }))), 0, p.Hidden);
            var weight = b.Add(perChannel, b.Reshape(b.Slice(b.Slice(bases, 0, side, 1), 1, tap, 1), p.Hidden));
            var values = tap == 0 ? x : b.Mul(b.Gather(x, tapRows[tap - 1]), tapValid[tap - 1]);
            var term = b.Mul(weight, values);
            result = result is null ? term : b.Add(result, term);
        }

        return result!;
    }

    /// <summary>
    /// The DFlash2 candidate lattice of the logits rows: [R, k + k·k] with the k best tokens of the row and score[p·k + c] =
    /// successor[cand c] · (gate ⊙ predecessor[cand p of the previous row]) + logit of c (the previous row being the pending token: its token).
    /// </summary>
    private static Value Lattice(GraphBuilder b, DflashParameters p, Value logits, Value rows, Value tokens, Value hiddenIn, Value outRows)
    {
        int k = p.LatticeCandidates;
        int rank = p.SelectorRank;
        if (p.LogitScale != 0f)
        {
            logits = b.Scale(logits, p.LogitScale);
        }

        if (p.Softcap > 0f && !p.SoftcapAfterCorrection)
        {
            logits = b.Scale(b.Unary("Tanh", b.Scale(logits, 1f / p.Softcap)), p.Softcap);
        }

        var top = b.Emit("TopK", [logits], Attributes.From(("k", (long)k)));
        var unary = top[0];        // [R, k]
        var candidates = top[1];   // [R, k] i32
        var gate = b.Linear(rows, D("selector.hidden.weight"), name: "dflash_selector_gate");   // [R, rank]
        var successorTable = b.Weight(D("selector.successor.weight"));       // [V, rank]
        var predecessorTable = b.Weight(D("selector.predecessor.weight"));   // [V, rank]
        var successors = new Value[k];
        var predecessors = new Value[k];
        for (int c = 0; c < k; c++)
        {
            var ids = b.Reshape(b.Slice(candidates, 1, c, 1), 0);
            successors[c] = b.Gather(successorTable, ids);
            predecessors[c] = b.Gather(predecessorTable, ids);
        }

        var successor = b.Mul(b.Reshape(b.Concat(1, successors), 0, k, rank), b.Reshape(gate, 0, 1, rank));    // [R, k, rank]
        var ownCandidates = b.Reshape(b.Concat(1, predecessors), 0, (long)k * rank);                             // [R, k·rank]
        var ownToken = b.Gather(b.Gather(predecessorTable, tokens), outRows);                                     // [R, rank]

        // The previous block row of every logits row (host-provided), and whether that row is the pending token.
        // The two link columns end the input row; the gather reads the last 8 columns (a row width every device gathers), then keeps them.
        var link = b.Slice(b.Gather(b.Slice(hiddenIn, 1, p.InputWidth - 8, 8), outRows), 1, 6, 2);               // [R, 2]
        var previous = Index(b, b.Slice(link, 1, 0, 1));
        var fromToken = b.Reshape(b.Slice(link, 1, 1, 1), 0, 1, 1);
        var fromCandidates = b.Reshape(b.Gather(ownCandidates, previous), 0, k, rank);
        var anchor = b.Reshape(b.Gather(ownToken, previous), 0, 1, rank);
        var predecessor = b.Add(fromCandidates, b.Mul(fromToken, b.Binary("Sub", anchor, fromCandidates)));    // [R, k, rank]
        var scores = b.Emit1("BatchMatMul", [predecessor, successor], Attributes.From(("trans_b", true)), "dflash_lattice_scores");   // [R, k(p), k(c)]
        scores = b.Add(scores, b.Reshape(unary, 0, 1, k));
        if (p.Softcap > 0f && p.SoftcapAfterCorrection)
        {
            scores = b.Scale(b.Unary("Tanh", b.Scale(scores, 1f / p.Softcap)), p.Softcap);
        }

        return b.Concat(1, b.Emit1("Cast", [candidates], Attributes.From(("type", "f32"))), b.Reshape(scores, 0, (long)k * k));
    }
}
