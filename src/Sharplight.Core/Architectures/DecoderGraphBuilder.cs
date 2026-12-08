using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the compute graphs of the canonical <c>decoder</c> architecture (see <see cref="DecoderAdapter"/> for the weight and
/// metadata vocabulary): the cached-attention decode graphs and the packed-sequence embedding and classification graphs.
/// Partial files: attention (<c>DecoderGraphBuilder.Attention.cs</c>) and feed-forward blocks (<c>DecoderGraphBuilder.Mlp.cs</c>).
/// </summary>
internal sealed partial class DecoderGraphBuilder
{
    private readonly ModelSource _src;
    private readonly AdapterOptions _options;
    private readonly DecoderHyperParameters _hp;
    private readonly bool _longRope;
    private readonly DecoderNorm _norm;
    private readonly IMlpActivation _activation;
    private readonly StateDefinition?[] _kCache;
    private readonly StateDefinition?[] _vCache;
    private readonly BlockSparseIndexer? _blockIndexer;          // only when the context exceeds its budget (below it every key is attended)
    private readonly StateDefinition?[] _blockIndexerCache;      // per cache slot: the block indexer's key cache of a sparse layer
    private readonly AttentionKeyIndexer? _keyIndexer;           // Kolibri 1.1 sparse layers (their NVFP4 keys and values apply at any context)
    private readonly bool _keyIndexerSelects;                    // the context exceeds the key indexer's budget: its sparse layers select keys
    private readonly bool _keyIndexerPooled;                     // ... and its pool size: its pool layers select pools of blocks
    private readonly StateDefinition?[] _keyIndexerCache;        // per cache slot: the key cache of the key indexer (shared like the KV cache)
    private Value? _keyIndexerPool;                              // while a trunk graph is built: the latest pool of the key indexer
    private Func<string, WeightInfo?>? _draft;
    private readonly int[] _taps;                                 // layers whose inputs the decode graphs export (an EAGLE-3 drafter's features)
    private Dictionary<int, Value>? _tapValues;                   // while a trunk graph is built: the tapped layer inputs
    private bool _scaleMedia;                                      // while the multimodal graph is built: media rows times the embedding scale
    private Value? _mediaMask;                                     // while the multimodal graph is built: the per-row media weight-set mask
    private bool _lookaheadInput;                                 // while the multimodal graph is built: declare the attention lookahead input
    private bool _lookaheadSlidingOnly;                           // ... and only the sliding-window layers take it (Gemma 4)
    private bool _lookaheadBlock;                                 // ... and a block's rows see the whole block beyond a window (PaliGemma)
    private Value? _lookahead;                                    // its value (i32 [A]) once declared
    private Value? _prunedLookahead;                              // ... and that of the pruned rows (i32 [PA], #1326)
    private List<Value>? _contactTaps;                             // while the predict_contacts graph is built: every layer's queries and keys
    private int _contactChannels;                                  // ... and the attention heads they had
    private Value? _valueEmbeddings;                              // while a graph with token inputs is built: value_embedding rows [T, KvH·D]
    private readonly int[] _kvExports;                            // layers whose keys and values the decode graphs export (a shared-KV drafter's)
    private Dictionary<int, (Value K, Value V)>? _kvExportValues; // while a trunk graph is built: the exported keys and values by layer
    private Dictionary<int, (Value K, Value V)>? _suppliedKv;     // while a shared-KV draft graph is built: keys and values from the input, by slot
    private readonly (StateDefinition Key, StateDefinition Value)? _routerCache; // token-activated adapter routing (AdapterRouter): its KV cache
    private Value? _adapterSlots;                                 // while a graph with adapter routing is built: every row's adapter slot, i32 [T, 1]
    private (int Layer, Value Rows, Value Positions)? _prune;     // while the token decode graph is built: where it prunes rows (#1317)
    private bool _pruned;                                         // ... and the layers being built compute only the pruned rows
    private string _pooling = "last";
    private bool _normalize = true;

    /// <summary>Creates the builder and the KV-cache state definitions.</summary>
    /// <param name="source">The model source.</param>
    /// <param name="adapterOptions">Adapter options.</param>
    /// <param name="hyperParameters">The hyper-parameters.</param>
    /// <param name="taps">
    /// Layers whose inputs the token decode graphs also output, concatenated, as <see cref="Eagle3DraftHead.TapsOutput"/> (the layer count: the
    /// last layer's output); empty for none.
    /// </param>
    /// <param name="kvExports">
    /// Layers whose keys and values (as written to their KV cache) the token decode graphs also output, after the final hidden state, as
    /// <see cref="SharedKvDraftHead.FeaturesOutput"/>; null for none.
    /// </param>
    /// <param name="statePrefix">Prefix of the KV-cache state names and groups (a drafter's caches next to its target's).</param>
    /// <exception cref="InvalidDataException">A KV-sharing layer does not point to an earlier layer.</exception>
    public DecoderGraphBuilder(ModelSource source, AdapterOptions adapterOptions, DecoderHyperParameters hyperParameters, int[]? taps = null,
        int[]? kvExports = null, string statePrefix = "")
    {
        _taps = taps ?? [];
        _kvExports = kvExports ?? [];
        if (_taps.Any(il => il < 0 || il > hyperParameters.LogicalLayers) || (_taps.Length > 0 && (hyperParameters.AltUpStreams > 0 || hyperParameters.Cycles is not null)))
        {
            throw new InvalidDataException($"decoder: cannot export the inputs of layers {string.Join(", ", _taps)}.");
        }

        _src = source;
        _options = adapterOptions;
        _hp = hyperParameters;
        _norm = new DecoderNorm(_hp.NormType, _hp.NormGroups);
        _activation = MlpActivations.Create(_hp);
        int origCtx = _src.Arch("rope.original_context_length", 0);
        int runtimeCtx = _options.ContextLength > 0 ? _options.ContextLength : _hp.ContextLength;
        _longRope = UseLongRope(origCtx, runtimeCtx);
        LongRopeThreshold = origCtx > 0 && _src.Weight("rope.freq_factors_long") is not null ? origCtx : 0;
        States = [];
        // A NextN draft head (one MTP layer after the trunk's, see MtpDraftHead.FirstNextnModule) when the layers are uniform: the
        // MTP layer is built like a trunk layer with index NLayer and has its own KV cache.
        _draft = _hp.UniformLayers && _hp.NormType == "rms" && _hp.PreNorm && _hp.Causal ? MtpDraftHead.FirstNextnModule(_src.Weight) : null;
        // Cache slots: one per logical layer (layer loops run the physical layers again with caches of their own), then the draft layer.
        int logical = _hp.LogicalLayers;
        // Bidirectional models (attention.causal = false) only run the packed-sequence graphs: no KV caches.
        int slots = !_hp.Causal ? 0 : logical + (_draft is null ? 0 : 1);
        _kCache = new StateDefinition?[slots];
        _vCache = new StateDefinition?[slots];
        for (int slot = 0; slot < slots; slot++)
        {
            int il = slot < logical ? _hp.PhysicalLayerOf(slot) : _hp.NLayer;
            string g = statePrefix + (slot < logical ? $"layers.{slot}" : $"mtp.layers.{slot - logical}");
            int sourceSlot = slot - il + _hp.KvSourceOf(il);
            if (sourceSlot != slot)
            {
                if (sourceSlot > slot || sourceSlot < 0)
                {
                    throw new InvalidDataException("decoder: attention.kv_source_layers must point to an earlier layer.");
                }

                _kCache[slot] = _kCache[sourceSlot];
                _vCache[slot] = _vCache[sourceSlot];
                continue;
            }

            if (_hp.KvHeadsOf(il) == 0)
            {
                continue;   // no attention, or a linear replacement of it (Deci): no cache
            }

            var keyShape = new Shape(Dim.Sym(WellKnown.ContextSymbol), _hp.KvHeadsOf(il), _hp.HeadDimOf(il));
            var valueShape = new Shape(Dim.Sym(WellKnown.ContextSymbol), _hp.KvHeadsOf(il), _hp.ValueDimOf(il));
            States.Add(_kCache[slot] = new StateDefinition { Name = $"{g}.k_cache", Type = _options.KvCacheTypeFor(_hp.HeadDimOf(il)), Shape = keyShape, Kind = StateKind.KeyCache, Group = g });
            States.Add(_vCache[slot] = new StateDefinition { Name = $"{g}.v_cache", Type = _options.KvCacheTypeFor(_hp.ValueDimOf(il)), Shape = valueShape, Kind = StateKind.ValueCache, Group = g });
        }

        // Block-sparse attention (MiniMax-M3): the layers with a block indexer attend only the key blocks it picks.
        if (BlockSparseIndexerOptions.Read(_src) is { } blockIndexer && runtimeCtx > blockIndexer.TokenBudget)
        {
            _blockIndexer = new BlockSparseIndexer(blockIndexer, _hp.Eps);
        }

        _blockIndexerCache = new StateDefinition?[slots];
        for (int slot = 0; slot < slots && _blockIndexer is not null; slot++)
        {
            string prefix = slot < logical ? $"layers.{_hp.PhysicalLayerOf(slot)}." : "mtp.layers.0.";
            if (_kCache[slot] is not null && BlockSparseIndexer.IsPresent(_src.Weight, prefix))
            {
                string g = slot < logical ? $"layers.{slot}" : "mtp.layers.0";
                States.Add(_blockIndexerCache[slot] = BlockSparseIndexer.CreateKeyCache(_src.Weight, prefix, g, _options.KvCacheType));
            }
        }

        // Weightless key indexer (Kolibri 1.1): the sparse layers attend the keys it selects; layers sharing another layer's keys share its cache.
        if (AttentionKeyIndexerOptions.Read(_src, _hp.NLayer) is { } keyIndexer)
        {
            _keyIndexer = new AttentionKeyIndexer(keyIndexer);
            _keyIndexerSelects = runtimeCtx > keyIndexer.Budget;
            _keyIndexerPooled = runtimeCtx > keyIndexer.PoolSize;
        }

        _keyIndexerCache = new StateDefinition?[slots];
        for (int slot = 0; slot < Math.Min(slots, logical) && _keyIndexerSelects; slot++)
        {
            int il = _hp.PhysicalLayerOf(slot);
            if (!_keyIndexer!.Options.IsSparse(il))
            {
                continue;
            }

            int sourceSlot = slot - il + _hp.KvSourceOf(il);
            _keyIndexerCache[slot] = sourceSlot != slot
                ? _keyIndexerCache[sourceSlot] ?? throw new InvalidDataException($"decoder: sparse layer {il} reads the keys of a layer without a key indexer.")
                : _keyIndexer.CreateKeyCache(statePrefix + $"layers.{slot}", _hp.HeadDimOf(il), _options.KvCacheType);
            if (sourceSlot == slot)
            {
                States.Add(_keyIndexerCache[slot]!);
            }
        }

        // Token-activated adapters (Granite Switch): the router's single attention head has a cache of its own.
        if (_hp.Causal && AdapterRouter.IsPresent(_src))
        {
            var router = AdapterRouter.CreateCaches(statePrefix + "adapter_router", _options.KvCacheTypeFor(AdapterRouter.HeadDim));
            States.Add(router.Key);
            States.Add(router.Value);
            _routerCache = router;
        }
    }

    /// <summary>The persistent states (KV caches) the graphs use.</summary>
    public List<StateDefinition> States { get; }

    /// <summary>Whether the model has a NextN draft head (<see cref="WellKnown.DraftGraph"/>); valid after <see cref="BuildGraphs"/>.</summary>
    public bool HasDraftHead => _draft is not null;

    /// <summary>Pooling of the packed-sequence embedding graph; valid after <see cref="BuildGraphs"/>.</summary>
    public string Pooling => _pooling;

    /// <summary>Whether the embedding graph L2-normalizes; valid after <see cref="BuildGraphs"/>.</summary>
    public bool Normalize => _normalize;

    // Longrope: the long factors replace the short ones when the configured context exceeds the original training context.
    /// <summary>
    /// The context length above which the graphs take the long RoPE frequency factors (the original context), or 0 when the model has none.
    /// </summary>
    public int LongRopeThreshold { get; }

    /// <summary>Whether the graphs take the long RoPE frequency factors.</summary>
    public bool LongRope => _longRope;

    private static bool UseLongRope(int originalContext, int configuredContext) => originalContext > 0 && configuredContext > originalContext;

    /// <summary>Builds every graph the model supports, keyed by graph name.</summary>
    public Dictionary<string, ComputeGraph> BuildGraphs()
    {
        _pooling = PackedSequences.NormalizePooling(_options.EmbeddingPooling) ?? PackedSequences.NormalizePooling(_src.Get<string?>(CanonicalKeys.EmbeddingPooling, null))
            ?? (_hp.Causal ? "last" : "mean");
        _normalize = _options.EmbeddingNormalize ?? _src.Get(CanonicalKeys.EmbeddingNormalize, true);
        if (!_hp.Causal)
        {
            // Bidirectional encoders with a decoder's layers (EuroBERT, NeoBERT, ModernBERT, EmbeddingGemma, Llama embedding models): every token
            // sees the whole sequence, so there is nothing to decode token by token; the embedding graph is the model.
            var packed = new Dictionary<string, ComputeGraph> { [WellKnown.EmbedGraph] = BuildPacked(WellKnown.EmbedGraph, classify: false) };
            if (SequenceClassifierHead.IsPresent(_src))
            {
                packed[WellKnown.ClassifyGraph] = BuildPackedClassifier();
            }

            if (TokenClassifierHead.IsPresent(_src))
            {
                packed[WellKnown.TokenClassifyGraph] = BuildPackedTokenClassifier();
            }

            if (SparseHead.IsPresent(_src))
            {
                packed[WellKnown.SparseEmbedGraph] = BuildPackedSparse();
            }

            if (MaskedLmHead.IsPresent(_src))
            {
                packed[WellKnown.PredictMaskedGraph] = BuildPackedMaskedLm();
            }

            if (ContactPredictionHead.IsPresent(_src))
            {
                packed[WellKnown.PredictContactsGraph] = BuildPackedContacts();
            }

            if (ProteinFoldingHead.IsPresent(_src))
            {
                packed[WellKnown.PredictStructureGraph] = BuildPackedFolding();
            }

            if (GlinerSpanHead.IsPresent(_src))
            {
                packed[WellKnown.ExtractEntitiesGraph] = BuildPackedEntities();
            }

            if (IsDiffusion)
            {
                packed[WellKnown.DenoiseGraph] = BuildDenoise();
            }

            return packed;
        }

        if (IsVisualEmbedder)
        {
            // A causal visual retrieval model (ColQwen2): only its per-token embeddings mean anything, the language model head is not trained.
            _draft = null;
            States.Clear();
            return new Dictionary<string, ComputeGraph> { [WellKnown.EmbedGraph] = BuildPacked(WellKnown.EmbedGraph, classify: false) };
        }

        var graphs = new Dictionary<string, ComputeGraph> { [WellKnown.DecodeGraph] = BuildTrunk(WellKnown.DecodeGraph, embeddingsInput: false) };
        if (_draft is not null)
        {
            try
            {
                graphs[WellKnown.DraftGraph] = BuildDraft(mediaWidth: 0);
            }
            catch (KeyNotFoundException)
            {
                // The checkpoint's MTP layer lacks weights a trunk layer has (an importer that does not know the family's MTP tensors):
                // no draft head.
                _draft = null;
                States.RemoveAll(s => s.Group == "mtp.layers.0");
            }
        }

        // Value embeddings and adapter routing are looked up by token id: no embeddings-input graph.
        if (_options.IncludeAuxiliaryGraphs && _src.Weight(ValueEmbeddingWeight) is null && _routerCache is null)
        {
            graphs["decode_embeddings"] = BuildTrunk("decode_embeddings", embeddingsInput: true);
        }

        // Packed-sequence graphs (embedding models such as Qwen3-Embedding, yes/no rerankers such as Qwen3-Reranker): causal attention
        // within each sequence, no KV cache. Last-token pooling unless the model declares otherwise. Not built for models with
        // attention sinks (the packed attention has none).
        // Nor for a key indexer's sparse layers (the packed attention attends every key).
        bool packable = !Enumerable.Range(0, _hp.NLayer).Any(il => _src.Weight($"layers.{il}.attention.sinks") is not null) && _keyIndexer is null;
        if (_options.IncludeAuxiliaryGraphs && packable)
        {
            graphs[WellKnown.EmbedGraph] = BuildPacked(WellKnown.EmbedGraph, classify: false);
            graphs[WellKnown.ClassifyGraph] = BuildPacked(WellKnown.ClassifyGraph, classify: true);
        }

        // Decision models: the span scoring head over the packed prompt (built whenever the model has one, it is what the model is for).
        if (SpanScoring.IsPresent(_src) && packable)
        {
            graphs[WellKnown.ScoreSpansGraph] = BuildScoreSpans();
        }

        return graphs;
    }

    /// <summary>
    /// Whether the model embeds page images by late interaction (<see cref="CanonicalKeys.LateInteractionImagePrompt"/>): its embed graph takes media
    /// rows (as the <see cref="WellKnown.DecodeMultimodalGraph"/>) and the model's position axes, and there are no decode graphs.
    /// </summary>
    public bool IsVisualEmbedder => _src.Has(CanonicalKeys.LateInteractionImagePrompt);

    /// <summary>
    /// DeepStack blocks of a visual embedder's media rows (<see cref="IsVisualEmbedder"/>): one per DeepStack layer of the vision tower described in the
    /// primary source (Qwen3-VL retrievers), 0 without one.
    /// </summary>
    public int VisualDeepstackLayers => VisionParameters.FromMetadata(_src.Metadata, _src.Architecture + ".vision.")?.DeepstackLayers.Length ?? 0;

    /// <summary>The NextN draft head's graph (<see cref="WellKnown.DraftGraph"/>, or with media rows of width <paramref name="mediaWidth"/> the <see cref="WellKnown.DraftMultimodalGraph"/>).</summary>
    private ComputeGraph BuildDraft(int mediaWidth) => MtpDraftHead.Build(_draft!, _hp.NEmbd, _hp.PositionAxes, _hp.Eps, layers: 1, (b, x, j, positions) =>
    {
        string p = $"mtp.layers.{j}.";
        var slot = new LayerSlot(_hp.NLayer + j, _hp.LogicalLayers + j);
        var packedKv = new Dictionary<int, (Value K, Value V)>();
        return _hp.ParallelResidual
            ? ParallelLayer(b, x, p, slot, positions, FrequencyFactors(b), null, packedKv, null)
            : SequentialLayer(b, x, p, slot, positions, FrequencyFactors(b), null, packedKv, null);
    }, chainNormalized: true, mediaWidth);

    /// <summary>
    /// The <see cref="WellKnown.DraftMultimodalGraph"/> of a model with a NextN head (null without one, valid after <see cref="BuildGraphs"/>):
    /// the head with the media rows of the <see cref="BuildMultimodal"/> graph with <paramref name="deepstackLayers"/> DeepStack blocks.
    /// </summary>
    public ComputeGraph? BuildDraftMultimodal(int deepstackLayers) => _draft is null ? null : BuildDraft((int)((long)_hp.NEmbd * (1 + deepstackLayers)));

    /// <summary>
    /// The <see cref="WellKnown.DecodeMultimodalGraph"/>: token ids plus an embeddings input [T, H·(1 + <paramref name="deepstackLayers"/>)] and
    /// a row mask [T, 1]. Rows with mask 1 take their input from the first H columns instead of the token embedding; the k-th further block
    /// of H columns (DeepStack, zero on text rows) is added to the hidden state after layer k. Layers with a media weight set (<see cref="TokenWeightSets"/>,
    /// CogVLM's visual experts) also take the <see cref="InputRole.MediaWeightMask"/> input; every other graph uses their text weights only.
    /// </summary>
    /// <param name="deepstackLayers">DeepStack blocks of the embeddings input.</param>
    /// <param name="mediaLookahead">
    /// Whether the cached attention takes the <see cref="InputRole.AttentionLookahead"/> input, so the rows of one image attend to each other
    /// (<see cref="Vision.VisionParameters.BidirectionalImageAttention"/>, Gemma 3); the session and the batch decoders fill it from the image spans.
    /// </param>
    /// <param name="slidingLayersOnly">
    /// With <paramref name="mediaLookahead"/>: only the sliding-window layers take the lookahead, the others stay causal
    /// (<see cref="Vision.VisionParameters.SlidingBidirectionalImageAttention"/>, Gemma 4).
    /// </param>
    /// <param name="blockBeyondWindow">
    /// With <paramref name="mediaLookahead"/>: in sliding-window layers a block's rows also see the block's rows beyond the window (CachedAttention's
    /// <c>lookahead_block</c>; transformers' PaliGemma 2 overlays the block on the windowed mask, Gemma 3 / 4 window the block too).
    /// </param>
    /// <param name="scaleMedia">Whether the media rows are multiplied by the embedding scale too (<see cref="Vision.VisionParameters.TextScaled"/>).</param>
    public ComputeGraph BuildMultimodal(int deepstackLayers, bool mediaLookahead = false, bool slidingLayersOnly = false, bool blockBeyondWindow = false,
        bool scaleMedia = false)
    {
        _lookaheadInput = mediaLookahead;
        _scaleMedia = scaleMedia;
        _lookaheadSlidingOnly = slidingLayersOnly;
        _lookaheadBlock = blockBeyondWindow;
        try
        {
            return BuildTrunk(WellKnown.DecodeMultimodalGraph, embeddingsInput: false, deepstackLayers);
        }
        finally
        {
            _lookaheadInput = false;
            _lookaheadSlidingOnly = false;
            _lookaheadBlock = false;
            _scaleMedia = false;
            _lookahead = null;
            _prunedLookahead = null;
        }
    }

    private ComputeGraph BuildTrunk(string name, bool embeddingsInput, int deepstackLayers = -1)
    {
        var b = new GraphBuilder(name, _src.Weight);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        Value x;
        Value positions;
        Value? perLayer = null;
        Value? deepstack = null;
        using (b.Group("input"))
        {
            Value? tokens = null;
            if (embeddingsInput)
            {
                x = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(T, _hp.NEmbd));
                positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, _hp.PositionAxes));
            }
            else
            {
                tokens = b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T));
                positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, _hp.PositionAxes));
                x = TokenEmbeddings(b, RouteAdapters(b, tokens, rowSpans: null));
            }

            if (deepstackLayers >= 0)
            {
                (x, deepstack) = MixMedia(b, x, T, deepstackLayers);
                if (TokenWeightSets.Present(b, _hp.NLayer, "attention.q", "attention.k", "attention.v", "attention.o", "mlp.up", "mlp.gate", "mlp.down"))
                {
                    _mediaMask = TokenWeightSets.DeclareMask(b, T);
                }
            }

            x = AddPositionEmbeddings(b, x, positions);
            if (_hp.PerLayerSize > 0)
            {
                perLayer = PerLayerInputs(b, x, tokens);
            }
        }

        var outRows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
        _tapValues = _taps.Length > 0 ? [] : null;
        _kvExportValues = _kvExports.Length > 0 ? [] : null;
        _keyIndexerPool = null;
        int pruneAt = name is WellKnown.DecodeGraph or WellKnown.DecodeMultimodalGraph ? PruneLayer(b) : -1;
        if (pruneAt > 0)
        {
            var P = Dim.Sym(WellKnown.PrunedSymbol);
            _prune = (pruneAt, b.Input("pruned_rows", InputRole.PrunedRows, DataType.I32, new Shape(P)),
                b.Input("pruned_positions", InputRole.PrunedPositions, DataType.I32, new Shape(P, _hp.PositionAxes)));
        }

        try
        {
            x = Layers(b, x, positions, FrequencyFactors(b), perLayer, rowSpans: null, deepstack);
        }
        finally
        {
            _prune = null;
            _pruned = false;
        }

        _keyIndexerPool = null;
        if (_tapValues is not null)
        {
            _tapValues[_hp.LogicalLayers] = x;
        }

        using (b.Group("output"))
        {
            var hidden = OutputNorm(b, x);
            var rows = b.Gather(hidden, outRows, "selected_rows");
            b.Output("logits", Logits(b, rows));
            b.Output("hidden", hidden);
            if (_tapValues is not null)
            {
                b.Output(Eagle3DraftHead.TapsOutput, b.Concat(1, [.. _taps.Select(il => _tapValues[il])]));
            }

            if (_kvExportValues is not null)
            {
                var exported = _kvExports.SelectMany(il => (Value[])[b.Reshape(_kvExportValues[il].K, 0, -1), b.Reshape(_kvExportValues[il].V, 0, -1)]);
                b.Output(SharedKvDraftHead.FeaturesOutput, b.Concat(1, [hidden, .. exported]));
            }
        }

        _tapValues = null;
        _mediaMask = null;
        _kvExportValues = null;
        _adapterSlots = null;

        return b.Build();
    }

    // Media rows: x = mask ? emb : tok (MediaRows: token rows never read the embeddings input), with the DeepStack blocks of the embeddings input (null without).
    private (Value X, Value? Deepstack) MixMedia(GraphBuilder b, Value x, Dim tokens, int deepstackLayers)
    {
        var emb = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(tokens, (long)_hp.NEmbd * (1 + deepstackLayers)));
        var mask = b.Input("embedding_mask", InputRole.EmbeddingMask, DataType.F32, new Shape(tokens, 1));
        var media = deepstackLayers == 0 ? emb : b.Slice(emb, 1, 0, _hp.NEmbd);
        if (_scaleMedia && _hp.EmbeddingScale != 1f)
        {
            // llama.cpp's MiniCPM-V surgery divides the projector by the text model's embedding scale, as llama.cpp scales image rows too.
            media = b.Scale(media, _hp.EmbeddingScale);
        }

        if (_src.Arch("embedding_norm.media", false) && b.HasWeight("embedding_norm.weight"))
        {
            // ModernVBERT: ModernBERT normalizes its input rows after the image rows replaced the placeholders.
            media = _norm.Apply(b, media, "embedding_norm.weight", _hp.Eps);
        }

        // audio.additive (Voxtral Realtime): the rows are added to the token embeddings instead of replacing them.
        x = _src.Arch("audio.additive", false) ? MediaRows.Add(b, x, media, mask, "inp_mixed") : MediaRows.Replace(b, x, media, mask, "inp_mixed");
        return (x, deepstackLayers == 0 ? null : MediaRows.Gate(b, b.Slice(emb, 1, _hp.NEmbd, (long)_hp.NEmbd * deepstackLayers), mask, "deepstack_rows"));
    }

    /// <summary>Whether the model is a masked-diffusion language model (bidirectional, <c>diffusion.shift_logits</c> declared).</summary>
    public bool IsDiffusion => !_hp.Causal && _src.Has($"{_src.Architecture}.diffusion.shift_logits");

    // Masked diffusion: the language model head over every row of one bidirectional pass (WellKnown.DenoiseGraph).
    private ComputeGraph BuildDenoise()
    {
        var b = new GraphBuilder(WellKnown.DenoiseGraph, _src.Weight);
        Value x;
        if (_src.Arch("embedding_input", false))
        {
            // Embedding rows in place of token ids (the host or a model-specific front end embeds them, OmniVoice's text and audio rows).
            var T = Dim.Sym(WellKnown.TokenSymbol);
            var embeddings = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(T, _hp.NEmbd));
            var positions = b.Input(PackedSequences.PositionsInput, InputRole.Positions, DataType.I32, new Shape(T, 1));
            var spans = b.Input(PackedSequences.RowSpansInput, InputRole.RowSpans, DataType.I32, new Shape(T, 2));
            x = Layers(b, embeddings, positions, FrequencyFactors(b), null, spans);
        }
        else
        {
            x = PackedLayers(b, PackedSequences.Declare(b, tokenTypes: false));
        }

        using (b.Group("output"))
        {
            var hidden = OutputNorm(b, x);
            b.Output(WellKnown.LogitsOutput, Logits(b, hidden));
        }

        return b.Build();
    }

    // Embeddings and layers of the packed-sequence graphs (attention within each sequence, no KV cache).
    private Value PackedLayers(GraphBuilder b, PackedSequenceInputs inp)
    {
        Value x;
        Value? perLayer = null;
        Value? deepstack = null;
        using (b.Group("input"))
        {
            x = TokenEmbeddings(b, RouteAdapters(b, inp.Tokens, inp.RowSpans));
            if (_src.Arch("token_dropout.mask_id", -1) is >= 0 and var maskId)
            {
                x = MaskedTokenDropout.Apply(b, x, inp.Tokens, inp.RowSpans, maskId, _src.Arch("token_dropout.ratio", 0f));
            }
            if (IsVisualEmbedder)
            {
                // DeepStack towers (Qwen3-VL retrievers): the media rows carry one more block per DeepStack layer, added after the first layers.
                (x, deepstack) = MixMedia(b, x, Dim.Sym(WellKnown.TokenSymbol), VisualDeepstackLayers);
            }

            x = AddPositionEmbeddings(b, x, inp.Positions);
            if (_hp.PerLayerSize > 0)
            {
                perLayer = PerLayerInputs(b, x, inp.Tokens);
            }
        }

        var output = Layers(b, x, inp.Positions, FrequencyFactors(b), perLayer, inp.RowSpans, deepstack);
        _adapterSlots = null;
        return output;
    }

    // Token-activated adapters: routes the rows (setting _adapterSlots for the projections, see Project) and returns the tokens to embed.
    // Without a router the tokens are returned as they are.
    private Value RouteAdapters(GraphBuilder b, Value tokens, Value? rowSpans)
    {
        if (!AdapterRouter.IsPresent(_src))
        {
            return tokens;
        }

        int adapters = _src.Arch("adapters.count", 0);
        var (embedded, slots) = AdapterRouter.Route(b, tokens, adapters, (q, k, v) =>
        {
            if (rowSpans is not null)
            {
                return PackedSequences.Attention(b, q, k, v, rowSpans, 1f, causal: true, name: "adapter_router_attn");
            }

            var (keyCache, valueCache) = _routerCache ?? throw new InvalidOperationException("decoder: adapter routing needs causal attention.");
            b.CacheWrite(b.State(keyCache), k);
            b.CacheWrite(b.State(valueCache), v);
            b.RuntimeScalar(WellKnown.PastScalar);
            return b.Emit1("CachedAttention", [q, b.State(keyCache), b.State(valueCache)],
                Attributes.From(("scale", 1f), ("offset", WellKnown.PastScalar)), "adapter_router_attn");
        });
        _adapterSlots = slots;
        return embedded;
    }

    // A linear projection plus, with adapter routing, its switched low-rank delta (SwitchedLora).
    private Value Project(GraphBuilder b, Value x, string weight, string? bias = null, string? name = null)
    {
        var projected = b.Linear(x, weight, bias, name);
        return _adapterSlots is null ? projected : SwitchedLora.AddDelta(b, projected, x, weight, _adapterSlots);
    }

    // The projection {prefix}{module} (Project), mixed per row with the layer's media weight set (TokenWeightSets) while the multimodal
    // graph is built.
    private Value ProjectSets(GraphBuilder b, Value x, string prefix, string module, string? name = null)
    {
        string text = prefix + module;
        if (_mediaMask is null || !TokenWeightSets.Has(b, prefix, module))
        {
            return Project(b, x, text + ".weight", text + ".bias", name);
        }

        string media = prefix + TokenWeightSets.MediaInfix + module;
        return TokenWeightSets.Mix(b, Project(b, x, text + ".weight", text + ".bias"), b.Linear(x, media + ".weight", media + ".bias"), _mediaMask, name);
    }

    private ComputeGraph BuildPacked(string name, bool classify)
    {
        var b = new GraphBuilder(name, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false, IsVisualEmbedder ? _hp.PositionAxes : 1);
        var x = PackedLayers(b, inp);
        using (b.Group("output"))
        {
            if (!classify)
            {
                var hidden = OutputNorm(b, x);
                PackedSequences.EmbeddingsOutput(b, hidden, inp.SequenceSpans, _pooling, _normalize);
            }
            else
            {
                // Score heads read the language model head at each sequence's last row (e.g. "yes" / "no" logits).
                var last = PackedSequences.Pool(b, x, inp.SequenceSpans, "last", "last_rows");
                var hidden = OutputNorm(b, last);
                b.Output(WellKnown.LogitsOutput, Logits(b, hidden));
            }
        }

        return b.Build();
    }

    // The classify graph of a bidirectional encoder with a sequence classification head (cross-encoders): the packed layers, the output norm, the head.
    private ComputeGraph BuildPackedClassifier()
    {
        var b = new GraphBuilder(WellKnown.ClassifyGraph, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        var x = PackedLayers(b, inp);
        using (b.Group("output"))
        {
            SequenceClassifierHead.Output(b, _src, OutputNorm(b, x), inp.SequenceSpans, (v, weight) => _norm.Apply(b, v, weight, _hp.Eps, "classifier_norm"));
        }

        return b.Build();
    }

    // The classify_tokens graph of a bidirectional encoder with a token classification head (NER): the packed layers, the output norm, the head on every row.
    private ComputeGraph BuildPackedTokenClassifier()
    {
        var b = new GraphBuilder(WellKnown.TokenClassifyGraph, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        var x = PackedLayers(b, inp);
        using (b.Group("output"))
        {
            TokenClassifierHead.Output(b, _src, OutputNorm(b, x), (v, weight) => _norm.Apply(b, v, weight, _hp.Eps, "token_classifier_norm"));
        }

        return b.Build();
    }

    // The extract_entities graph of a GLiNER model on a bidirectional encoder (ModernBERT / Ettin backbones): the packed layers, the output norm, the span head.
    private ComputeGraph BuildPackedEntities()
    {
        var b = new GraphBuilder(WellKnown.ExtractEntitiesGraph, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        var x = PackedLayers(b, inp);
        using (b.Group("output"))
        {
            GlinerSpanHead.Output(b, _src, OutputNorm(b, x));
        }

        return b.Build();
    }

    // The sparse_embed graph of a bidirectional encoder with a masked-LM head (SPLADE on ModernBERT): the packed layers, the output norm, the head.
    private ComputeGraph BuildPackedSparse()
    {
        var b = new GraphBuilder(WellKnown.SparseEmbedGraph, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        var x = PackedLayers(b, inp);
        using (b.Group("output"))
        {
            SparseHead.Output(b, _src, OutputNorm(b, x), inp.SequenceSpans, "gelu", (v, norm) => _norm.Apply(b, v, norm + ".weight", _hp.Eps, "mlm_head_norm"));
        }

        return b.Build();
    }

    // The predict_masked graph of a biological sequence model (ESM-2): the packed layers, the output norm, the masked-LM head plus the hidden rows.
    private ComputeGraph BuildPackedMaskedLm()
    {
        var b = new GraphBuilder(WellKnown.PredictMaskedGraph, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        var x = PackedLayers(b, inp);
        using (b.Group("output"))
        {
            MaskedLmHead.Output(b, OutputNorm(b, x), (v, norm) => _norm.Apply(b, v, norm + ".weight", _hp.Eps, "mlm_head_norm"));
        }

        return b.Build();
    }

    // The predict_contacts graph of a biological sequence model with a contact head (ESM): the packed layers, exporting every layer's queries
    // and keys (ContactPredictionHead); the contact map is computed from them on the host.
    private ComputeGraph BuildPackedContacts()
    {
        var b = new GraphBuilder(WellKnown.PredictContactsGraph, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        _contactTaps = [];
        _contactChannels = 0;
        try
        {
            _ = PackedLayers(b, inp);
            using (b.Group("output"))
            {
                ContactPredictionHead.Output(b, _contactTaps, _contactChannels);
            }
        }
        finally
        {
            _contactTaps = null;
        }

        return b.Build();
    }

    // The predict_structure graph of a protein language model with a folding head (ESMFold): the packed layers, every hidden state mixed and
    // projected into the folding trunk's sequence state (ProteinFoldingHead); the folding trunk and the structure module run on the host.
    private ComputeGraph BuildPackedFolding()
    {
        var b = new GraphBuilder(WellKnown.PredictStructureGraph, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        _tapValues = [];
        try
        {
            var x = PackedLayers(b, inp);
            using (b.Group("output"))
            {
                var taps = _tapValues;
                var states = Enumerable.Range(0, _hp.LogicalLayers).Select(il => taps[il]).Append(OutputNorm(b, x)).ToList();
                ProteinFoldingHead.Output(b, _src, states);
            }
        }
        finally
        {
            _tapValues = null;
        }

        return b.Build();
    }

    // The span scoring graph of a decision model: the packed layers, the output norm, then the model's span head.
    private ComputeGraph BuildScoreSpans()
    {
        var b = new GraphBuilder(WellKnown.ScoreSpansGraph, _src.Weight);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        var spans = SpanScoring.Declare(b);
        var x = PackedLayers(b, inp);
        using (b.Group("output"))
        {
            SpanScoring.Output(b, _src, OutputNorm(b, x), inp.Tokens, inp.SequenceSpans, spans, _src.Weight("lm_head.weight") is null ? "token_embedding.weight" : "lm_head.weight");
        }

        return b.Build();
    }

    // Token embedding lookup followed by the optional scale and weight-less norm some models apply to it.
    private Value TokenEmbeddings(GraphBuilder b, Value tokens)
    {
        _valueEmbeddings = b.TryWeight(ValueEmbeddingWeight) is { } valueTable ? b.Gather(valueTable, tokens, "inp_value_embd") : null;
        var x = b.Gather(b.Weight("token_embedding.weight"), tokens, "inp_embd");
        if (_hp.EmbeddingScale != 1f)
        {
            x = b.Scale(x, _hp.EmbeddingScale);
        }

        if (_hp.EmbeddingNorm)
        {
            x = b.RmsNorm(x, null, _hp.Eps);
        }

        if (b.HasWeight("embedding_norm.weight") && !EmbeddingNormAfterPositions)
        {
            x = _norm.Apply(b, x, "embedding_norm.weight", _hp.Eps);
        }

        return x;
    }

    // embedding_norm.after_positions (ESM-1b): embedding_norm.weight normalizes the sum of the token embeddings (after the token dropout) and the
    // learned positions instead of the token embeddings alone.
    private bool EmbeddingNormAfterPositions => _src.Arch("embedding_norm.after_positions", false);

    // Learned absolute position embeddings (GPT-2, StarCoder, ESM-1b): added to the token embeddings when the model has the table; then the
    // embedding norm when the model applies it after the positions.
    private Value AddPositionEmbeddings(GraphBuilder b, Value x, Value positions)
    {
        if (b.TryWeight("position_embedding.weight") is { } table)
        {
            x = b.Add(x, b.Gather(table, b.Reshape(positions, 0), "inp_pos_embd"));
        }

        return EmbeddingNormAfterPositions && b.HasWeight("embedding_norm.weight") ? _norm.Apply(b, x, "embedding_norm.weight", _hp.Eps) : x;
    }

    private Value? FrequencyFactors(GraphBuilder b)
    {
        var freqFactors = b.TryWeight("rope.freq_factors");
        if (_longRope && b.TryWeight("rope.freq_factors_long") is { } longFactors)
        {
            freqFactors = longFactors;
        }

        return freqFactors;
    }

    private Value Logits(GraphBuilder b, Value hidden)
    {
        var head = b.TryWeight("lm_head.weight") ?? b.Weight("token_embedding.weight");
        var logits = b.MatMul(hidden, head, "logits");
        if (b.TryWeight("lm_head.bias") is { } headBias)
        {
            logits = b.Add(logits, headBias);
        }

        if (_hp.LogitScale != 1f)
        {
            logits = b.Scale(logits, _hp.LogitScale);
        }
        if (_hp.LogitSigmoidCap is { } cap)
        {
            // scale · sigmoid((logits + shift) / temperature) (Limite).
            logits = b.Scale(b.Sigmoid(b.Scale(logits, 1f / cap[2], cap[1] / cap[2])), cap[0], 0, "logits_capped");
        }

        if (_hp.FinalSoftCap > 0)
        {
            logits = b.Scale(b.Unary("Tanh", b.Scale(logits, 1f / _hp.FinalSoftCap)), _hp.FinalSoftCap, 0, "logits_capped");
        }

        return SuppressedLogits.Apply(b, logits, checked((int)head.Shape[0].Fixed), _hp.SuppressedTokenRanges);
    }

    /// <summary>
    /// The first layer of the token decode graph from which no layer writes state, or -1 (#1317). Gemma 4's (and Gemma 3n's) last layers read
    /// the KV caches of earlier layers and write none, so their rows only matter where an output is read: the graph computes them for the
    /// <see cref="InputRole.PrunedRows"/> only (llama.cpp's <c>prune_shared</c>; E4B's 18 of 42 layers). Not for graphs that export layer inputs,
    /// keys or hidden states of a draft head, nor for layers that read per-row inputs other than the positions, per-layer inputs and, in the
    /// multimodal graph (#1326), the DeepStack blocks, the media weight-set mask (both gathered) and the attention lookahead (the
    /// <see cref="InputRole.PrunedAttentionLookahead"/>; not with <c>lookahead_block</c>, whose rows also need the entries of earlier rows).
    /// <c>SHARPLIGHT_PRUNE_ROWS=0</c> turns it off.
    /// </summary>
    private int PruneLayer(GraphBuilder b)
    {
        if (!Llm.DiagnosticSwitches.PruneRows || !_hp.Causal || _hp.Cycles is not null || _hp.LogicalLayers != _hp.NLayer || _hp.DenseConnections is not null
            || _taps.Length > 0 || _kvExports.Length > 0 || _draft is not null || _routerCache is not null || _keyIndexer is not null || _blockIndexer is not null
            || _suppliedKv is not null || _src.Weight(ValueEmbeddingWeight) is not null || (_lookaheadInput && _lookaheadBlock))
        {
            return -1;
        }

        int first = _hp.NLayer;
        while (first > 0 && ReadsOnly(first - 1))
        {
            first--;
        }

        return first < _hp.NLayer ? first : -1;

        bool ReadsOnly(int il)
        {
            string p = $"layers.{il}.";
            return _hp.KvSourceOf(il) != il && b.HasWeight(p + "attention.q.weight") && !b.HasWeight(p + "embedding_skip.weight")
                && !b.HasWeight(p + "attention.value_residual.weight") && !b.HasWeight(p + "attention.exclusive.weight");
        }
    }

    // The transformer layers; rowSpans selects packed-sequence attention (no KV cache) instead of cached attention. With layer loops
    // (layer_loops) the physical layers run several times, each pass with KV caches of its own, optionally separated by the output norm.
    // deepstack: [T, H·K] blocks added to the hidden state after the first K layers (Qwen3-VL DeepStack).
    private Value Layers(GraphBuilder b, Value x, Value positions, Value? freqFactors, Value? perLayer, Value? rowSpans, Value? deepstack = null)
    {
        if (_hp.Cycles is { } cycles)
        {
            return CycleLayers(b, x, cycles, positions, freqFactors, rowSpans);
        }

        int deepstackLayers = deepstack is null ? 0 : (int)(deepstack.Shape[-1].Fixed / _hp.NEmbd);
        var packedKv = new Dictionary<int, (Value K, Value V)>();
        var embeddings = x;
        var history = _hp.DenseConnections is null ? null : new List<Value>();
        int streams = _hp.AltUpStreams;
        if (streams > 0)
        {
            x = AltUp.Expand(b, x, streams, _hp.NEmbd);
        }

        for (int logical = 0; logical < _hp.LogicalLayers; logical++)
        {
            int il = logical % _hp.NLayer;
            if (logical > 0 && il == 0 && _hp.LoopNorm)
            {
                x = _norm.Apply(b, x, "output_norm.weight", _hp.Eps, $"loop{logical / _hp.NLayer}_norm");
            }

            using var _ = b.Group($"layers.{logical}");
            string p = $"layers.{il}.";
            var slot = new LayerSlot(il, logical);
            if (_prune is { } prune && logical == prune.Layer)
            {
                // From here on no layer writes state: only the pruned rows (the output rows, each run's suffix from its first output row) matter.
                x = b.Gather(x, prune.Rows, "pruned_rows");
                positions = prune.Positions;
                perLayer = perLayer is null ? null : b.Gather(perLayer, prune.Rows, "pruned_per_layer");
                // The multimodal graph's per-row inputs of the later layers (#1326): DeepStack blocks still to add, the media weight-set mask.
                deepstack = deepstack is not null && logical < deepstackLayers ? b.Gather(deepstack, prune.Rows, "pruned_deepstack") : deepstack;
                _mediaMask = _mediaMask is null ? null : b.Gather(_mediaMask, prune.Rows, "pruned_media_mask");
                _pruned = true;
            }

            _tapValues?.TryAdd(logical, x);
            if (streams > 0)
            {
                x = AltUpLayer(b, x, p, slot, positions, freqFactors, rowSpans, packedKv, embeddings, perLayer);
                continue;
            }

            Value? attentionInput = null;
            history?.Add(x);
            if (history is not null && _hp.DenseConnections!.TapsOf(il) is { } taps && DenseConnections.IsPresent(b, p))
            {
                // Dense connections (MUDD): the attention reads one mixture of earlier layer inputs, the residual stream another.
                var mixtures = DenseConnections.Mix(b, history, x, taps, p, _hp.Eps, mixtures: 2);
                attentionInput = mixtures[0];
                x = mixtures[1];
            }

            x = _hp.ParallelResidual
                ? ParallelLayer(b, x, p, slot, positions, freqFactors, rowSpans, packedKv, embeddings)
                : SequentialLayer(b, x, p, slot, positions, freqFactors, rowSpans, packedKv, embeddings, attentionInput);

            if (b.TryWeight(p + "embedding_skip.weight") is { } skipScale)
            {
                x = b.Add(x, b.Mul(embeddings, skipScale), $"{p}embedding_skip");
            }

            if (perLayer is not null && b.TryWeight(p + "per_layer.gate.weight") is not null)
            {
                x = b.Add(x, PerLayerDelta(b, x, perLayer, p, il), $"{p}per_layer_out");
            }

            if (b.TryWeight(p + "output_scale") is { } oscale)
            {
                x = b.Mul(x, oscale, $"{p}scaled");
            }

            if (logical < deepstackLayers)
            {
                x = b.Add(x, b.Slice(deepstack!, 1, (long)logical * _hp.NEmbd, _hp.NEmbd), $"{p}deepstack_out");
            }
        }

        return streams > 0 ? AltUp.Collapse(b, x, streams, _hp.NEmbd) : x;
    }

    // Hierarchical cycles (HRM-Text): the low and high stacks run alternately, every pass with KV caches of its own (see HierarchicalCycles).
    private Value CycleLayers(GraphBuilder b, Value x, HierarchicalCycleOptions cycles, Value positions, Value? freqFactors, Value? rowSpans)
    {
        var packedKv = new Dictionary<int, (Value K, Value V)>();
        var embeddings = x;
        return HierarchicalCycles.Build(b, x, cycles, _norm, _hp.Eps, (input, slotBase, layerBase) =>
        {
            var h = input;
            for (int i = 0; i < cycles.StackLayers; i++)
            {
                using var _ = b.Group($"layers.{slotBase + i}");
                string p = $"layers.{layerBase + i}.";
                var slot = new LayerSlot(layerBase + i, slotBase + i);
                h = _hp.ParallelResidual
                    ? ParallelLayer(b, h, p, slot, positions, freqFactors, rowSpans, packedKv, embeddings)
                    : SequentialLayer(b, h, p, slot, positions, freqFactors, rowSpans, packedKv, embeddings);
            }

            return h;
        });
    }

    // The final norm of the trunk. Hierarchical cycles end with the high stack's norm, so a model with cycles and no output norm weight has none.
    // A second output norm after the first (output_norm_2: XTTS's final_norm after GPT-2's ln_f), when the model has one.
    private Value OutputNorm(GraphBuilder b, Value x)
    {
        var normed = _hp.Cycles is not null && !b.HasWeight("output_norm.weight") ? x : _norm.Apply(b, x, "output_norm.weight", _hp.Eps, "result_norm");
        return b.HasWeight("output_norm_2.weight") ? _norm.Apply(b, normed, "output_norm_2.weight", _hp.Eps, "result_norm_2") : normed;
    }

    // One layer over AltUp streams [T, S·H] (Gemma 3n): the streams are mixed into predictions, the active prediction runs through the
    // sequential layer, its output corrects every prediction. The per-layer embedding contribution, gated by the active corrected stream
    // (times altup.correct_output_scale), is added to the other streams only.
    private Value AltUpLayer(GraphBuilder b, Value x, string p, LayerSlot slot, Value positions, Value? freqFactors, Value? rowSpans,
        Dictionary<int, (Value K, Value V)> packedKv, Value? embeddings, Value? perLayer)
    {
        int streams = _hp.AltUpStreams;
        int hidden = _hp.NEmbd;
        var predictions = AltUp.Predict(b, x, p, streams, hidden, _hp.Eps);
        var output = SequentialLayer(b, AltUp.Stream(b, predictions, 0, hidden), p, slot, positions, freqFactors, rowSpans, packedKv, embeddings);
        var corrected = AltUp.Correct(b, predictions, output, p, streams, hidden, _hp.Eps);
        if (perLayer is null || !b.HasWeight(p + "per_layer.gate.weight"))
        {
            return corrected;
        }

        var active = AltUp.Stream(b, corrected, 0, hidden);
        if (b.TryWeight(p + "altup.correct_output_scale") is { } scale)
        {
            active = b.Mul(active, scale);
        }

        return AltUp.AddToInactive(b, corrected, PerLayerDelta(b, active, perLayer, p, slot.Layer), streams, hidden, $"{p}per_layer_out");
    }

    // Residual topology "sequential": x += attention(norm(x)); x += mlp(norm(x)). A layer without attention weights skips the attention
    // (Deci); one whose attention is a single linear map (attention.o without q/k/v) adds o(norm(x)). A layer with moe_norm.weight adds a
    // mixture-of-experts branch that reads the layer input (moe(moe_norm(x)), Arctic) next to its dense MLP; a layer without MLP weights has none.
    // attentionInput: what the attention block reads instead of x (dense connections), x staying the residual stream.
    private Value SequentialLayer(GraphBuilder b, Value x, string p, LayerSlot slot, Value positions, Value? freqFactors, Value? rowSpans,
        Dictionary<int, (Value K, Value V)> packedKv, Value? embeddings, Value? attentionInput = null)
    {
        var residual = x;
        if (b.HasWeight(p + "attention.o.weight"))
        {
            var h = PreNorm(b, attentionInput ?? x, p + "input_norm.weight", $"{p}attn_norm");
            var attention = b.HasWeight(p + "attention.q.weight")
                ? Attention(b, h, p, slot, positions, freqFactors, rowSpans, packedKv, embeddings)
                : b.Linear(h, p + "attention.o.weight", p + "attention.o.bias", $"{p}attn_out");
            x = ResidualAdd(b, SubLayerOutput(b, attention, p + "attention.out_norm.weight"), residual, 2 * (slot.Layer + 1), p + "attention.", $"{p}attn_residual");
            if (b.HasWeight(p + "laurel.left.weight"))
            {
                x = Laurel(b, x, h, p);
            }
        }

        if (!HasFeedForward(b, p))
        {
            return x;
        }

        var ffnResidual = x;
        var normed = PreNorm(b, x, p + "post_attention_norm.weight", $"{p}post_attn_norm");
        var branches = b.HasWeight(p + "mlp.routed_in_norm.weight")
            ? DenseAndRoutedFeedForward(b, ffnResidual, normed, p, slot.Layer)
            : FeedForward(b, normed, p, slot.Layer, residual);
        var ffn = SubLayerOutput(b, branches, p + "mlp.out_norm.weight");
        var output = ResidualAdd(b, ffn, ffnResidual, 2 * (slot.Layer + 1) + 1, p + "mlp.", $"{p}l_out");
        if (b.HasWeight(p + "moe_norm.weight"))
        {
            var experts = MoeMlp(b, _norm.Apply(b, residual, p + "moe_norm.weight", _hp.Eps, $"{p}moe_norm"), p, slot.Layer, residual);
            output = b.Add(output, experts, $"{p}moe_residual");
        }

        return output;
    }

    // Dense MLP and routed experts side by side on the same rows x (Gemma 4 MoE layers): the dense MLP reads the normed rows (post_attention_norm)
    // and its output is normed by mlp.dense_out_norm; the experts read routed_in_norm(x), the router reads x itself (normalized by its
    // router.input_scale), and their sum is normed by mlp.routed_out_norm. The branch outputs are added; mlp.out_norm then applies to the sum.
    private Value DenseAndRoutedFeedForward(GraphBuilder b, Value x, Value normed, string p, int il)
    {
        var dense = Mlp(b, normed, p, il);
        if (b.HasWeight(p + "mlp.dense_out_norm.weight"))
        {
            dense = _norm.Apply(b, dense, p + "mlp.dense_out_norm.weight", _hp.PostNormEps, $"{p}dense_out_norm");
        }

        var routedInput = _norm.Apply(b, x, p + "mlp.routed_in_norm.weight", _hp.Eps, $"{p}routed_in_norm");
        var routed = MoeBlock.Build(b, routedInput, p, "mlp.", _hp.Moe, _hp.NEmbd, ExpertActivationOf(il), x, DenseActivationOf(il));
        if (b.HasWeight(p + "mlp.routed_out_norm.weight"))
        {
            routed = _norm.Apply(b, routed, p + "mlp.routed_out_norm.weight", _hp.PostNormEps, $"{p}routed_out_norm");
        }

        return b.Add(dense, routed, $"{p}ffn_branches");
    }

    // LAuReL (Gemma 3n): a low-rank residual of the attention input h next to the attention, (x + h + norm(right(left(h)))) / √2.
    private Value Laurel(GraphBuilder b, Value x, Value h, string p)
    {
        var lowRank = b.Linear(b.Linear(h, p + "laurel.left.weight"), p + "laurel.right.weight");
        var laurel = b.Add(h, _norm.Apply(b, lowRank, p + "laurel.norm.weight", _hp.Eps), $"{p}laurel");
        return b.Scale(b.Add(x, laurel), 1f / MathF.Sqrt(2f), 0, $"{p}attn_laurel");
    }

    // Residual topology "parallel": x += attention(norm(x)) + mlp(norm'(x)), both branches reading the layer input. The MLP uses
    // its own norm (post_attention_norm) when the layer has one, otherwise it shares the attention norm (Falcon-7B, Command-R, Phi-2).
    private Value ParallelLayer(GraphBuilder b, Value x, string p, LayerSlot slot, Value positions, Value? freqFactors, Value? rowSpans,
        Dictionary<int, (Value K, Value V)> packedKv, Value? embeddings)
    {
        var h = PreNorm(b, x, p + "input_norm.weight", $"{p}attn_norm");
        var attnOut = SubLayerOutput(b, Attention(b, h, p, slot, positions, freqFactors, rowSpans, packedKv, embeddings), p + "attention.out_norm.weight");
        var ffnInput = b.HasWeight(p + "post_attention_norm.weight") ? PreNorm(b, x, p + "post_attention_norm.weight", $"{p}post_attn_norm") : h;
        var ffn = SubLayerOutput(b, FeedForward(b, ffnInput, p, slot.Layer, x), p + "mlp.out_norm.weight");
        return b.Add(b.Add(attnOut, x, $"{p}attn_residual"), ffn, $"{p}l_out");
    }

    // The residual sum of a sequential layer's sub-layer output and its input. With residual.norm_preserving (Beam) the i-th sum (i = 2 for the
    // first attention, counting both sub-layers of every layer) is output / sqrt(i) + residual · sqrt((i − 1) / i), which keeps the expected
    // norm of the stream when the sub-layer outputs are normalized. A sub-layer with learned residual_alpha / residual_beta weights [H] (Muse Spark)
    // sums alpha · residual + beta · output instead (output alone without residual_beta, Limite).
    private Value ResidualAdd(GraphBuilder b, Value output, Value residual, int i, string block, string name)
    {
        if (b.TryWeight(block + "residual_alpha") is { } alpha)
        {
            var scaledOutput = b.TryWeight(block + "residual_beta") is { } beta ? b.Mul(output, beta) : output;
            return b.Add(b.Mul(residual, alpha), scaledOutput, name);
        }

        return _hp.NormPreservingResidual
            ? b.Add(b.Scale(output, (float)(1.0 / Math.Sqrt(i))), b.Scale(residual, (float)Math.Sqrt((i - 1.0) / i)), name)
            : b.Add(output, residual, name);
    }

    // Norm in front of a sub-layer; models with post-norms only (OLMo 2) declare pre_norm = false. A bidirectional layer without its norm weight
    // has none (ModernBERT's first layer reads the normed embeddings directly).
    private Value PreNorm(GraphBuilder b, Value x, string weightName, string name)
        => _hp.PreNorm && (_hp.Causal || b.HasWeight(weightName)) ? _norm.Apply(b, x, weightName, _hp.Eps, name) : x;

    // Optional norm of a sub-layer's output (sandwich / post norms), then the residual-branch scale (muP).
    private Value SubLayerOutput(GraphBuilder b, Value output, string outNormWeight)
    {
        if (b.HasWeight(outNormWeight))
        {
            // post_norm.weight_first (Muse Spark): the output is scaled by the weight and then normalized.
            output = _hp.PostNormWeightFirst
                ? b.RmsNorm(b.Mul(output, b.Weight(outNormWeight)), null, _hp.PostNormEps)
                : _norm.Apply(b, output, outNormWeight, _hp.PostNormEps);
        }

        return _hp.ResidualScale != 1f ? b.Scale(output, _hp.ResidualScale) : output;
    }

    // The routed experts when the layer has a router and no separate expert branch (moe_norm), the dense MLP otherwise.
    private Value FeedForward(GraphBuilder b, Value h, string p, int il, Value layerInput)
        => b.HasWeight(p + "mlp.router.weight") && !b.HasWeight(p + "moe_norm.weight") ? MoeMlp(b, h, p, il, layerInput) : Mlp(b, h, p, il);

    private static bool HasFeedForward(GraphBuilder b, string p) => b.HasWeight(p + "mlp.up.weight") || b.HasWeight(p + "mlp.router.weight");

    // Gated per-layer-embedding contribution that ends a layer (see the DecoderAdapter remarks), gated by x.
    private Value PerLayerDelta(GraphBuilder b, Value x, Value perLayer, string p, int il)
    {
        var gated = b.Mul(ActOf(b, b.Linear(x, p + "per_layer.gate.weight"), p),
                          b.Slice(perLayer, 1, (long)il * _hp.PerLayerSize, _hp.PerLayerSize));
        return b.RmsNorm(b.Linear(gated, p + "per_layer.projection.weight"), b.Weight(p + "per_layer.norm.weight"), _hp.Eps);
    }

    // Per-layer embeddings: [T, L*P] (see the DecoderAdapter remarks).
    private Value PerLayerInputs(GraphBuilder b, Value x, Value? tokens)
    {
        int P = _hp.PerLayerSize;
        int L = _hp.NLayer;
        var proj = b.Scale(b.MatMul(x, b.Weight("per_layer.model_projection.weight")), 1f / MathF.Sqrt(_hp.NEmbd));
        proj = b.Reshape(b.RmsNorm(b.Reshape(proj, 0, L, P), b.Weight("per_layer.projection_norm.weight"), _hp.Eps), 0, L * P);
        if (tokens is null || !b.HasWeight("per_layer.embedding.weight"))
        {
            return proj;                       // embedding input or projection-only PLE (EmbeddingGemma 2): no token identity
        }

        var tok = b.Scale(b.Gather(b.Weight("per_layer.embedding.weight"), PerLayerTokens(b, tokens), "per_layer_tok"), MathF.Sqrt(P));
        return b.Scale(b.Add(proj, tok), 0.70710678f, 0, "per_layer_inputs");
    }

    // The per-layer table may have fewer rows than the vocabulary (Gemma 3n: vocab_size_per_layer_input, without the image and audio soft
    // tokens): ids past it read row 0, as in transformers (#614). Equal tables (GGUF files, Gemma 4) gather the ids directly.
    private static Value PerLayerTokens(GraphBuilder b, Value tokens)
    {
        var rows = b.Weight("per_layer.embedding.weight").Shape[0].Fixed;
        if (rows >= b.Weight("token_embedding.weight").Shape[0].Fixed)
        {
            return tokens;
        }

        var limit = b.Constant("per_layer_rows", DataType.I32, new Shape(1), BitConverter.GetBytes(checked((int)rows)));
        var first = b.Constant("per_layer_first_row", DataType.I32, new Shape(1), BitConverter.GetBytes(0));
        return b.Emit1("Where", [b.Binary("Less", tokens, limit), tokens, first], null, "per_layer_ids");
    }
}
