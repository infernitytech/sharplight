using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the cached decode graph of the canonical <c>latent_decoder</c> architecture (vocabulary on <see cref="LatentDecoderAdapter"/>).
/// The feed-forward blocks live in <c>LatentDecoderGraphBuilder.Mlp.cs</c>.
/// </summary>
internal sealed partial class LatentDecoderGraphBuilder
{
    private readonly ModelSource _src;
    private readonly LatentDecoderHyperParameters _hp;
    private readonly LatentAttention _attention;
    private readonly LatentAttention[] _attentions;   // per trunk layer: NoPE layers have no rotary dimensions (the whole head is non-rotary)
    private readonly bool _ssmax;
    private readonly ChannelDeltaAttention _delta;
    private readonly GatedDeltaNetAttention _gatedDelta;   // GigaChat4: Qwen3-Next-style Gated DeltaNet layers (scalar decay per value head)
    private readonly bool[] _gatedDeltaLayers;
    private readonly IMlpActivation _activation;
    private readonly StateDefinition?[] _caches;
    private readonly (StateDefinition Conv, StateDefinition State)?[] _deltaStates;
    private readonly bool _longRope;
    private readonly Func<string, WeightInfo?>? _draft;
    private readonly StateDefinition? _draftCache;
    private readonly SparseAttentionIndexer? _indexer;
    private readonly AttentionResiduals? _residuals;   // Kimi K3: block attention residuals instead of the running residual sum
    private readonly StateDefinition?[] _indexerCaches;
    private readonly StateDefinition?[] _indexerPositionCaches;   // M-RoPE value-pooled indexers: each row's rotary positions
    private Value? _previousSelection;   // while a graph is built: the last indexer selection, which layers without their own indexer reuse
    private Func<Value, Value>? _indexerRotate;   // while a graph is built: the indexer's rotary embedding
    private Value? _logPositions;   // while a graph is built: ln(pos + 1) of every row for the SSMax factors
    private Value? _slidingHeadIds;   // while a graph is built: the head indices of the sliding-window layers
    private Func<Value, Value>? _slidingRotate;   // while a graph is built: the rotary embedding of the sliding-window layers
    private readonly CompressedKvAttention? _compressedKv;   // DeepSeek-V4: windowed attention with compressed entries instead of the latent cache
    private readonly CompressedKvLayerStates?[] _compressedStates;
    private Value? _positions;   // while a graph is built: the row positions [T, 1] (the time axis with M-RoPE)
    private Value? _ropePositions;   // while a graph is built: the positions of the rotary embeddings ([T, 4] with M-RoPE sections)
    private Value? _tokens;   // while a graph is built: the token ids (null for the embeddings graph), for hash routing
    private Value? _groupIds;   // while a graph is built: the output group indices of compressed-KV attention
    private readonly EngramOptions? _engram;   // DeepSeek-V4.1: hashed n-gram memory read by some layers
    private readonly StateDefinition? _engramWindow;
    private Value? _engramIds;   // while a graph is built: the n-gram token window (null for the embeddings graph)
    private Value? _mediaMask;   // while the multimodal graph is built: 1 for the media rows [T, 1], which have no token for the Engram memory
    private Value? _laggedPre;   // while a graph is built: the collapse weights of the last module (lagged hyper-connections)
    private CompressedKvShared? _compressedShared;   // while a graph is built: caches and selections shared across layers
    private readonly float _steeringScale;   // Raon-1: the default reasoning effort's factor of the layers' steering vectors (mlp.steering)
    private Value? _steeringRows;   // while a graph is built: the per-row steering factors [T, 1] (InputRole.SteeringScale), null without
    private Value? _perLayer;   // while a graph is built: the per-layer inputs [T, L·P] (Raon-1 nano's PLE), null without them
    private readonly int[] _taps;   // layers whose inputs the token graphs export (a DFlash drafter's features; the layer count: the final hidden state)
    private Dictionary<int, Value>? _tapValues;   // while a graph is built: the tapped layer inputs

    /// <summary>
    /// The context length above which the graphs take the long RoPE frequency factors (the original context), or 0 when the model has none.
    /// </summary>
    public int LongRopeThreshold { get; }

    /// <summary>Whether the graphs take the long RoPE frequency factors.</summary>
    public bool LongRope => _longRope;

    /// <summary>Creates the builder and the latent cache state of every layer.</summary>
    /// <param name="source">The model source.</param>
    /// <param name="options">The adapter options.</param>
    /// <param name="hyperParameters">The hyper-parameters read from <paramref name="source"/>.</param>
    /// <param name="taps">
    /// Layers whose inputs the token graphs also output, concatenated, as <see cref="DflashDraftHead.TapsOutput"/> (the layer count: the final
    /// hidden state before the output norm), for a separate DFlash drafter, which then replaces the NextN head; null: none. Only with the plain
    /// residual sum (no hyper-connections or attention residuals).
    /// </param>
    /// <exception cref="InvalidDataException">A tapped layer is outside the trunk, or the model's residual is not a single stream.</exception>
    public LatentDecoderGraphBuilder(ModelSource source, AdapterOptions options, LatentDecoderHyperParameters hyperParameters, int[]? taps = null)
    {
        _src = source;
        _hp = hyperParameters;
        _taps = taps ?? [];
        if (_taps.Any(il => il < 0 || il > _hp.LayerCount) || (_taps.Length > 0 && _hp.HyperConnections is not null))
        {
            throw new InvalidDataException($"latent_decoder: cannot export the inputs of layers {string.Join(", ", _taps)} ({_hp.LayerCount} layers).");
        }

        _attention = new LatentAttention(_hp.Attention);
        var nope = new LatentAttention(_hp.Attention with { NopeDims = _hp.Attention.NopeDims + _hp.Attention.RopeDims, RopeDims = 0 });
        var sliding = new LatentAttention(_hp.SlidingAttention);
        _attentions = [.. Enumerable.Range(0, _hp.LayerCount).Select(il => _hp.IsSliding(il) ? sliding : _hp.HasRope(il) ? _attention : nope)];
        _ssmax = Enumerable.Range(0, _hp.LayerCount).Any(il => _src.Weight($"layers.{il}.attention.ssmax.weight") is not null);
        _activation = MlpActivations.Create(_hp.Activation, _src);
        int originalContext = _src.Arch("rope.original_context_length", 0);
        int runtimeContext = options.ContextLength > 0 ? options.ContextLength : _hp.ContextLength;
        _longRope = originalContext > 0 && runtimeContext > originalContext;
        LongRopeThreshold = originalContext > 0 && _src.Weight("rope.freq_factors_long") is not null ? originalContext : 0;
        // Delta-attention layers (Kimi-Linear, Ling 3) keep a convolution window and a recurrent state instead of a latent cache.
        _delta = new ChannelDeltaAttention(_src);
        _residuals = AttentionResiduals.Read(_src, _hp.Eps);
        if (_taps.Length > 0 && _residuals is not null)
        {
            throw new InvalidDataException("latent_decoder: a drafter cannot read the layer inputs of a model with attention residuals.");
        }

        _steeringScale = _src.Arch("mlp.steering_scale", 0f);
        Efforts = Enumerable.Range(0, _hp.LayerCount).Any(il => _src.Weight($"layers.{il}.mlp.steering") is not null) ? ReadEfforts(_src) : null;
        _gatedDelta = new GatedDeltaNetAttention(_src);
        _gatedDeltaLayers = [.. Enumerable.Range(0, _hp.LayerCount).Select(il => GatedDeltaNetAttention.IsPresent(_src.Weight, $"layers.{il}."))];
        _deltaStates = [.. Enumerable.Range(0, _hp.LayerCount).Select(il => _gatedDeltaLayers[il] ? _gatedDelta.DefineStates($"layers.{il}", options.RecurrentStateType, options.WindowType)
            : ChannelDeltaAttention.IsPresent(_src.Weight, $"layers.{il}.") ? _delta.DefineStates($"layers.{il}", options.WindowType) : ((StateDefinition, StateDefinition)?)null)];
        _caches = new StateDefinition?[_hp.LayerCount];
        _engram = _hp.HyperConnections is null ? null : EngramOptions.Read(_src);
        _engramWindow = _engram is null ? null : EngramMemory.WindowState(_engram);
        _compressedStates = new CompressedKvLayerStates?[_hp.LayerCount];
        if (_hp.CompressedKv is { } compressedKv)
        {
            _compressedKv = new CompressedKvAttention(compressedKv, _hp.Attention.Heads, _hp.Attention.RopeDims, _hp.Eps);
            for (int il = 0; il < _hp.LayerCount; il++)
            {
                _compressedStates[il] = _compressedKv.CreateStates(_src.Weight, $"layers.{il}.", $"layers.{il}", il, options.KvCacheType, _compressedStates);
            }
        }

        for (int il = 0; il < _hp.LayerCount && _compressedKv is null; il++)
        {
            // Layers without their own key-value projection (Mistral Large 4) attend the cache of their source layer.
            int kvSource = _hp.KvSourceOf(il);
            _caches[il] = _deltaStates[il] is not null ? null
                : kvSource != il ? _caches[kvSource] : _attentions[il].CreateCache($"layers.{il}", options.KvCacheType);
        }

        // DSA indexer: only when the context exceeds its budget (below it every row keeps every visible position, the dense attention).
        if (_hp.Indexer is { } indexer && runtimeContext > indexer.TokenBudget && _compressedKv is null)
        {
            _indexer = new SparseAttentionIndexer(indexer);
        }

        _indexerCaches = [.. Enumerable.Range(0, _hp.LayerCount).Select(il => _indexer is not null && _caches[il] is not null && _compressedKv is null
            && SparseAttentionIndexer.IsPresent(_src.Weight, $"layers.{il}.")
                ? _indexer.CreateKeyCache(_src.Weight, $"layers.{il}.", $"layers.{il}", options.KvCacheType)
                : null)];
        _indexerPositionCaches = [.. Enumerable.Range(0, _hp.LayerCount).Select(il => _indexerCaches[il] is not null
            && _indexer!.NeedsPositionCache(_src.Weight, $"layers.{il}.", IndexerRopeDims(il), _hp.Sections)
                ? SparseAttentionIndexer.CreatePositionCache($"layers.{il}")
                : null)];
        // The NextN draft head (DeepSeek-V3: one MTP layer after the trunk's, see MtpDraftHead.FirstNextnModule) with its own cache;
        // not with hyper-connections (the hidden state is several residual streams).
        // Not with two attention geometries either (dots.3's NextN layer has the sliding one, which llama.cpp does not run).
        // Not with attention residuals either (the draft layer's residual would need the trunk's banked checkpoints).
        // Raon-1 nano's MTP block is the exception: one layer on fresh chart-mixed streams of its own input (see DraftLayer).
        bool draftStreams = _hp.HyperConnections is null || _hp.HyperConnections is { ChartMixing: true, LaggedCollapse: false };
        // Not with M-RoPE either (the draft graph has one position axis).
        // A separate drafter (taps) replaces it.
        _draft = draftStreams && _residuals is null && _hp.SlidingLayers.Length == 0 && _hp.Sections.Length == 0 && _taps.Length == 0
            ? MtpDraftHead.FirstNextnModule(_src.Weight) : null;
        if (_draft is not null)
        {
            _draftCache = _attention.CreateCache("mtp.layers.0", options.KvCacheType);
        }

        // Hash-routed experts and per-layer embeddings need the token ids, which the embeddings graph does not have.
        IncludeEmbeddingsGraph = options.IncludeAuxiliaryGraphs && _hp.PerLayerSize == 0
            && !Enumerable.Range(0, _hp.LayerCount).Any(il => _src.Weight($"layers.{il}.mlp.router.token_experts") is not null);
    }

    /// <summary>The persistent states (one latent cache per layer, and the draft layer's).</summary>
    public List<StateDefinition> States
    {
        get
        {
            var states = new List<StateDefinition>();
            for (int il = 0; il < _hp.LayerCount; il++)
            {
                if (_compressedStates[il] is { } compressed)
                {
                    states.AddRange(compressed.All());
                    continue;
                }

                if (_deltaStates[il] is { } delta)
                {
                    states.Add(delta.Conv);
                    states.Add(delta.State);
                }
                else if (_hp.KvSourceOf(il) == il)
                {
                    states.Add(_caches[il]!);
                }

                if (_indexerCaches[il] is { } keys)
                {
                    states.Add(keys);
                }

                if (_indexerPositionCaches[il] is { } indexerPositions)
                {
                    states.Add(indexerPositions);
                }
            }

            if (_draftCache is not null)
            {
                states.Add(_draftCache);
            }

            if (_engramWindow is not null)
            {
                states.Add(_engramWindow);
            }

            return states;
        }
    }

    /// <summary>
    /// The reasoning efforts the layers' steering vectors scale by (Raon-1); the token graphs then take the per-row factor as
    /// <see cref="InputRole.SteeringScale"/>. Null without steering vectors or efforts (a model steered by <c>mlp.steering_scale</c> alone
    /// keeps that constant factor).
    /// </summary>
    public ReasoningEffortSteering? Efforts { get; }

    /// <summary>The <c>reasoning_effort.{names,scales,default}</c> metadata of <paramref name="src"/>; null when it is absent.</summary>
    private static ReasoningEffortSteering? ReadEfforts(ModelSource src)
    {
        if (!src.Metadata.TryGetValue($"{src.Architecture}.reasoning_effort.names", out var n) || n is not Array names
            || !src.Metadata.TryGetValue($"{src.Architecture}.reasoning_effort.scales", out var s) || s is not Array scales
            || src.Arch<string?>("reasoning_effort.default", null) is not { } defaultEffort)
        {
            return null;
        }

        return new ReasoningEffortSteering(
            [.. names.Cast<object>().Select(o => Convert.ToString(o, System.Globalization.CultureInfo.InvariantCulture) ?? "")],
            [.. scales.Cast<object>().Select(o => Convert.ToSingle(o, System.Globalization.CultureInfo.InvariantCulture))], defaultEffort);
    }

    /// <summary>Whether the model has a NextN draft head (<see cref="WellKnown.DraftGraph"/>).</summary>
    public bool HasDraftHead => _draft is not null;

    private bool IncludeEmbeddingsGraph { get; }

    /// <summary>
    /// Builds the graphs: token decode, the draft head when the model has one, with auxiliary graphs decode from embeddings and, with
    /// <paramref name="multimodal"/>, <see cref="WellKnown.DecodeMultimodalGraph"/> (token or media embedding per prompt row).
    /// </summary>
    public Dictionary<string, ComputeGraph> BuildGraphs(bool multimodal = false)
    {
        var graphs = new Dictionary<string, ComputeGraph> { [WellKnown.DecodeGraph] = Build(WellKnown.DecodeGraph, embeddingsInput: false) };
        _tokens = null;
        _steeringRows = null;
        if (_draft is not null)
        {
            graphs[WellKnown.DraftGraph] = MtpDraftHead.Build(_draft, _hp.HiddenSize, positionAxes: 1, _hp.Eps, layers: 1,
                (b, x, j, positions) =>
                {
                    _logPositions = _ssmax ? ScalableSoftmax.LogPositions(b, positions) : null;
                    return DraftLayer(b, x, j, LatentAttention.HeadIndices(b, positions, _hp.Attention.Heads), Rotation(b, positions),
                        Temperature(b, positions));
                },
                chainNormalized: true, normGateScale: _hp.NormGateScale, logitSoftCap: _hp.FinalSoftCap);
        }

        if (IncludeEmbeddingsGraph)
        {
            graphs["decode_embeddings"] = Build("decode_embeddings", embeddingsInput: true);
        }

        if (multimodal)
        {
            graphs[WellKnown.DecodeMultimodalGraph] = Build(WellKnown.DecodeMultimodalGraph, embeddingsInput: false, mixed: true);
            _tokens = null;
        }

        return graphs;
    }

    private ComputeGraph Build(string name, bool embeddingsInput, bool mixed = false)
    {
        var b = new GraphBuilder(name, _src.Weight);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        Value x;
        _perLayer = null;
        _mediaMask = null;
        using (b.Group("input"))
        {
            if (embeddingsInput)
            {
                x = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(T, _hp.HiddenSize));
            }
            else
            {
                var tokens = b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T));
                _tokens = tokens;
                x = b.Gather(b.Weight("token_embedding.weight"), tokens, "inp_embd");
                if (_hp.EmbeddingScale != 1f)
                {
                    x = b.Scale(x, _hp.EmbeddingScale);
                }

                if (mixed)
                {
                    // Rows are token embeddings or media embeddings: x = mask ? emb : tok (the media rows replace the scaled token rows).
                    var emb = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(T, _hp.HiddenSize));
                    var mask = b.Input("embedding_mask", InputRole.EmbeddingMask, DataType.F32, new Shape(T, 1));
                    x = MediaRows.Replace(b, x, emb, mask, "inp_mixed");
                    _mediaMask = mask;
                }

                if (_hp.PerLayerSize > 0)
                {
                    _perLayer = PerLayerInputs(b, x, tokens);
                }
            }
        }

        // M-RoPE (Hunyuan v4 Flash's image rows): positions [T, 4] (time, row, column, extra) feed the rotary embeddings, every other
        // position-dependent part reads the time axis.
        var positionInput = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, _hp.PositionAxes));
        var positions = _hp.PositionAxes == 1 ? positionInput : b.Slice(positionInput, 1, 0, 1, "time_positions");
        _ropePositions = _hp.PositionAxes == 1 ? positionInput
            : _hp.RopeSectionsExtraIsTime ? b.Concat(1, b.Slice(positionInput, 1, 0, 3), positions)
            : positionInput;
        var outRows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
        // Token graphs steer every row by its sequence's reasoning effort; the embeddings graph keeps the default effort's factor.
        _steeringRows = Efforts is not null && !embeddingsInput
            ? b.Input("steering_scale", InputRole.SteeringScale, DataType.F32, new Shape(T, 1))
            : null;
        _positions = positions;
        _groupIds = _compressedKv is null ? null : LatentAttention.HeadIndices(b, positions, _compressedKv.Options.OutputGroups, "_groups");
        var headIds = LatentAttention.HeadIndices(b, positions, _hp.Attention.Heads);
        var rotate = Rotation(b, _ropePositions);
        var temperature = Temperature(b, positions);
        _previousSelection = null;
        _indexerRotate = _indexer is null ? null : IndexerRotation(b, _ropePositions);
        _residuals?.Reset();
        _logPositions = _ssmax ? ScalableSoftmax.LogPositions(b, positions) : null;
        _slidingHeadIds = _hp.SlidingAttention.Heads == _hp.Attention.Heads ? headIds : LatentAttention.HeadIndices(b, positions, _hp.SlidingAttention.Heads, "_sliding");
        _slidingRotate = _hp.SlidingLayers.Length == 0 ? null : RopeOf(b, _ropePositions, _hp.RopeStyle, 1f, _hp.SlidingRopeBase, "rope.freq_factors_sliding");
        _laggedPre = null;
        _compressedShared = _compressedKv is null ? null : new CompressedKvShared();
        _engramIds = _engram is not null && !embeddingsInput ? EngramMemory.Window(b, _tokens!, _engram, b.State(_engramWindow!), _mediaMask) : null;
        if (_hp.HyperConnections is { } hc)
        {
            x = StreamHyperConnections.Expand(b, x, hc.Streams);
        }

        _tapValues = _taps.Length > 0 ? [] : null;
        for (int il = 0; il < _hp.LayerCount; il++)
        {
            using var _ = b.Group($"layers.{il}");
            _tapValues?.TryAdd(il, x);
            x = Layer(b, x, $"layers.{il}.", il, headIds, rotate, temperature);
        }

        _tapValues?.TryAdd(_hp.LayerCount, x);

        using (b.Group("output"))
        {
            if (_residuals is not null)
            {
                x = _residuals.Mix(b, x, "output_res.score.weight", _hp.HiddenSize, "output_res");
            }

            if (_hp.HyperConnections is { } streams)
            {
                // A learned head collapses the streams with its own weights; without one (GLM-5.3-Flash) they are averaged.
                // Lagged collapse weights (DeepSeek-V4.1): the last module's collapse the final streams.
                x = streams.LaggedCollapse ? StreamHyperConnections.Apply(b, x, _laggedPre!, streams, _hp.HiddenSize, "output_hc.output")
                    : b.HasWeight("output_hc.fn.weight")
                    ? StreamHyperConnections.Head(b, x, "output_hc.", streams, _hp.HiddenSize)
                    : StreamHyperConnections.Mean(b, x, streams.Streams, _hp.HiddenSize);
            }

            var hidden = Norm(b, x, "output_norm.weight", "result_norm");
            var rows = b.Gather(hidden, outRows, "selected_rows");
            if (_hp.LogitScale != 1f)
            {
                rows = b.Scale(rows, _hp.LogitScale);
            }

            var head = b.TryWeight("lm_head.weight") ?? b.Weight("token_embedding.weight");
            var logits = b.MatMul(rows, head, "logits");
            if (_hp.FinalSoftCap > 0f)
            {
                logits = b.Scale(b.Unary("Tanh", b.Scale(logits, 1f / _hp.FinalSoftCap)), _hp.FinalSoftCap, 0f, "logits_capped");
            }

            b.Output("logits", logits);
            b.Output("hidden", hidden);
            if (_tapValues is not null)
            {
                b.Output(DflashDraftHead.TapsOutput, b.Concat(1, [.. _taps.Select(il => _tapValues[il])]));
            }
        }

        _tapValues = null;
        return b.Build();
    }

    // One decoder layer: weights below p; il is the trunk layer (its latent cache or delta-attention states), -1 the draft layer.
    private Value Layer(GraphBuilder b, Value x, string p, int il, Value headIds, Func<Value, Value> rotate, Value? temperature)
    {
        if (_hp.HyperConnections is { } hc)
        {
            return HyperConnectedLayer(b, x, p, il, headIds, rotate, temperature, hc);
        }

        if (_residuals is not null && il >= 0)
        {
            return ResidualAttentionLayer(b, x, p, il, headIds, rotate, temperature, _residuals);
        }

        var h = Norm(b, x, p + "input_norm.weight", $"{p}attn_norm");
        var attention = PostNorm(b, Mixer(b, h, p, il, headIds, rotate, temperature), p + "attention.");
        x = b.Add(ResidualBranch(b, attention), x, $"{p}attn_residual");

        h = Norm(b, x, p + "post_attention_norm.weight", $"{p}post_attn_norm");
        var ffn = PostNorm(b, FeedForward(b, h, p), p + "mlp.");
        return AddPerLayerInput(b, b.Add(ResidualBranch(b, ffn), x, $"{p}l_out"), p, il, 1);
    }

    // The token mixer of a layer: delta attention for a trunk layer that has it, latent attention otherwise (sparse with an indexer; the draft
    // layer attends densely: its proposals are verified by the trunk).
    private Value Mixer(GraphBuilder b, Value h, string p, int il, Value headIds, Func<Value, Value> rotate, Value? temperature)
    {
        if (il >= 0 && _deltaStates[il] is { } delta)
        {
            return _gatedDeltaLayers[il] ? _gatedDelta.Build(b, h, p, delta.Conv, delta.State) : _delta.Build(b, h, p, delta.Conv, delta.State);
        }

        if (il >= 0 && _compressedStates[il] is { } compressed)
        {
            // Sliding-only layers rotate with the main rope, layers with compressed entries with the compressed one.
            bool main = _compressedKv!.Options.Ratios[il] == 0;
            var rope = RopeAt(b, main ? _hp.RopeBase : _compressedKv.Options.CompressedRopeBase, main ? "rope.freq_factors" : "rope.freq_factors_compressed");
            return _compressedKv.Build(b, h, p, il, compressed, _positions!, _groupIds!, rope, _compressedShared!);
        }

        if (il >= 0 && _hp.IsSliding(il))
        {
            // Sliding-window layers (dots.3): their own geometry and rope base, dense attention over the window.
            return _attentions[il].Build(b, h, p, _caches[il]!, _slidingHeadIds!, _slidingRotate!, temperature, null, _logPositions);
        }

        var attention = il < 0 ? _attention : _attentions[il];
        return attention.Build(b, h, p, il < 0 ? _draftCache! : _caches[il]!, headIds, rotate, temperature, il < 0 ? null : Selection(b, h, p, il), _logPositions);
    }

    /// <summary>
    /// The selection of a trunk layer's sparse attention: its own indexer's, or the previous indexed layer's when it has none (Hunyuan v4's
    /// shared layers); null without an indexer.
    /// </summary>
    private Func<Value, Value>? Selection(GraphBuilder b, Value h, string p, int il)
    {
        if (_indexer is null)
        {
            return null;
        }

        if (_indexerCaches[il] is { } keys)
        {
            int ropeDims = IndexerRopeDims(il);
            var mrope = _indexerPositionCaches[il] is { } positionCache
                ? (positionCache, _ropePositions!, _hp.Sections, _hp.RopeSectionsInterleaved)
                : ((StateDefinition, Value, int[], bool)?)null;
            return queryInput => _previousSelection = _indexer.Select(b, h, queryInput, p, keys, ropeDims, _indexerRotate!, _logPositions, _hp.RopeBase, mrope);
        }

        return _ => _previousSelection ?? throw new InvalidDataException($"latent_decoder: layer {il} reuses an indexer selection, but no earlier layer has an indexer.");
    }

    // An indexer without rotary embedding (Kimi K3.1) scores the whole rows as they are.
    private int IndexerRopeDims(int il) => _indexer!.Options.RopeStyle == "none" ? 0 : _attentions[il].Parameters.RopeDims;

    // The layer on hyper-connected residual streams [T, N·H] (StreamHyperConnections modules attention_hc / mlp_hc around the sub-layers).
    private Value HyperConnectedLayer(GraphBuilder b, Value x, string p, int il, Value headIds, Func<Value, Value> rotate, Value? temperature,
        StreamHyperConnectionOptions hc)
    {
        if (il >= 0 && _engramIds is not null && _engram!.ModuleOf(il) is int module and >= 0)
        {
            x = EngramMemory.Build(b, _engramIds, x, p, module, _engram, hc.Streams, _hp.HiddenSize, _hp.Eps, _mediaMask);
        }

        if (hc.LaggedCollapse)
        {
            return LaggedHyperConnectedLayer(b, x, p, il, headIds, rotate, temperature, hc);
        }

        var (input, post, mixing) = StreamHyperConnections.Collapse(b, x, p + "attention_hc.", hc, _hp.HiddenSize);
        var h = Norm(b, input, p + "input_norm.weight", $"{p}attn_norm");
        var attention = PostNorm(b, Mixer(b, h, p, il, headIds, rotate, temperature), p + "attention.");
        x = StreamHyperConnections.Merge(b, x, ResidualBranch(b, attention), post, mixing, hc, _hp.HiddenSize, $"{p}attn_residual");

        (input, post, mixing) = StreamHyperConnections.Collapse(b, x, p + "mlp_hc.", hc, _hp.HiddenSize);
        h = Norm(b, input, p + "post_attention_norm.weight", $"{p}post_attn_norm");
        var ffn = PostNorm(b, FeedForward(b, h, p), p + "mlp.");
        x = StreamHyperConnections.Merge(b, x, ResidualBranch(b, ffn), post, mixing, hc, _hp.HiddenSize, $"{p}l_out");
        return AddPerLayerInput(b, x, p, il, hc.Streams);
    }

    // The layer on single-pass hyper-connections (DeepSeek-V4.1): each module's collapse weights, computed from its block's input, collapse the
    // next block's input (the attention's from the previous layer's FFN module, the first layer's attention reads stream 0).
    private Value LaggedHyperConnectedLayer(GraphBuilder b, Value x, string p, int il, Value headIds, Func<Value, Value> rotate, Value? temperature,
        StreamHyperConnectionOptions hc)
    {
        int hidden = _hp.HiddenSize;
        var (attentionPre, post, mixing) = StreamHyperConnections.Weigh(b, x, p + "attention_hc.", hc);
        var input = _laggedPre is null ? StreamHyperConnections.Stream(b, x, 0, hidden)
            : StreamHyperConnections.Apply(b, x, _laggedPre, hc, hidden, $"{p}attention_hc.input");
        var h = Norm(b, input, p + "input_norm.weight", $"{p}attn_norm");
        var attention = Mixer(b, h, p, il, headIds, rotate, temperature);
        x = StreamHyperConnections.Merge(b, x, ResidualBranch(b, attention), post, mixing, hc, hidden, $"{p}attn_residual");

        (_laggedPre, post, mixing) = StreamHyperConnections.Weigh(b, x, p + "mlp_hc.", hc);
        h = Norm(b, StreamHyperConnections.Apply(b, x, attentionPre, hc, hidden, $"{p}mlp_hc.input"), p + "post_attention_norm.weight",
            $"{p}post_attn_norm");
        var ffn = FeedForward(b, h, p);
        return StreamHyperConnections.Merge(b, x, ResidualBranch(b, ffn), post, mixing, hc, hidden, $"{p}l_out");
    }

    // The layer with block attention residuals: x is the running sum of the current block; each sub-layer reads the mix of the banked
    // checkpoints and that sum, and a layer that starts a block banks its input and restarts the sum from its mixer's output.
    private Value ResidualAttentionLayer(GraphBuilder b, Value x, string p, int il, Value headIds, Func<Value, Value> rotate, Value? temperature,
        AttentionResiduals residuals)
    {
        var input = residuals.Mix(b, x, p + "attention_res.score.weight", _hp.HiddenSize, $"{p}attn_res");
        bool restart = residuals.StartsBlock(il);
        if (restart)
        {
            residuals.Push(b, x, _hp.HiddenSize);
        }

        var h = Norm(b, input, p + "input_norm.weight", $"{p}attn_norm");
        var attention = ResidualBranch(b, Mixer(b, h, p, il, headIds, rotate, temperature));
        x = restart ? attention : b.Add(attention, x, $"{p}attn_residual");

        input = residuals.Mix(b, x, p + "mlp_res.score.weight", _hp.HiddenSize, $"{p}mlp_res");
        h = Norm(b, input, p + "post_attention_norm.weight", $"{p}post_attn_norm");
        var ffn = FeedForward(b, h, p);
        return b.Add(ResidualBranch(b, ffn), x, $"{p}l_out");
    }

    /// <summary>The query temperature of every row (Mistral 4 / Mistral Large 3), or null when the model has none.</summary>
    private Value? Temperature(GraphBuilder b, Value positions)
        => _hp.TemperatureScale == 0f ? null : AttentionTemperature.Build(b, positions, _hp.TemperatureScale, _hp.TemperatureLength);

    // Sandwich norms (Hunyuan v4 Flash, GigaChat4): a sub-layer's output is RMS-normalized by <block>out_norm.weight when the layer has one.
    private Value PostNorm(GraphBuilder b, Value branch, string block)
        => b.HasWeight(block + "out_norm.weight") ? Norm(b, branch, block + "out_norm.weight", $"{block}out_norm") : branch;

    // An RMS norm of the decoder by its weight name, gated when the norm has gate weights (GigaChat4, see GatedRmsNorm).
    private Value Norm(GraphBuilder b, Value x, string weightName, string name) => GatedRmsNorm.Apply(b, x, weightName, _hp.Eps, _hp.NormGateScale, name);

    private Value ResidualBranch(GraphBuilder b, Value branch) => _hp.ResidualScale == 1f ? branch : b.Scale(branch, _hp.ResidualScale);

    /// <summary>The rotary embedding of the rope parts ([T, heads, rope_dim]), with the frequency factors the context selects.</summary>
    private Func<Value, Value> Rotation(GraphBuilder b, Value positions)
    {
        if (_hp.RopeStyle == "none")
        {
            return t => t;   // no positional rotation (Kimi-Linear's latent attention)
        }

        return RopeOf(b, positions, _hp.RopeStyle, 1f);
    }

    /// <summary>The indexer's rotary embedding: the attention's frequencies and magnitude with the indexer's pairing style.</summary>
    private Func<Value, Value> IndexerRotation(GraphBuilder b, Value positions)
        => _indexer!.Options.RopeStyle == "none" ? t => t : RopeOf(b, positions, _indexer.Options.RopeStyle, _hp.Attention.RopeMagnitude);

    /// <summary>The model's rotary embedding of the rope parts at given positions, with a base and optional frequency factors.</summary>
    private Func<Value, Value, Value> RopeAt(GraphBuilder b, float ropeBase, string factorsName)
    {
        var factors = b.TryWeight(factorsName);
        var attributes = Attributes.From(("dims", _hp.Attention.RopeDims), ("base", ropeBase), ("style", _hp.RopeStyle));
        return (t, positions) => b.Emit1("Rope", factors is null ? [t, positions] : [t, positions, factors], attributes);
    }

    private Func<Value, Value> RopeOf(GraphBuilder b, Value positions, string style, float magnitude, float? ropeBase = null,
        string factorsName = "rope.freq_factors")
    {
        var factors = b.TryWeight(factorsName);
        if (_longRope && b.TryWeight("rope.freq_factors_long") is { } longFactors)
        {
            factors = longFactors;
        }

        var attributes = Attributes.From(("dims", _hp.Attention.RopeDims), ("base", ropeBase ?? _hp.RopeBase), ("style", style));
        if (_hp.Sections.Length > 0 && positions.Rank == 2 && positions.Shape[-1].Fixed == DecoderHyperParameters.MRopeAxes)
        {
            attributes = attributes.With("sections", _hp.Sections).With("interleaved", _hp.RopeSectionsInterleaved);
        }

        if (magnitude != 1f)
        {
            attributes = attributes.With("attn_factor", magnitude);
        }

        return t => b.Emit1("Rope", factors is null ? [t, positions] : [t, positions, factors], attributes);
    }
}
