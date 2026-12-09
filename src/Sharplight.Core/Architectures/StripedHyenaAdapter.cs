using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// StripedHyena (canonical arch <c>striped_hyena</c>; Together's StripedHyena, Evo 1 DNA models, and StripedHyena 2, Evo 2): a stack of pre-norm
/// residual blocks whose mixer is, per layer, a Hyena operator with a modal long filter (<c>hyena</c>; Evo 2's HCL), a Hyena operator with an
/// explicit FIR filter (<c>hyena_fir</c>; Evo 2's HCS / HCM) or rotary multi-head attention (<c>attention</c>), each followed by a gated MLP.
/// </summary>
/// <remarks>
/// <para>
/// Hyena operator on the normalized input h: <c>z = conv₃(h·W_inᵀ + b_in)</c> (a causal depthwise convolution of 3 taps with bias over the 3·hidden
/// projections), split into <c>x2 | x1 | v</c>; <c>u = x1·v</c>; <c>y = (Σₖ h[k]·u[t−k] + D·u)·x2</c>, with the long filter in modal form
/// <c>h[k] = Re Σₙ r[c,n]·p[c,n]^k</c>, run as its recurrence (<c>ModalScan</c>: one complex state per channel and pole, the same for prefill and
/// decode); then the output projection (with bias). <c>hyena_fir</c> replaces the modal filter by a per-channel causal FIR filter of K taps
/// (<c>y = Σₖ f[c,k]·u[t−K+1+k]</c>, <c>CausalConv1d</c> with its own window state) plus <c>D·u</c> when <c>hyena.d</c> exists. Attention: fused
/// q / k / v projection (bias optional), NeoX rotary over the whole head with a linear position scale (<c>rope.freq_scale</c> = 1 / scaling factor:
/// evo-1-131k-base, Evo 2 1M) and optional per-frequency divisors (<c>attention.rope_factors</c>: Evo 2 rotates with its stored bf16
/// frequencies), causal softmax attention, output projection with bias. MLP: <c>down(act(gate(x))·up(x))</c>, the activation per layer
/// (<c>mlp.activations</c>, "identity" for none: Evo 2 activates only layer 0). Norms: <c>x / (‖x‖/√d + eps)·w</c> (the eps outside the root,
/// as the remote code's RMSNorm). Output: the final norm and the token embeddings (tied). Biases of the input projection and the short filter
/// are optional (Evo 2 has none).
/// </para>
/// <para>
/// Hyper-parameters (<c>striped_hyena.*</c>): <c>layer_count</c>, <c>hidden_size</c>, <c>norm_eps</c>, <c>block_kinds</c> (string[layer_count]: "hyena" |
/// "hyena_fir" | "attention"), <c>attention.head_count</c>, <c>rope.base</c>, <c>rope.freq_scale</c> (default 1), <c>hyena.short_filter_length</c>
/// (default 3), <c>mlp.activation</c> ("gelu" default, "silu"), <c>mlp.activations</c> (string[layer_count], optional: per-layer activation names,
/// "identity" = none; overrides <c>mlp.activation</c>), <c>context_length</c>.
/// Weights: <c>token_embedding.weight</c> [V, H], <c>output_norm.weight</c>, <c>lm_head.weight</c> (optional, tied otherwise); per layer
/// <c>layers.{i}.input_norm.weight</c>, <c>layers.{i}.post_norm.weight</c>, <c>mlp.{gate,up,down}.weight</c> and
/// </para>
/// <list type="bullet">
/// <item><c>hyena</c>: <c>hyena.in.weight</c> [3H, H] and optional <c>hyena.in.bias</c> [3H] (rows x2 | x1 | v), <c>hyena.conv.weight</c> [3H, K]
/// f32, optional <c>hyena.conv.bias</c> [3H] f32, <c>hyena.d</c> [H] f32, <c>hyena.poles</c> / <c>hyena.residues</c> [H, N, 2] f32 (complex as
/// (re, im)), <c>hyena.out.weight</c> [H, H], <c>hyena.out.bias</c> [H].</item>
/// <item><c>hyena_fir</c>: as <c>hyena</c>, with <c>hyena.filter.weight</c> [H, K] f32 (tap K−1 multiplies the current row) and optional
/// <c>hyena.d</c> instead of the poles and residues.</item>
/// <item><c>attention</c>: <c>attention.qkv.weight</c> [3H, H] and optional <c>attention.qkv.bias</c> (rows q | k | v), <c>attention.o.weight</c>,
/// <c>attention.o.bias</c>, optional <c>attention.rope_factors</c> [head_dim / 2] f32 (the <c>Rope</c> op's per-frequency divisors).</item>
/// </list>
/// </remarks>
internal sealed class StripedHyenaAdapter : IModelAdapter
{
    /// <inheritdoc/>
    public string Name => "StripedHyena (Hyena / attention hybrid)";
    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => ["striped_hyena"];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int nLayer = src.Arch<int>("layer_count");
        int nEmbd = src.Arch<int>("hidden_size");
        float eps = src.Arch("norm_eps", 1e-6f);
        var kinds = src.Arch<string[]>("block_kinds");
        if (kinds.Length != nLayer)
        {
            throw new InvalidDataException("striped_hyena: block_kinds must have layer_count entries.");
        }

        int nHead = src.Arch("attention.head_count", 0);
        int headDim = nHead > 0 ? nEmbd / nHead : 0;
        float ropeBase = src.Arch("rope.base", 10000f);
        float freqScale = src.Arch("rope.freq_scale", 1f);
        int shortFilter = src.Arch("hyena.short_filter_length", 3);
        string activation = src.Arch("mlp.activation", "gelu");
        var activations = src.Has($"{src.Architecture}.mlp.activations") ? src.Arch<string[]>("mlp.activations") : Enumerable.Repeat(activation, nLayer).ToArray();
        if (activations.Length != nLayer)
        {
            throw new InvalidDataException("striped_hyena: mlp.activations must have layer_count entries.");
        }

        var acts = activations.Select(a => a == "identity" ? null : MlpActivations.Create(a)).ToArray();
        var embedding = src.Weight("token_embedding.weight")!.Shape;
        int vocab = embedding[0].IsSymbolic ? 0 : (int)embedding[0].Fixed;

        // The short-filter and FIR windows stay f32 whatever options.RecurrentStateType says (#2455, docs/benchmarks/2455.md): a 16-bit
        // window rounds every row's conv input, also in prefill, where the window costs nothing — and DNA models mostly score long
        // prefills (tiny-random-evo / -evo2 with bf16 windows: log-likelihood error per token 6e-5 / 2e-4 -> 1.1e-2 against the remote
        // code). The gain would be in many-row decode steps only (a 128-tap window at 64 rows: -27 % per launch on an Apple M6).
        var states = new List<StateDefinition>();
        var kCache = new Dictionary<int, StateDefinition>();
        var vCache = new Dictionary<int, StateDefinition>();
        var convState = new Dictionary<int, StateDefinition>();
        var modalState = new Dictionary<int, StateDefinition>();
        var firState = new Dictionary<int, StateDefinition>();
        for (int il = 0; il < nLayer; il++)
        {
            string g = $"layers.{il}";
            switch (kinds[il])
            {
                case "hyena":
                    var poles = src.Weight($"{g}.hyena.poles")!.Shape;
                    if (poles[0].Fixed != nEmbd)
                    {
                        throw new NotSupportedException($"striped_hyena: layer {il} has {poles[0].Fixed} filters for {nEmbd} channels (grouped filters are not supported).");
                    }

                    states.Add(convState[il] = RecurrentStates.ConvWindow(g, shortFilter - 1, 3 * nEmbd));
                    states.Add(modalState[il] = new StateDefinition
                    {
                        Name = $"{g}.modal_state", Type = DataType.F32, Shape = new Shape(nEmbd, poles[1].Fixed, 2), Kind = StateKind.Recurrent, Group = g,
                    });
                    break;
                case "hyena_fir":
                    var filter = src.Weight($"{g}.hyena.filter.weight")!.Shape;
                    if (filter.Rank != 2 || filter[0].Fixed != nEmbd)
                    {
                        throw new InvalidDataException($"striped_hyena: layer {il} has a FIR filter of shape {filter} for {nEmbd} channels.");
                    }

                    states.Add(convState[il] = RecurrentStates.ConvWindow(g, shortFilter - 1, 3 * nEmbd));
                    states.Add(firState[il] = RecurrentStates.ConvWindow(g, "fir_state", (int)filter[1].Fixed - 1, nEmbd));
                    break;
                case "attention":
                    var shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), nHead, headDim);
                    states.Add(kCache[il] = new StateDefinition { Name = $"{g}.k_cache", Type = options.KvCacheTypeFor(headDim), Shape = shape, Kind = StateKind.KeyCache, Group = g });
                    states.Add(vCache[il] = new StateDefinition { Name = $"{g}.v_cache", Type = options.KvCacheTypeFor(headDim), Shape = shape, Kind = StateKind.ValueCache, Group = g });
                    break;
                default:
                    throw new NotSupportedException($"striped_hyena: block kind '{kinds[il]}' is not supported.");
            }
        }

        var graphs = new Dictionary<string, ComputeGraph> { [WellKnown.DecodeGraph] = BuildTrunk() };
        var eos = new List<int>();
        if (src.Has(CanonicalKeys.TokenizerEosId))
        {
            eos.Add(src.Get<int>(CanonicalKeys.TokenizerEosId));
        }

        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = graphs,
            States = states,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Properties = new Dictionary<string, object>
            {
                [WellKnown.VocabSize] = vocab,
                [WellKnown.ContextLength] = src.Arch("context_length", 8192),
                [WellKnown.EmbeddingLength] = nEmbd,
                [WellKnown.PositionAxes] = 1,
                [WellKnown.EosTokenIds] = eos.ToArray(),
                ["n_layer"] = nLayer,
            },
        };

        ComputeGraph BuildTrunk()
        {
            var b = new GraphBuilder(WellKnown.DecodeGraph, src.Weight);
            var T = Dim.Sym(WellKnown.TokenSymbol);
            Value x;
            using (b.Group("input"))
            {
                x = b.Gather(b.Weight("token_embedding.weight"), b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T)), "inp_embd");
            }

            var positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, 1));
            var outRows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
            for (int il = 0; il < nLayer; il++)
            {
                using var _ = b.Group($"layers.{il}");
                string p = $"layers.{il}.";
                var h = Norm(b, x, p + "input_norm.weight");
                var y = kinds[il] == "attention" ? Attention(b, h, p, il, positions) : Hyena(b, h, p, il);
                x = b.Add(y, x, $"{p}mixer_out");
                h = Norm(b, x, p + "post_norm.weight");
                var gate = b.Linear(h, p + "mlp.gate.weight");
                var mlp = b.Linear(b.Mul(acts[il] is { } act ? act.Activate(b, gate, p) : gate, b.Linear(h, p + "mlp.up.weight")), p + "mlp.down.weight",
                    name: $"{p}ffn_out");
                x = b.Add(mlp, x, $"{p}l_out");
            }

            using (b.Group("output"))
            {
                var hidden = Norm(b, x, "output_norm.weight", "result_norm");
                var rows = b.Gather(hidden, outRows, "selected_rows");
                var head = b.TryWeight("lm_head.weight") ?? b.Weight("token_embedding.weight");
                b.Output("logits", b.MatMul(rows, head, "logits"));
                b.Output("hidden", hidden);
            }

            return b.Build();
        }

        // x / (rms(x) + eps) · w: the eps is added to the root, not to the mean square.
        Value Norm(GraphBuilder b, Value x, string weight, string? name = null)
        {
            var rms = b.Unary("Sqrt", b.Scale(b.Emit1("ReduceSum", [b.Unary("Square", x)]), 1f / nEmbd));
            return b.Mul(b.Emit1("Div", [x, b.Scale(rms, 1f, eps)]), b.Weight(weight), name);
        }

        Value Hyena(GraphBuilder b, Value h, string p, int il)
        {
            var z = b.Linear(h, p + "hyena.in.weight", p + "hyena.in.bias");                // [T, 3H]: x2 | x1 | v
            z = CausalConv(b, z, p + "hyena.conv.weight", b.TryWeight(p + "hyena.conv.bias"), convState[il]);
            var x2 = b.Slice(z, 1, 0, nEmbd);
            var u = b.Mul(b.Slice(z, 1, nEmbd, nEmbd), b.Slice(z, 1, 2 * nEmbd, nEmbd));
            Value y;
            if (kinds[il] == "hyena")
            {
                var ms = b.State(modalState[il]);
                y = b.Emit("ModalScan", [u, b.Weight(p + "hyena.poles"), b.Weight(p + "hyena.residues"), ms], null, $"{p}modal_scan", writes: [ms])[0];
            }
            else
            {
                y = CausalConv(b, u, p + "hyena.filter.weight", null, firState[il], $"{p}fir");
            }

            if (b.TryWeight(p + "hyena.d") is { } d)
            {
                y = b.Add(y, b.Mul(u, d));
            }

            y = b.Mul(y, x2);
            return b.Linear(y, p + "hyena.out.weight", p + "hyena.out.bias", name: $"{p}hyena_out");
        }

        // Causal depthwise convolution with carried window state (tap K−1 on the current row), bias optional.
        static Value CausalConv(GraphBuilder b, Value x, string weight, Value? bias, StateDefinition window, string? name = null)
        {
            var state = b.State(window);
            Value[] inputs = bias is null ? [x, b.Weight(weight), state] : [x, b.Weight(weight), state, bias];
            return b.Emit("CausalConv1d", inputs, Attributes.From(("activation", "none"), ("bias", bias is not null)), name, writes: [state])[0];
        }

        Value Attention(GraphBuilder b, Value h, string p, int il, Value positions)
        {
            var qkv = b.Linear(h, p + "attention.qkv.weight", p + "attention.qkv.bias");
            var rope = Attributes.From(("dims", (long)headDim), ("base", ropeBase), ("style", "neox"), ("freq_scale", freqScale));
            var factors = b.TryWeight(p + "attention.rope_factors");
            Value Rotate(Value x) => b.Emit1("Rope", factors is null ? [x, positions] : [x, positions, factors], rope);
            var q = Rotate(b.Reshape(b.Slice(qkv, 1, 0, nEmbd), 0, nHead, headDim));
            var k = Rotate(b.Reshape(b.Slice(qkv, 1, nEmbd, nEmbd), 0, nHead, headDim));
            var v = b.Reshape(b.Slice(qkv, 1, 2 * nEmbd, nEmbd), 0, nHead, headDim);
            b.CacheWrite(b.State(kCache[il]), k);
            b.CacheWrite(b.State(vCache[il]), v);
            var attn = b.CachedAttention(q, b.State(kCache[il]), b.State(vCache[il]), 1f / MathF.Sqrt(headDim), name: $"{p}attn");
            return b.Linear(b.Reshape(attn, 0, nEmbd), p + "attention.o.weight", p + "attention.o.bias", name: $"{p}attn_out");
        }
    }
}
