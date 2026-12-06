using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// StripedHyena (canonical arch <c>striped_hyena</c>; Together's StripedHyena, Evo 1 DNA models): a stack of pre-norm residual blocks whose mixer is,
/// per layer, a Hyena operator (<c>hyena</c>) or rotary multi-head attention (<c>attention</c>), each followed by a gated MLP.
/// </summary>
/// <remarks>
/// <para>
/// Hyena operator on the normalized input h: <c>z = conv₃(h·W_inᵀ + b_in)</c> (a causal depthwise convolution of 3 taps with bias over the 3·hidden
/// projections), split into <c>x2 | x1 | v</c>; <c>u = x1·v</c>; <c>y = (Σₖ h[k]·u[t−k] + D·u)·x2</c>, with the long filter in modal form
/// <c>h[k] = Re Σₙ r[c,n]·p[c,n]^k</c>, run as its recurrence (<c>ModalScan</c>: one complex state per channel and pole, the same for prefill and
/// decode); then the output projection (with bias). Attention: fused q / k / v projection with bias, NeoX rotary over the whole head with a linear
/// position scale (<c>rope.freq_scale</c> = 1 / scaling factor: evo-1-131k-base), causal softmax attention, output projection with bias. MLP:
/// <c>down(act(gate(x))·up(x))</c>. Norms: <c>x / (‖x‖/√d + eps)·w</c> (the eps outside the root, as the remote code's RMSNorm). Output: the final
/// norm and the token embeddings (tied).
/// </para>
/// <para>
/// Hyper-parameters (<c>striped_hyena.*</c>): <c>layer_count</c>, <c>hidden_size</c>, <c>norm_eps</c>, <c>block_kinds</c> (string[layer_count]: "hyena" |
/// "attention"), <c>attention.head_count</c>, <c>rope.base</c>, <c>rope.freq_scale</c> (default 1), <c>hyena.short_filter_length</c> (default 3),
/// <c>mlp.activation</c> ("gelu" default, "silu"), <c>context_length</c>.
/// Weights: <c>token_embedding.weight</c> [V, H], <c>output_norm.weight</c>, <c>lm_head.weight</c> (optional, tied otherwise); per layer
/// <c>layers.{i}.input_norm.weight</c>, <c>layers.{i}.post_norm.weight</c>, <c>mlp.{gate,up,down}.weight</c> and
/// </para>
/// <list type="bullet">
/// <item><c>hyena</c>: <c>hyena.in.weight</c> [3H, H] and <c>hyena.in.bias</c> [3H] (rows x2 | x1 | v), <c>hyena.conv.weight</c> [3H, K] f32,
/// <c>hyena.conv.bias</c> [3H] f32, <c>hyena.d</c> [H] f32, <c>hyena.poles</c> / <c>hyena.residues</c> [H, N, 2] f32 (complex as (re, im)),
/// <c>hyena.out.weight</c> [H, H], <c>hyena.out.bias</c> [H].</item>
/// <item><c>attention</c>: <c>attention.qkv.weight</c> [3H, H] and <c>attention.qkv.bias</c> (rows q | k | v), <c>attention.o.weight</c>,
/// <c>attention.o.bias</c>.</item>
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
        var act = MlpActivations.Create(src.Arch("mlp.activation", "gelu"));
        var embedding = src.Weight("token_embedding.weight")!.Shape;
        int vocab = embedding[0].IsSymbolic ? 0 : (int)embedding[0].Fixed;

        var states = new List<StateDefinition>();
        var kCache = new Dictionary<int, StateDefinition>();
        var vCache = new Dictionary<int, StateDefinition>();
        var convState = new Dictionary<int, StateDefinition>();
        var modalState = new Dictionary<int, StateDefinition>();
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
                var y = kinds[il] == "hyena" ? Hyena(b, h, p, il) : Attention(b, h, p, il, positions);
                x = b.Add(y, x, $"{p}mixer_out");
                h = Norm(b, x, p + "post_norm.weight");
                var mlp = b.Linear(b.Mul(act.Activate(b, b.Linear(h, p + "mlp.gate.weight"), p), b.Linear(h, p + "mlp.up.weight")), p + "mlp.down.weight",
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
            var cs = b.State(convState[il]);
            z = b.Emit("CausalConv1d", [z, b.Weight(p + "hyena.conv.weight"), cs, b.Weight(p + "hyena.conv.bias")],
                Attributes.From(("activation", "none"), ("bias", true)), writes: [cs])[0];
            var x2 = b.Slice(z, 1, 0, nEmbd);
            var u = b.Mul(b.Slice(z, 1, nEmbd, nEmbd), b.Slice(z, 1, 2 * nEmbd, nEmbd));
            var ms = b.State(modalState[il]);
            var y = b.Emit("ModalScan", [u, b.Weight(p + "hyena.poles"), b.Weight(p + "hyena.residues"), ms], null, $"{p}modal_scan", writes: [ms])[0];
            y = b.Mul(b.Add(y, b.Mul(u, b.Weight(p + "hyena.d"))), x2);
            return b.Linear(y, p + "hyena.out.weight", p + "hyena.out.bias", name: $"{p}hyena_out");
        }

        Value Attention(GraphBuilder b, Value h, string p, int il, Value positions)
        {
            var qkv = b.Linear(h, p + "attention.qkv.weight", p + "attention.qkv.bias");
            var rope = Attributes.From(("dims", (long)headDim), ("base", ropeBase), ("style", "neox"), ("freq_scale", freqScale));
            var q = b.Emit1("Rope", [b.Reshape(b.Slice(qkv, 1, 0, nEmbd), 0, nHead, headDim), positions], rope);
            var k = b.Emit1("Rope", [b.Reshape(b.Slice(qkv, 1, nEmbd, nEmbd), 0, nHead, headDim), positions], rope);
            var v = b.Reshape(b.Slice(qkv, 1, 2 * nEmbd, nEmbd), 0, nHead, headDim);
            b.CacheWrite(b.State(kCache[il]), k);
            b.CacheWrite(b.State(vCache[il]), v);
            var attn = b.CachedAttention(q, b.State(kCache[il]), b.State(vCache[il]), 1f / MathF.Sqrt(headDim), name: $"{p}attn");
            return b.Linear(b.Reshape(attn, 0, nEmbd), p + "attention.o.weight", p + "attention.o.bias", name: $"{p}attn_out");
        }
    }
}
