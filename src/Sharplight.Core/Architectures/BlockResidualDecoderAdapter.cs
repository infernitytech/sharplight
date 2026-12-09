using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Decoder with block attention residuals and an optional looped core (canonical arch <c>block_residual_decoder</c>; Inkling 2 Mini, and
/// Inkling-2-Small without the loop): every layer is a
/// <see cref="GatedSinkAttention"/> mixer and a routed feed-forward block, each followed by a residual short convolution, and reads its inputs as
/// attention-weighted mixes of the residual stream's banked block checkpoints (<see cref="AttentionResiduals"/> over normalized rows). An optional
/// core of layers runs several times; every pass after the first restarts from the core's input and gates messages from the previous pass into
/// its layers' inputs.
/// </summary>
/// <remarks>
/// Layer i with input x (the running partial sum of its block):
/// <list type="bullet">
/// <item>Attention inputs: layer 0 reads x; a sliding layer one mix <c>a = mix(x; layers.i.attention_res.score.weight[0])</c>, a full layer one per
/// query, key and value (rows 0, 1, 2). With messages, each input passes its message gate first. Sliding layers normalize them all with
/// <c>input_norm.weight</c>, full layers with <c>{q,k,v}_input_norm.weight</c>.</item>
/// <item><c>y = conv(attention)</c> (<c>post_mixer_conv.weight</c>, see <see cref="GatedSinkAttention.ResidualConv"/>). A layer whose index is a
/// multiple of <c>attention_residuals.block_size</c> banks x as a checkpoint and restarts the partial sum at y; the others continue it,
/// r = x + y.</item>
/// <item><c>m = mix(r; layers.i.mlp_res.score.weight)</c> (gated with the MLP message), then the output <c>r + conv(moe(post_attention_norm(m)))</c>
/// (<c>mlp.out_conv.weight</c>; routed experts per <c>moe.*</c> and <c>mlp.activation</c>, see <see cref="MoeBlock"/>).</item>
/// </list>
/// Loop (<c>loop.first_layer</c> F, <c>loop.end_layer</c> E, <c>loop.passes</c> P &gt; 1): layers [F, E) run P times with KV caches and
/// convolution windows of their own per pass; pass n &gt; 0 starts again from the hidden rows and checkpoints the core started with and, for
/// loop layer j, mixes four messages (query, key, value, MLP) over the checkpoints the previous pass banked after its first one plus its output
/// (the queries <c>loop.messages.query_mlp.weight</c> [L, 2, H] and <c>loop.messages.key_value.weight</c> [L, 2, H], or per loop layer
/// <c>layers.i.message_queries.weight</c> [4, H] with the rows query, key, value, MLP as llama.cpp stores them). A message gate
/// (<c>layers.i.message_gate.{q,k,v,mlp}.{down,forget,gain}.weight</c>) mixes message m into input x as <c>(1 − tanh(F·d))·x + tanh(G·d)·m</c>
/// with <c>d = D·[rms(x), rms(m)]</c> (weight-less RMS norms).
/// Output: <c>mix(x; output_res.score.weight)</c>, <c>output_norm.weight</c>, <c>lm_head.weight</c>, the soft cap <c>logits.softcap</c> and the
/// suppressed ranges <c>logits.suppressed_ranges</c>. The token embeddings are RMS-normalized with <c>embedding_norm.weight</c>.
/// Optional vision tower (image input, Inkling 2): hyper-parameters <c>block_residual_decoder.vision.*</c> and weights <c>vision.*</c> as documented on
/// <see cref="VisionParameters"/>, in the primary source or an auxiliary <see cref="AuxiliaryRoles.Mmproj"/> source; the definition then has the
/// <see cref="WellKnown.VisionEncodeGraph"/> and <see cref="WellKnown.DecodeMultimodalGraph"/> graphs (token or image rows per prompt row; the image
/// rows skip the embedding norm, as the reference scatters them after it) and prompts are assembled by <see cref="Qwen35Multimodal"/> on one position
/// axis. A checkpoint whose config describes a tower without its weights (the text-only cuts) stays text-only.
/// Hyper-parameters (<c>block_residual_decoder.*</c>): <c>layer_count</c>, <c>hidden_size</c>, <c>norm_eps</c>, <c>context_length</c>,
/// <c>attention_residuals.{block_size,normalized_values,score_scale}</c>, <c>loop.*</c>, <c>logits.*</c>, <c>mlp.*</c>, <c>moe.*</c> and the
/// attention keys of <see cref="GatedSinkAttention"/>.
/// </remarks>
internal sealed class BlockResidualDecoderAdapter : IModelAdapter
{
    /// <inheritdoc/>
    public string Name => "Block-residual decoder (attention residuals, gated sink attention, looped core)";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => ["block_residual_decoder"];

    private static readonly string[] s_messageGates = ["q", "k", "v", "mlp"];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int layerCount = src.Arch<int>("layer_count");
        int hidden = src.Arch<int>("hidden_size");
        float eps = src.Arch("norm_eps", 1e-6f);
        float softcap = src.Arch("logits.softcap", 0f);
        int[] suppressedRanges = src.Arch("logits.suppressed_ranges", Array.Empty<int>());
        int blockSize = src.Arch("attention_residuals.block_size", 0);
        bool normalizedValues = src.Arch("attention_residuals.normalized_values", false);
        float scoreScale = src.Arch("attention_residuals.score_scale", 1f);
        int loopFirst = src.Arch("loop.first_layer", 0);
        int loopEnd = src.Arch("loop.end_layer", 0);
        int passes = Math.Max(1, src.Arch("loop.passes", 1));
        if (blockSize <= 0)
        {
            throw new InvalidDataException("block_residual_decoder: attention_residuals.block_size must be positive.");
        }

        if (passes > 1 && (loopFirst <= 0 || loopEnd <= loopFirst || loopEnd > layerCount || loopFirst % blockSize != 0))
        {
            throw new InvalidDataException("block_residual_decoder: the loop must be a range [first, end) of layers starting at a block boundary after layer 0.");
        }

        // A DFlash drafter (the draft auxiliary source): the token graphs export the inputs of the layer visits it fuses (the loop core counts once
        // per pass, as llama.cpp's inkling2_loop graph numbers them), the visit count standing for the final-norm output.
        var drafter = sources.Auxiliary.GetValueOrDefault(AuxiliaryRoles.Draft);
        if (drafter is not null && !DflashDraftHead.IsDrafter(drafter))
        {
            throw new NotSupportedException($"The draft source '{drafter.Path}' is a '{drafter.Architecture}' model; block_residual_decoder targets take DFlash drafters only.");
        }

        int visits = layerCount + (passes > 1 ? (passes - 1) * (loopEnd - loopFirst) : 0);
        int[]? taps = drafter is null ? null : DflashDraftHead.TargetLayers(drafter);
        if (taps is not null && taps.Any(t => t < 0 || t > visits))
        {
            throw new InvalidDataException($"block_residual_decoder: the drafter's target layers [{string.Join(", ", taps)}] lie outside the {visits} layer visits (and the final norm, {visits}).");
        }

        var attention = new GatedSinkAttention(src);
        var activation = MlpActivations.Create(src.Arch("mlp.activation", "silu"), src);
        var moe = MoeOptions.Read(src, normalizeDefault: true);

        // States per layer and pass: KV caches, the key / value convolution windows, the attention and MLP output convolution windows.
        var states = new List<StateDefinition>();
        var layerStates = new IReadOnlyList<StateDefinition>[layerCount, passes];
        for (int il = 0; il < layerCount; il++)
        {
            string group = $"layers.{il}";
            int layerPasses = passes > 1 && il >= loopFirst && il < loopEnd ? passes : 1;
            for (int pass = 0; pass < layerPasses; pass++)
            {
                string names = pass == 0 ? "" : $"pass{pass}.";
                IReadOnlyList<StateDefinition> layer =
                [
                    .. attention.DefineStates(src, group, pass, il, options.KvCacheType, options.RecurrentStateType),
                    OutputConvState(src, group, names + "mixer_conv_state", $"layers.{il}.post_mixer_conv.weight", options.RecurrentStateType),
                    OutputConvState(src, group, names + "ffn_conv_state", $"layers.{il}.mlp.out_conv.weight", options.RecurrentStateType),
                ];
                layerStates[il, pass] = layer;
                states.AddRange(layer);
            }
        }

        // Vision tower: in the primary source or an auxiliary "mmproj" source, same canonical names either way.
        var visionSrc = sources.Auxiliary.GetValueOrDefault(AuxiliaryRoles.Mmproj) ?? src;
        var vision = VisionParameters.FromMetadata(visionSrc.Metadata, visionSrc.Architecture + ".vision.");
        if (vision is not null && visionSrc.Weight("vision.patch_embed.weight") is null)
        {
            // The config describes a tower whose weights the checkpoint does not have.
            vision = null;
        }

        if (vision is not null && !string.Equals(visionSrc.Architecture, src.Architecture, StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"The vision tower source '{visionSrc.Path}' belongs to architecture '{visionSrc.Architecture}', not '{src.Architecture}'.");
        }

        if (vision is not null && (vision.DeepstackLayers.Length > 0 || vision.OutHiddenSize != hidden || vision.Sam is not null))
        {
            throw new NotSupportedException($"block_residual_decoder: the vision tower must produce {hidden}-wide rows without DeepStack blocks or SAM stages.");
        }

        var allWeights = src.Weights;
        if (vision is not null && !ReferenceEquals(visionSrc, src))
        {
            var merged = new Dictionary<string, WeightInfo>(src.Weights, StringComparer.Ordinal);
            foreach (var (k, w) in visionSrc.Weights)
            {
                merged[k] = w;
            }

            allWeights = merged;
        }

        IReadOnlyDictionary<string, object>? draftProperties = null;
        Func<string, WeightInfo?> weightLookup = src.Weight;
        if (drafter is not null)
        {
            var merged = new Dictionary<string, WeightInfo>(allWeights, StringComparer.Ordinal);
            foreach (var (name, w) in DflashDraftHead.PrefixedWeights(drafter))
            {
                merged[name] = w;
            }

            allWeights = merged;
            weightLookup = n => merged.GetValueOrDefault(n);
        }

        var graphs = new Dictionary<string, ComputeGraph> { [WellKnown.DecodeGraph] = BuildTrunk(WellKnown.DecodeGraph, false) };
        if (options.IncludeAuxiliaryGraphs)
        {
            graphs["decode_embeddings"] = BuildTrunk("decode_embeddings", true);
        }

        if (vision is not null)
        {
            graphs[WellKnown.DecodeMultimodalGraph] = BuildTrunk(WellKnown.DecodeMultimodalGraph, true, mixed: true);
            graphs[WellKnown.VisionEncodeGraph] = VisionTowerGraph.Build(vision, n => allWeights.TryGetValue(n, out var w) ? w : null);
        }

        if (drafter is not null)
        {
            var draftStates = DflashDraftHead.States(drafter, options);
            states.AddRange(draftStates);
            graphs[WellKnown.DraftGraph] = DflashDraftHead.Build(drafter, weightLookup, hidden, 1, draftStates, "embedding_norm.weight");
            if (DflashDraftHead.BuildContext(drafter, weightLookup, hidden, 1, draftStates) is { } context)
            {
                graphs[WellKnown.DraftContextGraph] = context;
            }

            draftProperties = DflashDraftHead.Properties(drafter);
        }

        return RecurrentModelDefinition.Create(src, layerCount, hidden, graphs, states, allWeights, vision, visionSrc, drafter, draftProperties);

        ComputeGraph BuildTrunk(string name, bool embeddingsInput, bool mixed = false)
        {
            var b = new GraphBuilder(name, weightLookup);
            // The inputs of the layer visits in order (and the final-norm output), for the drafter's taps; not for the embeddings-only graph.
            var tapValues = taps is not null && !(embeddingsInput && !mixed) ? new Value[visits + 1] : null;
            int visit = 0;
            var constants = new ConstantCache(b);
            var residuals = new AttentionResiduals(blockSize, eps, normalizedValues, scoreScale);
            var T = Dim.Sym(WellKnown.TokenSymbol);
            Value x;
            using (b.Group("input"))
            {
                if (mixed)
                {
                    // Rows are token embeddings or media embeddings: x = mask ? emb : tok (the embedding norm applies to token rows only).
                    var tokens = b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T));
                    var emb = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(T, hidden));
                    var mask = b.Input("embedding_mask", InputRole.EmbeddingMask, DataType.F32, new Shape(T, 1));
                    x = MediaRows.Replace(b, TokenEmbeddings(b, tokens, "tok_embd"), emb, mask, "inp_embd");
                }
                else if (embeddingsInput)
                {
                    x = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(T, hidden));
                }
                else
                {
                    x = TokenEmbeddings(b, b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T)), "inp_embd");
                }
            }

            var positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, 1));
            var outRows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
            int coreFirst = passes > 1 ? loopFirst : layerCount;
            int coreEnd = passes > 1 ? loopEnd : layerCount;
            for (int il = 0; il < coreFirst; il++)
            {
                x = Visit(b, x, positions, il, 0, null, residuals, constants);
            }

            if (passes > 1)
            {
                var coreInput = x;
                var coreBank = residuals.Save();
                for (int il = coreFirst; il < coreEnd; il++)
                {
                    x = Visit(b, x, positions, il, 0, null, residuals, constants);
                }

                for (int pass = 1; pass < passes; pass++)
                {
                    // The previous pass's checkpoints after its first (the core input, the same in every pass) and its output.
                    var previous = residuals.Since(b, coreBank.Count + 1);
                    var previousOutput = x;
                    residuals.Restore(coreBank);
                    x = coreInput;
                    for (int il = coreFirst; il < coreEnd; il++)
                    {
                        Value[] messages;
                        using (b.Group($"layers.{il}"))
                        {
                            messages = Messages(b, previous, previousOutput, il - coreFirst, $"layers.{il}.pass{pass}");
                        }

                        x = Visit(b, x, positions, il, pass, messages, residuals, constants);
                    }
                }

                for (int il = coreEnd; il < layerCount; il++)
                {
                    x = Visit(b, x, positions, il, 0, null, residuals, constants);
                }
            }

            using (b.Group("output"))
            {
                var outputMix = residuals.Mix(b, x, "output_res.score.weight", hidden, "output_mix");
                var hiddenStates = b.RmsNorm(outputMix, b.Weight("output_norm.weight"), eps, "result_norm");
                var rows = b.Gather(hiddenStates, outRows, "selected_rows");
                var head = b.TryWeight("lm_head.weight") ?? b.Weight("token_embedding.weight");
                var logits = b.MatMul(rows, head, "logits");
                if (softcap > 0f)
                {
                    logits = b.Scale(b.Unary("Tanh", b.Scale(logits, 1f / softcap)), softcap);
                }

                b.Output("logits", SuppressedLogits.Apply(b, logits, checked((int)head.Shape[0].Fixed), suppressedRanges));
                b.Output("hidden", hiddenStates);
                if (tapValues is not null)
                {
                    tapValues[visits] = hiddenStates;
                    b.Output(DflashDraftHead.TapsOutput, b.Concat(1, [.. taps!.Select(t => tapValues[t])]));
                }
            }

            return b.Build();

            // A layer visit, its input recorded as a tap.
            Value Visit(GraphBuilder b, Value x, Value positions, int il, int pass, Value[]? messages, AttentionResiduals residuals, ConstantCache constants)
            {
                if (tapValues is not null)
                {
                    tapValues[visit] = x;
                }

                visit++;
                return LayerGroup(b, x, positions, il, pass, messages, residuals, constants);
            }
        }

        // Token embeddings, RMS-normalized with embedding_norm.weight when the model has it.
        Value TokenEmbeddings(GraphBuilder b, Value tokens, string name)
        {
            var e = b.Gather(b.Weight("token_embedding.weight"), tokens, name);
            return b.TryWeight("embedding_norm.weight") is { } embeddingNorm ? b.RmsNorm(e, embeddingNorm, eps, name + "_norm") : e;
        }

        Value LayerGroup(GraphBuilder b, Value x, Value positions, int il, int pass, Value[]? messages, AttentionResiduals residuals, ConstantCache constants)
        {
            using var _ = b.Group($"layers.{il}");
            return Layer(b, x, positions, il, pass, messages, residuals, constants);
        }

        // The four messages [T, H] (query, key, value, MLP) of loop layer j from the previous pass's checkpoints and output.
        Value[] Messages(GraphBuilder b, AttentionResiduals previous, Value previousOutput, int j, string name)
        {
            Value Row(Value queries, int row) => b.Reshape(b.Slice(queries, 0, row, 1), hidden);
            Value q, k, v, mlp;
            if (b.TryWeight($"layers.{loopFirst + j}.message_queries.weight") is { } perLayer)
            {
                (q, k, v, mlp) = (Row(perLayer, 0), Row(perLayer, 1), Row(perLayer, 2), Row(perLayer, 3));
            }
            else
            {
                var queryMlp = b.Reshape(b.Slice(b.Weight("loop.messages.query_mlp.weight"), 0, j, 1), 2, hidden);
                var keyValue = b.Reshape(b.Slice(b.Weight("loop.messages.key_value.weight"), 0, j, 1), 2, hidden);
                (q, k, v, mlp) = (Row(queryMlp, 0), Row(keyValue, 0), Row(keyValue, 1), Row(queryMlp, 1));
            }

            return
            [
                previous.Mix(b, previousOutput, q, hidden, $"{name}.q_message"),
                previous.Mix(b, previousOutput, k, hidden, $"{name}.k_message"),
                previous.Mix(b, previousOutput, v, hidden, $"{name}.v_message"),
                previous.Mix(b, previousOutput, mlp, hidden, $"{name}.mlp_message"),
            ];
        }

        Value Layer(GraphBuilder b, Value x, Value positions, int il, int pass, Value[]? messages, AttentionResiduals residuals, ConstantCache constants)
        {
            string p = $"layers.{il}.";
            var layer = layerStates[il, pass];
            bool sliding = attention.Sliding(il);
            Value hq, hk, hv;
            if (sliding)
            {
                var a = il == 0 ? x : residuals.Mix(b, x, ScoreRow(b, p, 0), hidden, $"{p}attn_mix");
                var norm = b.Weight(p + "input_norm.weight");
                hq = b.RmsNorm(Gated(b, a, messages, 0, p), norm, eps);
                hk = messages is null ? hq : b.RmsNorm(Gated(b, a, messages, 1, p), norm, eps);
                hv = messages is null ? hq : b.RmsNorm(Gated(b, a, messages, 2, p), norm, eps);
            }
            else
            {
                Value Input(int row) => Gated(b, il == 0 ? x : residuals.Mix(b, x, ScoreRow(b, p, row), hidden, $"{p}attn_mix{row}"), messages, row, p);
                hq = b.RmsNorm(Input(0), b.Weight(p + "q_input_norm.weight"), eps);
                hk = b.RmsNorm(Input(1), b.Weight(p + "k_input_norm.weight"), eps);
                hv = b.RmsNorm(Input(2), b.Weight(p + "v_input_norm.weight"), eps);
            }

            var mixed = GatedSinkAttention.ResidualConv(b, attention.Build(b, hq, hk, hv, positions, il, layer, constants), p + "post_mixer_conv.weight", layer[4]);
            Value residual;
            if (il % blockSize == 0)
            {
                residuals.Push(b, x, hidden);
                residual = mixed;
            }
            else
            {
                residual = b.Add(x, mixed, $"{p}attn_residual");
            }

            var m = Gated(b, residuals.Mix(b, residual, p + "mlp_res.score.weight", hidden, $"{p}mlp_mix"), messages, 3, p);
            var ffn = MoeBlock.Build(b, b.RmsNorm(m, b.Weight(p + "post_attention_norm.weight"), eps, $"{p}post_attn_norm"), p, "mlp.", moe, hidden, activation);
            ffn = GatedSinkAttention.ResidualConv(b, ffn, p + "mlp.out_conv.weight", layer[5]);
            return b.Add(residual, ffn, $"{p}l_out");
        }

        // Row r of the layer's attention-input scores [n, H] as a vector [H].
        Value ScoreRow(GraphBuilder b, string p, int row) => b.Reshape(b.Slice(b.Weight(p + "attention_res.score.weight"), 0, row, 1), hidden);

        // The message gate of input r (q, k, v, mlp) of a loop layer; the input itself without messages.
        Value Gated(GraphBuilder b, Value x, Value[]? messages, int r, string p)
        {
            if (messages is null)
            {
                return x;
            }

            string g = $"{p}message_gate.{s_messageGates[r]}.";
            var message = messages[r];
            var d = b.Linear(b.Concat(1, b.RmsNorm(x, null, eps), b.RmsNorm(message, null, eps)), g + "down.weight");
            var forget = b.Unary("Tanh", b.Linear(d, g + "forget.weight"));
            var gain = b.Unary("Tanh", b.Linear(d, g + "gain.weight"));
            return b.Add(b.Sub(x, b.Mul(forget, x)), b.Mul(gain, message), $"{g}out");
        }

        static StateDefinition OutputConvState(ModelSource src, string group, string name, string weightName, DataType stateType)
        {
            var w = src.Weight(weightName) ?? throw new InvalidDataException($"block_residual_decoder: missing {weightName}.");
            return RecurrentStates.ConvWindow(group, name, (int)w.Shape[1].Fixed - 1, (int)w.Shape[0].Fixed, stateType);
        }
    }
}
