using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Decoder-only transformer with multi-head latent attention (canonical arch <c>latent_decoder</c>): DeepSeek-V2/V2-Lite/V3/R1,
/// Kimi-K2, GLM-4.7-Flash, Mistral 4, MiniCPM3, PLM, Hunyuan v4, Raon-1 mini / nano and GigaChat4 are this graph with different hyper-parameters. Attention is the
/// <see cref="LatentAttention"/> block (latent KV cache, absorbed queries); the feed-forward part is a gated MLP or a routed
/// mixture of experts with optional shared experts. Optional vision tower (Kimi-VL, K2.5, K3.1, Hunyuan v4 Flash): hyper-parameters <c>latent_decoder.vision.*</c> and
/// weights <c>vision.*</c> as documented on <see cref="Vision.VisionParameters"/>, in the primary source or an auxiliary <see cref="AuxiliaryRoles.Mmproj"/>
/// source; the definition then has the <see cref="WellKnown.VisionEncodeGraph"/> and <see cref="WellKnown.DecodeMultimodalGraph"/> graphs (token or
/// image rows per prompt row) and prompts are assembled by <see cref="Qwen35Multimodal"/> on one position axis. A DFlash / DSpark drafter
/// (<see cref="DflashDraftHead"/>) loads as the auxiliary <see cref="AuxiliaryRoles.Draft"/> source (Mistral Small 4's, #923): the token graphs then
/// export the inputs of its target layers and its graph replaces the NextN head.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>latent_decoder.*</c>):
/// <list type="bullet">
/// <item><c>layer_count</c>, <c>hidden_size</c>, <c>context_length</c>, <c>norm_eps</c> (RMS norm epsilon, also of the compressed query and latent
/// unless <c>attention.latent_norm_eps</c> sets theirs).</item>
/// <item>Attention: <c>attention.head_count</c>, <c>attention.q_rank</c> (query compression rank, 0 = direct projection), <c>attention.latent_rank</c>
/// (compressed key/value rank), <c>attention.nope_dim</c> / <c>attention.rope_dim</c> (non-rotary / rotary query-key dimensions per head; 0 rotary
/// dimensions cache the latent alone),
/// <c>attention.value_dim</c>, <c>attention.scale</c> (softmax scale, default 1/sqrt(nope + rope); importers fold yarn's mscale² in).</item>
/// <item>Rotary embedding of the rope parts: <c>rope.base</c>, <c>rope.style</c> ("gptj" interleaved pairs, the default, as DeepSeek; "neox"
/// rotate-half), <c>rope.attention_scale</c> (factor on the rotated parts, yarn cos/sin magnitude, default 1); frequency scaling arrives as
/// the weight <c>rope.freq_factors</c> (f32 [rope_dim/2], θ is divided by it), longrope additionally as <c>rope.freq_factors_long</c> with
/// <c>rope.original_context_length</c> (the long factors apply when the configured context exceeds it). M-RoPE (Hunyuan v4 Flash's image rows):
/// <c>rope.sections</c> (int[4], summing to rope_dim / 2: the rotary pairs split over the position axes time, row, column, extra, llama.cpp's
/// sector rules) with <c>rope.sections_interleaved</c> (the axes cycle pair by pair, IMROPE) and <c>rope.sections_extra_time</c> (the pairs of
/// the extra axis rotate by the time position); the decode graphs then take positions [T, 4] (the rotary embeddings of the attention and the
/// indexer query read all four, everything else the time axis). The pooled indexer keys stay rotated at their first cache row.</item>
/// <item>MLP: <c>mlp.activation</c> ("silu" default, "relu2", "gelu", "situ" with <c>mlp.situ_beta</c> / <c>mlp.situ_linear_beta</c>, see
/// <see cref="SituActivation"/>), <c>mlp.gated</c> (default true: act(gate)·up).</item>
/// <item>Block attention residuals (Kimi K3): <c>attention_residuals.block_size</c> (layers per block, 0 = plain residual sum) with the score weights
/// <c>layers.{i}.attention_res.score.weight</c>, <c>layers.{i}.mlp_res.score.weight</c> and <c>output_res.score.weight</c> (see
/// <see cref="AttentionResiduals"/>); no draft head with them.</item>
/// <item>Mixture of experts (a layer is MoE when it has <c>mlp.router.weight</c>; the first layers are usually dense):
/// <c>moe.expert_count</c>, <c>moe.expert_used_count</c>, <c>moe.router_activation</c> ("softmax" default or "sigmoid"),
/// <c>moe.normalize_weights</c> (renormalize the selected weights to sum 1, default false), <c>moe.weights_scale</c> (default 1),
/// <c>moe.group_count</c> / <c>moe.group_used_count</c> (group-limited routing: experts form group_count equal groups, only the
/// group_used_count best groups compete for the top-k; default no limit), <c>moe.group_score</c> ("top2_sum" (default, DeepSeek-V3:
/// sum of the two best selection scores of a group) or "max" (DeepSeek-V2)).</item>
/// <item>Query temperature (Mistral 4, Mistral Large 3): <c>attention.temperature_scale</c> (β, 0 = off) and <c>attention.temperature_length</c> (L) scale
/// every query row by <c>1 + β · ln(1 + ⌊pos / L⌋)</c>.</item>
/// <item>Mixture of experts with clamped SwiGLU experts: <c>moe.swiglu_clamp</c> (float[layer_count], 0 = plain) with <c>moe.swiglu_clamp_input</c>
/// (see <see cref="ClampedSwigluActivation"/>); dense layers and shared experts keep the plain activation unless <c>mlp.swiglu_clamp</c>
/// (float[layer_count], 0 = plain; with <c>mlp.swiglu_clamp_input</c> on the gate before the SiLU) clamps them too (experts without their own limit
/// follow it); <c>mtp.mlp.swiglu_clamp</c> (float, 0 = plain) is the limit of the draft layer's dense MLP.</item>
/// <item>Sparse-attention indexer (DeepSeek-V3.2, GLM-5, Hunyuan v4, GLM-5.3 and Hunyuan v4 Flash with pooled keys): <c>attention.indexer.*</c>
/// (<see cref="SparseAttentionIndexerOptions"/>) and per layer the weights <c>attention.indexer.{q_up,k,head_weights}.weight</c>,
/// <c>attention.indexer.k_norm.{weight,bias}</c> (pooled keys also <c>attention.indexer.{pool_gate,pool_position}.weight</c>, value-pooled
/// keys <c>attention.indexer.{pool_value,pool_norm}.weight</c>; see
/// <see cref="SparseAttentionIndexer"/>); a layer without them reuses the previous indexed layer's selection. When the context does not exceed the
/// budget the indexer is left out (every row would keep every visible position).</item>
/// <item>Hyper-connections (Hunyuan v4, DeepSeek-V4 mHC, Xing4.0): <c>hyper_connections.*</c> (<see cref="StreamHyperConnectionOptions"/>); per layer the
/// modules <c>layers.{i}.attention_hc.*</c> and <c>layers.{i}.mlp_hc.*</c> around the two sub-layers and the head <c>output_hc.*</c> before the
/// output norm (weights on <see cref="StreamHyperConnections"/>; without <c>output_hc.*</c> the streams are averaged). No draft head with
/// hyper-connections, except chart-mixed ones (Raon-1 nano's MTP block: the draft layer runs on fresh streams of its input, averaged before
/// <c>mtp.output_norm.weight</c>).</item>
/// <item>Per-layer embeddings (Raon-1 nano): <c>per_layer.size</c> (P, 0 = off) with <c>per_layer.embedding.weight</c> [V, L·P],
/// <c>per_layer.model_projection.weight</c> [L·P, H], <c>per_layer.projection_norm.weight</c> [P] and per layer <c>per_layer.gate.weight</c> [P, H]
/// (applied to the sum of the streams), <c>per_layer.projection.weight</c> [H, P], <c>per_layer.norm.weight</c> [H]; added to every stream after
/// the feed-forward site. No embeddings graph with them.</item>
/// <item>Per-layer geometry (Mistral Large 4): <c>rope.layers</c> (int[layer_count], 0 = NoPE layer: no rotary dimensions, the whole query/key head
/// of nope + rope dimensions is non-rotary and the cache rows are the latent alone; default all 1), <c>attention.kv_source_layers</c> (int[layer_count]:
/// the earlier layer whose latent cache a layer without <c>attention.kv_down.weight</c> attends; default the layer itself). SSMax: per layer
/// <c>attention.ssmax.{weight,bias}</c> and <c>attention.indexer.ssmax.{weight,bias}</c> (<see cref="ScalableSoftmax"/>); an indexer with
/// <c>attention.indexer.q_norm.{weight,bias}</c> projects its query from LayerNorm(h).</item>
/// <item>Sliding-window layers (dots.3): <c>attention.sliding_layers</c> (int[layer_count], 1 = sliding), <c>attention.sliding_window</c> (a query attends
/// its last that many positions), their own geometry <c>attention.sliding.{head_count,latent_rank,nope_dim,value_dim,scale}</c> (defaults: the full
/// layers' values, scale 1/sqrt(nope + rope)) and rope base <c>rope.base_sliding</c> (frequency factors <c>rope.freq_factors_sliding</c>); they attend
/// densely, without an indexer.</item>
/// <item>Sandwich norms (Hunyuan v4 Flash, GigaChat4): per layer optional <c>attention.out_norm.weight</c> / <c>mlp.out_norm.weight</c> RMS-normalize the
/// attention / feed-forward output before its residual add.</item>
/// <item>Gated norms (GigaChat4): a decoder norm (input, post-attention, sandwich and output norms, the compressed query and latent norms, and
/// the draft head's <c>mtp.layers.0.{embedding,hidden,output}_norm</c>) with
/// the sibling weights <c>{norm}.gate_up.weight</c> [r, D] / <c>{norm}.gate_down.weight</c> [D, r] is multiplied by
/// <c>norm.gate_scale</c> · sigmoid(gate_down · silu(gate_up · n)) of its own output n (<see cref="GatedRmsNorm"/>). <c>attention.q_latent_scale</c> /
/// <c>attention.latent_scale</c> (default 1) scale the normalized compressed query (also the indexer's query input) and latent.</item>
/// <item>Gated DeltaNet layers (GigaChat4): a layer with <c>linear_attention.qkv.weight</c> and <c>linear_attention.alpha.weight</c> is a
/// <see cref="GatedDeltaNetAttention"/> layer (scalar decay per value head, Qwen3-Next's layout; hyper-parameters <c>linear_attention.key_head_count</c>
/// etc. documented there) with a convolution window and a recurrent state instead of a latent cache, like the per-channel
/// <see cref="ChannelDeltaAttention"/> layers (Kimi-Linear, Ling 3, GLM-5.3-Flash, Raon-1).</item>
/// <item>Engram n-gram memory (DeepSeek-V4.1, Hunyuan v4 Flash; hyper-connected models only): <c>engram.*</c> (<see cref="EngramOptions"/>, weights on
/// <see cref="EngramMemory"/>).</item>
/// <item>Reasoning-effort steering (Raon-1): the per-layer vector <c>layers.{i}.mlp.steering</c> (f32 [H]) times a factor is added to those
/// layers' feed-forward output. With <c>reasoning_effort.{names,scales,default}</c> (string[], float[], string) the token graphs take the factor
/// per row (<see cref="Models.InputRole.SteeringScale"/>, the request's effort; properties <see cref="Models.WellKnown.ReasoningEfforts"/>);
/// otherwise, and in the embeddings graph, it is <c>mlp.steering_scale</c> (the default effort's factor, 0 = off).</item>
/// <item><c>final_logit_softcap</c> (logits = cap·tanh(logits/cap), 0 = off).</item>
/// <item><c>embedding_scale</c> (factor on the token embeddings), <c>residual_scale</c> (factor on each sub-layer output before its residual
/// add; MiniCPM's scale_depth/sqrt(layers)), <c>logit_scale</c> (factor on the final hidden state before the output head); all default 1.</item>
/// </list>
/// Weights: <c>token_embedding.weight</c> [V, H], <c>output_norm.weight</c>, <c>lm_head.weight</c> (optional, tied otherwise); per layer
/// <c>layers.{i}.</c>: <c>input_norm.weight</c>, the attention weights of <see cref="LatentAttention"/>, <c>post_attention_norm.weight</c>,
/// then either the dense <c>mlp.{gate,up,down}.weight</c> (no gate when not gated; gate and up may come fused as <c>mlp.gate_up.weight</c>, gate
/// rows first) or <c>mlp.router.weight</c> [E, H], optional
/// <c>mlp.router_bias</c> (f32 [E], added to the router scores for the expert choice only; the weights stay the unbiased scores),
/// rank-3 <c>mlp.experts.{gate,up,down}.weight</c> [E, N, K] and optional shared experts <c>mlp.shared.{gate,up,down}.weight</c>
/// (one MLP every token passes through, added to the routed sum).
/// </remarks>
internal sealed class LatentDecoderAdapter : IModelAdapter
{
    /// <inheritdoc/>
    public string Name => "Decoder-only transformer with multi-head latent attention";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => ["latent_decoder"];

    /// <inheritdoc/>
    /// <exception cref="InvalidDataException">The hyper-parameters are inconsistent (see <c>LatentDecoderHyperParameters.Read</c>).</exception>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var hp = LatentDecoderHyperParameters.Read(src);
        // A DFlash drafter (the draft auxiliary source, e.g. Mistral Small 4's DSpark drafter, #923) becomes the draft graph: the token graphs export
        // the inputs of the layers it fuses, and it replaces the NextN head.
        var drafter = sources.Auxiliary.GetValueOrDefault(AuxiliaryRoles.Draft);
        if (drafter is not null && !DflashDraftHead.IsDrafter(drafter))
        {
            throw new NotSupportedException($"The draft source '{drafter.Path}' is a '{drafter.Architecture}' model; latent_decoder targets take DFlash drafters only.");
        }

        var graphBuilder = new LatentDecoderGraphBuilder(src, options, hp, drafter is null ? null : DflashDraftHead.TargetLayers(drafter));

        // Vision tower (Kimi-VL, K2.5, K3.1): in the primary source or an auxiliary "mmproj" source, same canonical names either way.
        var visionSrc = sources.Auxiliary.GetValueOrDefault(AuxiliaryRoles.Mmproj) ?? src;
        var vision = VisionParameters.FromMetadata(visionSrc.Metadata, visionSrc.Architecture + ".vision.");
        if (vision is not null && visionSrc.Weight("vision.patch_embed.weight") is null)
        {
            // The config describes a tower whose weights the checkpoint does not have.
            vision = null;
        }

        // An mmproj file of a projector llama.cpp shares with plain decoders (pixtral: Mistral Large 4's tower, #927) resolves to "decoder"; its
        // tower is described by the canonical keys alone, so it is taken as well (the checks below still apply).
        bool sharedProjector = !ReferenceEquals(visionSrc, src) && string.Equals(visionSrc.Architecture, "decoder", StringComparison.OrdinalIgnoreCase);
        if (vision is not null && !sharedProjector && !string.Equals(visionSrc.Architecture, src.Architecture, StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"The vision tower source '{visionSrc.Path}' belongs to architecture '{visionSrc.Architecture}', not '{src.Architecture}'.");
        }

        if (vision is not null && (vision.DeepstackLayers.Length > 0 || vision.EmbeddingWidth != hp.HiddenSize || vision.Sam is not null || hp.PerLayerSize > 0))
        {
            throw new NotSupportedException(
                $"latent_decoder: the vision tower must produce {hp.HiddenSize}-wide rows without DeepStack blocks or SAM stages, for a model without per-layer inputs.");
        }

        var weights = src.Weights;
        var owned = new List<IDisposable>(src.OwnedResources);
        if (vision is not null && !ReferenceEquals(visionSrc, src))
        {
            var merged = new Dictionary<string, WeightInfo>(src.Weights, StringComparer.Ordinal);
            foreach (var (k, w) in visionSrc.Weights)
            {
                merged[k] = w;
            }

            weights = merged;
            owned.AddRange(visionSrc.OwnedResources);
        }

        var graphs = graphBuilder.BuildGraphs(multimodal: vision is not null);
        if (vision is not null)
        {
            var all = weights;
            graphs[WellKnown.VisionEncodeGraph] = VisionTowerGraph.Build(vision, n => all.TryGetValue(n, out var w) ? w : null);
        }

        var states = graphBuilder.States;
        IReadOnlyDictionary<string, object> draftProperties = MtpDraftHead.NextnProperties(graphBuilder.HasDraftHead);
        if (drafter is not null)
        {
            var merged = new Dictionary<string, WeightInfo>(weights, StringComparer.Ordinal);
            foreach (var (name, w) in DflashDraftHead.PrefixedWeights(drafter))
            {
                merged[name] = w;
            }

            weights = merged;
            owned.AddRange(drafter.OwnedResources);
            var draftStates = DflashDraftHead.States(drafter, options);
            states = [.. states, .. draftStates];
            graphs[WellKnown.DraftGraph] = DflashDraftHead.Build(drafter, n => merged.GetValueOrDefault(n), hp.HiddenSize, hp.PositionAxes, draftStates);
            if (DflashDraftHead.BuildContext(drafter, n => merged.GetValueOrDefault(n), hp.HiddenSize, hp.PositionAxes, draftStates) is { } context)
            {
                graphs[WellKnown.DraftContextGraph] = context;
            }

            draftProperties = DflashDraftHead.Properties(drafter);
        }

        var eos = new List<int>();
        if (src.Has(CanonicalKeys.TokenizerEosId))
        {
            eos.Add(src.Get<int>(CanonicalKeys.TokenizerEosId));
        }

        if (src.Has(CanonicalKeys.TokenizerEotId))
        {
            eos.Add(src.Get<int>(CanonicalKeys.TokenizerEotId));
        }

        var properties = new Dictionary<string, object>(draftProperties)
        {
            [WellKnown.VocabSize] = hp.Vocab,
            [WellKnown.ContextLength] = hp.ContextLength,
            [WellKnown.EmbeddingLength] = hp.HiddenSize,
            [WellKnown.PositionAxes] = hp.PositionAxes,
            [WellKnown.EosTokenIds] = eos.ToArray(),
            ["n_layer"] = hp.LayerCount,
            [WellKnown.CausalAttention] = true,
        };
        vision?.WriteProperties(properties);
        graphBuilder.Efforts?.WriteProperties(properties);
        if (graphBuilder.LongRopeThreshold > 0)
        {
            properties[WellKnown.GraphContextThreshold] = graphBuilder.LongRopeThreshold;
            properties[WellKnown.GraphLongContext] = graphBuilder.LongRope;
        }

        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = weights,
            Graphs = graphs,
            States = states,
            SourceMetadata = src.Metadata,
            OwnedResources = owned,
            Properties = properties,
        };
    }
}
