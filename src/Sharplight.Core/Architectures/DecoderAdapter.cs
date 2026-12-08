using Sharplight.Models;
using Sharplight.Scoring;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Generic decoder-only transformer (canonical arch <c>decoder</c>): Llama, Mistral, SmolLM, Qwen2/Qwen3, Gemma 2/3,
/// Phi-3 and friends are all this one graph with different hyper-parameters. Importers translate their format into
/// exactly the vocabulary below.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>decoder.*</c>):
/// <list type="bullet">
/// <item><c>layer_count</c>, <c>hidden_size</c>, <c>ffn_hidden_size</c>, <c>context_length</c>, <c>norm_eps</c> (RMS norm epsilon).</item>
/// <item><c>attention.head_count</c>, <c>attention.kv_head_count</c> (GQA), <c>attention.head_dim</c>;
/// optional <c>attention.scale</c> (default 1/sqrt(head_dim)); <c>attention.logit_softcap</c> (tanh soft-capping of scores, 0 = off);
/// <c>attention.sliding_window</c> (tokens) with <c>attention.sliding_layers</c> (int[layer_count], 1 = layer uses the window).</item>
/// <item><c>attention.value_dim</c> (value head size when it differs from the key head size, default <c>attention.head_dim</c>; the value cache and the
/// output projection input follow it, MiMo-V2) and <c>attention.value_scale</c> (constant factor on the attention output before the output projection, default 1).</item>
/// <item><c>attention.alibi_max_bias</c> (default 0 = off): ALiBi, every score gets the slope of its head times the key-minus-query distance added (BLOOM, MPT use 8; the
/// slopes are the ALiBi geometric sequence). Models with ALiBi have no rotary embedding (<c>rope.layers</c> all 0).</item>
/// <item><c>rope.dim</c> (rotated dims, partial rotary when less than head_dim), <c>rope.base</c>, <c>rope.style</c>
/// ("neox" = rotate-half pairs (i, i+dim/2), the default; "gptj" = interleaved pairs), <c>rope.local_base</c> (base of sliding layers,
/// default rope.base), <c>rope.attention_scale</c> (cos/sin magnitude factor of the rotated dimensions, e.g. yarn; like the frequency factors it applies to the layers that are not sliding).
/// Frequency scaling (llama3 / yarn / linear) is expressed as the optional weight <c>rope.freq_factors</c> (f32 [rope.dim/2], θ is divided by it)
/// which applies to the layers that are not sliding. Longrope (Phi-3) additionally carries <c>rope.freq_factors_long</c> and
/// <c>rope.original_context_length</c>: the long factors are used instead of the short ones when the configured context
/// (<see cref="AdapterOptions.ContextLength"/>, the model's <c>context_length</c> when unset) exceeds the original one. This is llama.cpp's
/// rule; HF switches on the current sequence length, which would leave already cached keys rotated with the other set, so a
/// KV-cached runtime picks once per model instance. Use a context &lt;= the original one for the short factors.
/// When <c>attention.sliding_window</c> is given without <c>attention.sliding_layers</c> (Mistral v0.1), every layer uses the window.</item>
/// <item><c>mlp.activation</c> ("silu" (default), "gelu" (erf), "gelu_tanh", "relu", "relu2" (squared ReLU), "xielu", "swiglu_oai"), <c>mlp.gated</c> (default true: act(gate)·up).
/// xIELU reads <c>mlp.xielu_beta</c> / <c>mlp.xielu_eps</c> and the per-layer scalar weights <c>layers.{i}.mlp.act.alpha_p</c> / <c>alpha_n</c> (effective values, already softplus-transformed);
/// SwiGLU-OAI (clamped, gpt-oss) reads <c>mlp.swiglu_alpha</c> (1.702) and <c>mlp.swiglu_limit</c> (7).</item>
/// <item>Building blocks of the generic layer: <c>norm.type</c> ("rms" (default) or "layer": mean-centred layer norm that also adds the sibling <c>*.bias</c> weights when present
/// and is non-parametric when the weight is absent, OLMo 1); <c>pre_norm</c> (default true; false = no norm in front of the sub-layers, OLMo 2 / EXAONE 4 normalize their outputs instead);
/// <c>residual.parallel</c> (default false: attention and MLP both read the layer input, x + attn(norm(x)) + mlp(norm'(x)); the MLP uses <c>post_attention_norm</c> when the layer has one and shares the attention norm otherwise);
/// <c>residual.scale</c> (factor on every sub-layer output before the residual add, muP); <c>residual.norm_preserving</c> (Beam: the i-th residual sum,
/// counting both sub-layers of every layer from i = 2, is out/√i + x·√((i−1)/i)); per-sub-layer learned residual weights
/// <c>layers.{i}.attention.residual_alpha</c> / <c>residual_beta</c> and <c>layers.{i}.mlp.residual_alpha</c> / <c>residual_beta</c> [H] (Muse Spark: α·x + β·out);
/// <c>attention.out_head_norm</c> (weight-less RMS norm of every head's attention output before the gate); <c>post_norm.weight_first</c>
/// (the sub-layer output norms multiply by their weight before normalizing); <c>attention.qk_norm_after_rope</c> (q/k norms after the rotary embedding, Hunyuan);
/// <c>attention.clip_qkv</c> (clamp of the q/k/v projections, OLMo 1); <c>attention.layer_head_counts</c> (per-layer query heads, OpenELM).
/// Optional weights: <c>position_embedding.weight</c> [positions, H] (learned absolute positions added to the token embeddings, GPT-2), <c>embedding_norm.weight</c> (+ <c>.bias</c>: the model's norm of the token embeddings, BLOOM), <c>lm_head.bias</c>, <c>*_norm.bias</c> (layer norm), <c>output_norm_2.weight</c> (+ <c>.bias</c>: a second norm after the output norm, XTTS).</item>
/// <item>Mixture of experts (a layer is MoE when it has <c>mlp.router.weight</c>; routing and expert weights are those of <see cref="MoeBlock"/>):
/// <c>moe.expert_count</c>, <c>moe.expert_used_count</c> (top-k per token), <c>moe.ffn_hidden_size</c> (the experts' inner size;
/// <c>ffn_hidden_size</c> then only describes dense layers) and the routing keys of <see cref="MoeOptions"/>: <c>moe.router_activation</c>
/// ("softmax" (default), "sigmoid", "softmax_topk", "sqrt_softplus"), <c>moe.normalize_weights</c> (default false), <c>moe.weights_scale</c>,
/// <c>moe.group_count</c> / <c>moe.group_used_count</c> / <c>moe.group_score</c> (group-limited top-k), <c>moe.weights_before_experts</c>,
/// <c>moe.shared_scale</c> (factor on the shared expert, default 1); optional selection bias <c>mlp.router_bias</c>, logit bias <c>mlp.router.bias</c>, per-expert biases <c>mlp.experts.*.bias</c> and a
/// shared expert <c>mlp.shared.*</c>. <c>moe.router_input</c> ("normed" (default) or "layer_input": the router reads the layer input
/// before the attention norm, SmallThinker). A layer with <c>mlp.routed_in_norm.weight</c> runs its dense MLP and its routed experts side by side
/// (Gemma 4 MoE): the dense MLP on the normed rows with its output normed by <c>mlp.dense_out_norm.weight</c>, the experts on
/// routed_in_norm(x) with their sum normed by <c>mlp.routed_out_norm.weight</c>, the router on x (with <c>mlp.router.input_scale</c>), and
/// <c>mlp.out_norm.weight</c> applied to the sum of both branches.</item>
/// <item>Token-activated adapters (Granite Switch): <c>adapter_tokens.weight</c> [V, 8] (see <see cref="Models.AdapterTokenTable"/>) and
/// <c>adapters.count</c> route every row to an adapter slot (<see cref="AdapterRouter"/>, a one-head causal attention with a KV cache of its own);
/// the q/k/v/o/gate/up/down projections with <c>{projection}.lora_a</c> [S, R, K] / <c>{projection}.lora_b</c> [S, N, R] add the row's
/// low-rank delta (<see cref="SwitchedLora"/>). No embeddings-input graph is built.</item>
/// <item><c>attention.causal</c> (default true). False makes a bidirectional encoder out of the decoder's layers (EuroBERT, NeoBERT, ModernBERT,
/// EmbeddingGemma, Llama embedding models): only <see cref="WellKnown.EmbedGraph"/> is built (mean pooling unless declared), every token attends to its
/// whole sequence, sliding windows are symmetric (keys less than <c>attention.sliding_window</c> positions away on either side), no KV cache and no
/// draft head; a layer without <c>input_norm.weight</c> has no norm in front of its attention. Optional <c>embedding_projection.{i}.weight</c>
/// (+ <c>.bias</c>) project the pooled embedding (sentence-transformers Dense modules). A GLiNER head (<see cref="GlinerSpanHead"/>, ModernBERT / Ettin
/// backbones) adds <see cref="WellKnown.ExtractEntitiesGraph"/> on the normed final hidden states, and for a bi-encoder
/// <see cref="WellKnown.EncodeEntityTypesGraph"/> (its label encoder built by <see cref="EncoderAdapter"/>). A bidirectional model that declares
/// <c>diffusion.shift_logits</c> is a masked-diffusion language model (Dream: true, LLaDA: false) and also gets <see cref="WellKnown.DenoiseGraph"/>.
/// A biological sequence model (<see cref="CanonicalKeys.BioSequenceAlphabet"/> set, with <c>mlm_head.*</c>; ESM-2) also gets
/// <see cref="WellKnown.PredictMaskedGraph"/> (<see cref="MaskedLmHead"/>), and with <c>contact_head.regression.weight</c> (ESM's contact head)
/// <see cref="WellKnown.PredictContactsGraph"/> (<see cref="ContactPredictionHead"/>). <c>token_dropout.mask_id</c> / <c>token_dropout.ratio</c> apply
/// ESM's token dropout to the packed graphs' token embeddings (<see cref="MaskedTokenDropout"/>).</item>
/// <item>Attention temperature (Llama 4, Mistral 3): <c>attention.temperature_scale</c> (β, 0 = off), <c>attention.temperature_length</c> (L),
/// <c>attention.temperature_offset</c> (o, default 0) and optional <c>attention.temperature_layers</c> (int[layer_count], default all): queries of
/// those layers are multiplied by log(floor((pos + o) / L) + 1)·β + 1, or with <c>attention.temperature_power</c> (Beam) by (1 + (pos + o) / L)^β. <c>attention.qk_norm_layers</c> (int[layer_count]) limits the
/// unweighted q/k norm to the flagged layers. Chunked attention <c>attention.chunk_size</c> with <c>attention.chunk_layers</c> (Llama 4)
/// limits each query to the keys of its own chunk. <c>rope.local_freq_factors</c> (bool): sliding layers use <c>rope.freq_factors</c> too (gpt-oss).</item>
/// <item><c>embedding_scale</c> (token embeddings are multiplied by it, default 1; Gemma sqrt(hidden_size)),
/// <c>embedding_norm</c> (bool: a weight-less RMS norm is applied to the (scaled) token embeddings), <c>embedding_norm.after_positions</c> (bool:
/// <c>embedding_norm.weight</c> normalizes the token embeddings after the token dropout and the added position embeddings, ESM-1b), <c>embedding_norm.media</c> (bool: <c>embedding_norm.weight</c> normalizes media rows too, ModernVBERT),
/// <c>logit_scale</c> (logits are multiplied by it, default 1, before the soft cap),
/// <c>final_logit_softcap</c> (logits = cap·tanh(logits/cap), 0 = off).</item>
/// <item>Per-layer variations (all optional int[] with <c>layer_count</c> entries, defaults from the scalar keys):
/// <c>attention.layer_head_dims</c>, <c>attention.layer_kv_head_counts</c>, <c>attention.kv_source_layers</c> (layer whose K/V cache this layer
/// reads; its own index when it owns one. A shared layer has no k/v projections and no cache of its own — Gemma 4 "KV sharing"),
/// <c>rope.layers</c> (1 = rotary on, 0 = NoPE layer; default all 1), <c>rope.local_dim</c> (rotated dims of sliding layers, default rope.dim).
/// <c>rope.sections</c> (int[4]: M-RoPE, the rotated frequencies are split over the position axes time, row, column, extra; the decode graphs then
/// take positions [T, 4]) with <c>rope.sections_interleaved</c> (default false: contiguous sections, Qwen2-VL; true: frequencies cycle through the
/// axes, Qwen3-VL) or <c>rope.sections_per_element</c> (default false; true: the sections partition the rotated elements two by two instead of the
/// rotation pairs, so the two elements of a pair can follow different axes: XD-RoPE, Hunyuan-VL).
/// <c>attention.qk_norm_unweighted</c> (bool: q/k get a weight-less RMS norm when the layer has no q/k norm weight),
/// <c>attention.v_norm</c> (bool: v gets a weight-less RMS norm), <c>post_norm_eps</c> (epsilon of attention.out_norm / mlp.out_norm, default norm_eps).
/// <c>attention.qk_norm_type</c> ("rms" (default) or "layer": the q/k norms are mean-centred layer norms that add <c>attention.{q,k}_norm.bias</c> when present)
/// with <c>attention.qk_norm_eps</c> (default norm_eps); a q/k norm weight of shape [heads, head_dim] gives every head its own gain and bias (Chameleon), one of heads · head_dim entries normalizes the
/// whole projection before the head split (OLMo 2; ESM C with "layer").
/// <c>logits.suppressed_ranges</c> (int[] of [start, end) pairs: those token ids get the lowest float as logit, Chameleon's image tokens).
/// <c>norm.groups</c> (RMS norms of the residual stream normalize G equal slices of the hidden size separately before the full-width weight,
/// default 1; K2-Horizon); <c>attention.gate_softplus_beta</c> (β of the softplus output gate, softplus(β·x)/β, default 1).</item>
/// <item>Routed value experts (MoVA, K2-Horizon): layers with <c>attention.value_experts.weight</c> [E, kv_heads · head_dim, H] compute their values as
/// Σ_k w_k·silu(W_k·h) over the experts their router picks (<see cref="ValueExperts"/>, keys <c>attention.value_experts.*</c> of
/// <see cref="ValueExpertOptions"/>) instead of the value projection.</item>
/// <item>Block-sparse attention (MiniMax-M3): <c>attention.block_indexer.*</c> (<see cref="BlockSparseIndexerOptions"/>) and per layer the weights
/// <c>attention.block_indexer.{q,k,q_norm,k_norm}.weight</c> (see <see cref="BlockSparseIndexer"/>): those layers attend only the key blocks their
/// indexer picks per key-value group. When the context does not exceed the budget the indexer is left out (every block would be picked).</item>
/// <item>Per-layer embeddings without <c>per_layer.embedding.weight</c> (EmbeddingGemma 2) use the projection part alone: input = norm(proj(e)·H^-½).</item>
/// <item>Per-layer embeddings (Gemma 3n/4 "PLE"; present when <c>per_layer.size</c> = P &gt; 0): weights <c>per_layer.embedding.weight</c> [V, L·P] (token ids past a table with fewer rows than <c>token_embedding.weight</c> read row 0),
/// <c>per_layer.model_projection.weight</c> [L·P, H], <c>per_layer.projection_norm.weight</c> [P]; per layer <c>layers.{i}.per_layer.{gate,projection}.weight</c>
/// ([P, H] / [H, P]) and <c>layers.{i}.per_layer.norm.weight</c>. Per-layer input = (norm(proj(e)·H^-½) + emb[token]·√P)·2^-½ with e the scaled token embedding;
/// each layer ends with x += norm(projection(act(gate(x)) · input_i)) (before <c>output_scale</c>).</item>
/// </list>
/// Weights: <c>token_embedding.weight</c> [V, H], <c>output_norm.weight</c>, <c>lm_head.weight</c> (optional, tied otherwise);
/// per layer <c>layers.{i}.</c>: <c>input_norm.weight</c> (in front of attention), <c>attention.{q,k,v,o}.weight</c> with optional
/// <c>.bias</c>, optional <c>attention.{q,k}_norm.weight</c> (per-head RMS norm before rope), optional <c>attention.out_norm.weight</c>
/// (norm of the attention output before the residual add), <c>post_attention_norm.weight</c> (in front of the MLP),
/// <c>mlp.{gate,up,down}.weight</c> (+ optional <c>.bias</c>; no gate when not gated), optional <c>mlp.out_norm.weight</c>,
/// optional <c>attention.sinks</c> (f32 [head_count]: a learned per-head logit that joins the softmax denominator without a value),
/// optional <c>attention.gate.weight</c> (sigmoid output gate of the attention: a separate projection of the layer input, with an optional
/// <c>attention.gate.bias</c>, one entry per head or per channel),
/// optional <c>output_scale</c> (f32 [1]: the layer's output is multiplied by it), optional BitNet sub-norms <c>attention.sub_norm.weight</c> /
/// <c>mlp.sub_norm.weight</c> (RMS norms of the inputs of the attention output and MLP down projections). A layer without <c>attention.v.weight</c> uses the
/// key projection (before its norm) as value (Gemma 4 attention_k_eq_v).
/// Optional vision tower (image input; requires <c>rope.sections</c>, except a two-stage tower of fixed-size views (<see cref="SamParameters"/>), whose
/// image rows take consecutive positions): hyper-parameters <c>decoder.vision.*</c> and weights <c>vision.*</c> as documented on
/// <see cref="VisionParameters"/>, in the primary source or an auxiliary <see cref="AuxiliaryRoles.Mmproj"/> source. The definition then has the
/// <see cref="WellKnown.VisionEncodeGraph"/> (and for a two-stage tower with tiles <see cref="SamParameters.TileGraph"/>) and
/// <see cref="WellKnown.DecodeMultimodalGraph"/> graphs (DeepStack blocks of the tower are added after
/// the first layers) and prompts are assembled by <see cref="Qwen35Multimodal"/>.
/// Optional audio tower (<c>decoder.audio.*</c>, <see cref="AudioTowerParameters"/>): the definition gets the audio tower's graph, the multimodal graph and a
/// speech-recognition description (<see cref="AudioLanguageModelDescription"/>); a <see cref="AudioTowerParameters.PooledWhisper"/> tower (MiniCPM-o) is chat audio
/// input instead, in the primary source or an auxiliary <see cref="AuxiliaryRoles.Audio"/> source whose keys, attachments and weights are merged into the
/// definition: it gets the tower's graph and the multimodal graph, no description (<c>LlmModel.CreateAudioPrompts</c>). Optional <c>decoder.embedding_input</c> (bool): the multimodal graph is
/// built for models fed with host-computed embedding rows; with <c>decoder.embedding_lookahead</c> (bool) it takes the attention lookahead input, so a
/// prompt's <c>MultimodalPrompt.Lookahead</c> makes blocks of rows attend to each other (pi0-FAST's prefix).
/// Semantics: RMS norm weights multiply directly (any "1 + w" convention is folded in by the importer); q/k rows are in
/// rotate-half (neox) order per head, whatever <c>rope.style</c> says about the pairing the rope op uses on them is the
/// importer's concern (a llama.cpp "normal"-rope checkpoint is un-permuted on import so canonical weights are format independent).
/// </remarks>
internal sealed class DecoderAdapter : IModelAdapter
{
    /// <inheritdoc/>
    public string Name => "Decoder-only transformer";
    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => ["decoder"];

    /// <inheritdoc/>
    /// <exception cref="InvalidDataException">The hyper-parameters are inconsistent (see <see cref="DecoderHyperParameters.Read"/>).</exception>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var hp = DecoderHyperParameters.Read(src);
        // A drafter becomes the draft graph. An EAGLE-3 or DFlash drafter: the decode graphs export the inputs of the layers it fuses; a shared-KV drafter
        // (Gemma 4 assistant): they export the final hidden state with the keys and values of the layers it attends.
        var drafter = sources.Auxiliary.GetValueOrDefault(AuxiliaryRoles.Draft);
        if (drafter is not null && !Eagle3DraftHead.IsDrafter(drafter) && !SharedKvDraftHead.IsDrafter(drafter) && !DflashDraftHead.IsDrafter(drafter))
        {
            throw new NotSupportedException($"The draft source '{drafter.Path}' is a '{drafter.Architecture}' model, not an EAGLE-3, DFlash or shared-KV drafter.");
        }

        var sharedKvDrafter = SharedKvDraftHead.IsDrafter(drafter) ? drafter : null;
        var dflash = DflashDraftHead.IsDrafter(drafter) ? drafter : null;
        var eagle = Eagle3DraftHead.IsDrafter(drafter) ? drafter : null;
        int[]? taps = eagle is not null ? Eagle3DraftHead.TargetLayers(eagle) : dflash is not null ? DflashDraftHead.TargetLayers(dflash) : null;
        var graphBuilder = new DecoderGraphBuilder(src, options, hp, taps,
            sharedKvDrafter is null ? null : SharedKvDraftHead.TargetKvLayers(sharedKvDrafter, hp));
        var graphs = graphBuilder.BuildGraphs();
        if (GlinerSpanHead.IsBiEncoder(src) && graphs.ContainsKey(WellKnown.ExtractEntitiesGraph))
        {
            // A GLiNER bi-encoder's label encoder is a BERT-family encoder of its own; its weights are the model's (bound by their prefixed names).
            var labelEncoder = new EncoderAdapter().Build(new ModelSourceSet { Primary = GlinerSpanHead.LabelEncoderSource(src) }, options);
            graphs[WellKnown.EncodeEntityTypesGraph] = labelEncoder.Graphs[WellKnown.EncodeEntityTypesGraph];
        }

        // Vision tower: in the primary source or an auxiliary "mmproj" source, same canonical names either way.
        var visionSrc = sources.Auxiliary.GetValueOrDefault(AuxiliaryRoles.Mmproj) ?? src;
        var vision = VisionParameters.FromMetadata(visionSrc.Metadata, visionSrc.Architecture + ".vision.");
        var weights = src.Weights;
        var owned = new List<IDisposable>(src.OwnedResources);
        if (vision is not null)
        {
            CheckVision(src, visionSrc, vision, hp);
            if (!ReferenceEquals(visionSrc, src))
            {
                var merged = new Dictionary<string, WeightInfo>(src.Weights, StringComparer.Ordinal);
                foreach (var (k, w) in visionSrc.Weights)
                {
                    merged[k] = w;
                }

                weights = merged;
                owned.AddRange(visionSrc.OwnedResources);
            }

            if (vision.Sam is { } sam)
            {
                // Fixed-size views: the global view and, when it differs, the local tile each get their own static graph.
                graphs[WellKnown.VisionEncodeGraph] = SamTowerGraph.Build(vision, visionSrc.Weight, WellKnown.VisionEncodeGraph, sam.GlobalSize);
                if (sam.Tiles && sam.TileSize != sam.GlobalSize)
                {
                    graphs[SamParameters.TileGraph] = SamTowerGraph.Build(vision, visionSrc.Weight, SamParameters.TileGraph, sam.TileSize);
                }
            }
            else
            {
                graphs[WellKnown.VisionEncodeGraph] = VisionTowerGraph.Build(vision, visionSrc.Weight);
            }
            if (graphBuilder.IsVisualEmbedder && vision.DeepstackLayers.Length != graphBuilder.VisualDeepstackLayers)
            {
                // The embed graph's media rows are as wide as the tower's output only when the tower's hyper-parameters are in the primary source.
                throw new NotSupportedException("decoder: a visual retrieval model's DeepStack tower must be described in the model's own source, not an mmproj.");
            }

            if (!graphBuilder.IsVisualEmbedder)
            {
                graphs[WellKnown.DecodeMultimodalGraph] = graphBuilder.BuildMultimodal(vision.DeepstackLayers.Length,
                    mediaLookahead: vision.ImageAttention != VisionParameters.CausalImageAttention,
                    slidingLayersOnly: vision.ImageAttention == VisionParameters.SlidingBidirectionalImageAttention,
                    blockBeyondWindow: vision.ImageAttention == VisionParameters.PrefixImageAttention, scaleMedia: vision.TextScaled);
            }

            if (graphs.ContainsKey(WellKnown.DraftGraph) && graphBuilder.BuildDraftMultimodal(vision.DeepstackLayers.Length) is { } draft)
            {
                graphs[WellKnown.DraftMultimodalGraph] = draft;
            }
        }

        // Chat audio input (MiniCPM-o's pooled Whisper tower, #777): in an auxiliary "audio" source (openbmb's audio GGUF) or the primary (a package
        // saved from such a pair). Gemma 4 unified's encoder-free waveform frames (#882) and E2B / E4B's conformer (#1337) come with the mmproj, whose other half is the vision tower,
        // or with the safetensors checkpoint itself (#2154); an mmproj's audio half replaces the checkpoint's.
        // The tower's graph joins the definition; LlmModel.CreateAudioPrompts compiles it and the rows enter through the multimodal graph.
        var metadata = src.Metadata;
        var attachments = src.Attachments;
        var chatAudioSrc = sources.Auxiliary.GetValueOrDefault(AuxiliaryRoles.Audio);
        var mmprojAudioSrc = chatAudioSrc is null && !ReferenceEquals(visionSrc, src) && AudioTowerParameters.From(visionSrc) is { IsChatInput: true } ? visionSrc : null;
        var towerSrc = chatAudioSrc ?? mmprojAudioSrc;
        if (AudioTowerParameters.From(towerSrc ?? src) is { IsChatInput: true } chatAudio)
        {
            var merged = new Dictionary<string, WeightInfo>(weights, StringComparer.Ordinal);
            if (towerSrc is not null)
            {
                if (!string.Equals(towerSrc.Architecture, src.Architecture, StringComparison.Ordinal))
                {
                    throw new NotSupportedException($"The audio tower source '{towerSrc.Path}' belongs to architecture '{towerSrc.Architecture}', not '{src.Architecture}'.");
                }

                if (chatAudioSrc is not null && AudioTowerParameters.From(src) is not null)
                {
                    throw new NotSupportedException($"{src.Architecture}: the model has an audio tower of its own besides the audio tower source '{towerSrc.Path}'.");
                }

                (metadata, attachments) = MergeAudioSource(src, towerSrc, merged);
                if (chatAudioSrc is not null)
                {
                    owned.AddRange(chatAudioSrc.OwnedResources);
                }
            }

            Graph.ComputeGraph tower;
            if (chatAudio.Tower == AudioTowerParameters.WaveformFrames)
            {
                tower = WaveformFramesAudioTowerGraph.Build(chatAudio, merged.GetValueOrDefault);
            }
            else if (chatAudio.Tower == AudioTowerParameters.Gemma4Conformer)
            {
                // Gemma 4 E2B / E4B (#1337): the gemma4a conformer of the llama.cpp mmproj, 30-s segments encoded on their own.
                tower = Gemma4AudioTowerGraph.Build(chatAudio, merged.GetValueOrDefault);
            }
            else if (chatAudio.Tower == AudioTowerParameters.ChunkedWhisper)
            {
                // Qwen2.5-Omni (#869): 2-s chunks encoded independently, pooled in pairs.
                foreach (var w in ChunkedWhisperAudioTowerGraph.DerivedWeights(chatAudio, merged.GetValueOrDefault).ToList())
                {
                    merged[w.Name] = w;
                }

                tower = ChunkedWhisperAudioTowerGraph.Build(chatAudio, merged.GetValueOrDefault);
            }
            else
            {
                foreach (var w in PooledWhisperAudioTowerGraph.DerivedWeights(chatAudio, merged.GetValueOrDefault).ToList())
                {
                    merged[w.Name] = w;
                }

                tower = PooledWhisperAudioTowerGraph.Build(chatAudio, merged.GetValueOrDefault);
            }

            weights = merged;
            long width = tower.Outputs[ChunkedAudioTowerGraph.EmbeddingsOutput].Shape[1].Fixed;
            if (width != hp.NEmbd)
            {
                throw new InvalidDataException($"The audio tower produces {width}-wide embeddings but the language model's hidden size is {hp.NEmbd}.");
            }

            graphs[ChunkedAudioTowerGraph.AudioEncodeGraph] = tower;
            if (!graphs.ContainsKey(WellKnown.DecodeMultimodalGraph))
            {
                graphs[WellKnown.DecodeMultimodalGraph] = graphBuilder.BuildMultimodal(0);
                if (graphs.ContainsKey(WellKnown.DraftGraph) && graphBuilder.BuildDraftMultimodal(0) is { } draft)
                {
                    graphs[WellKnown.DraftMultimodalGraph] = draft;
                }
            }
        }
        else if (chatAudioSrc is not null)
        {
            throw new NotSupportedException($"The '{AuxiliaryRoles.Audio}' source '{chatAudioSrc.Path}' has no chat audio tower ('{AudioTowerParameters.PooledWhisper}').");
        }

        // Audio tower (audio language models such as Qwen3-ASR): its rows replace the audio placeholders through the multimodal graph.
        ModelDescription? audioDescription = null;
        StateDefinition[] audioStreamStates = [];
        // MiniCPM-o's pooled Whisper tower and Gemma 4's waveform frames are chat audio input (above), not speech recognizers.
        if (AudioTowerParameters.From(src) is { IsChatInput: false } audio)
        {
            var prompt = AudioPromptSettings.From(src)
                ?? throw new NotSupportedException($"{src.Architecture}: an audio tower needs the audio prompt keys (audio.prompt.template).");
            var merged = new Dictionary<string, WeightInfo>(weights, StringComparer.Ordinal);
            bool whisper = audio.Tower == AudioTowerParameters.Whisper;
            bool causal = audio.Tower == AudioTowerParameters.Causal;
            var derived = whisper || causal ? WhisperAudioTowerGraph.DerivedWeights(audio, merged.GetValueOrDefault) : ChunkedAudioTowerGraph.DerivedWeights(audio, merged.GetValueOrDefault);
            foreach (var w in derived.ToList())
            {
                merged[w.Name] = w;
            }

            weights = merged;
            graphs[ChunkedAudioTowerGraph.AudioEncodeGraph] = causal ? CausalAudioTowerGraph.Build(audio, merged.GetValueOrDefault)
                : whisper ? WhisperAudioTowerGraph.Build(audio, merged.GetValueOrDefault)
                : ChunkedAudioTowerGraph.Build(audio, merged.GetValueOrDefault);
            if (causal)
            {
                // Live transcription (#1043): the stem and the incremental tower over per-layer key / value states.
                audioStreamStates = CausalAudioTowerGraph.StreamStates(audio);
                graphs[CausalAudioTowerGraph.StemGraph] = CausalAudioTowerGraph.BuildStem(audio, merged.GetValueOrDefault);
                graphs[CausalAudioTowerGraph.StreamGraph] = CausalAudioTowerGraph.BuildStream(audio, merged.GetValueOrDefault, audioStreamStates);
            }

            if (!graphs.ContainsKey(WellKnown.DecodeMultimodalGraph))
            {
                graphs[WellKnown.DecodeMultimodalGraph] = graphBuilder.BuildMultimodal(0);
                if (graphs.ContainsKey(WellKnown.DraftGraph) && graphBuilder.BuildDraftMultimodal(0) is { } draft)
                {
                    graphs[WellKnown.DraftMultimodalGraph] = draft;
                }
            }

            audioDescription = AudioLanguageModelDescription.Build(src, audio, prompt, graphs, weights);
        }

        // Models whose every input row is an embedding the host computes (Chatterbox's T3: conditioning, text and speech rows with learned positions).
        // (A bidirectional model has no decode graph; its denoise graph takes the embedding rows itself.)
        if (!graphs.ContainsKey(WellKnown.DecodeMultimodalGraph) && graphs.ContainsKey(WellKnown.DecodeGraph) && src.Arch("embedding_input", false))
        {
            // decoder.embedding_lookahead: the prompt's MultimodalPrompt.Lookahead makes blocks of rows bidirectional (pi0-FAST's image + prompt prefix).
            graphs[WellKnown.DecodeMultimodalGraph] = graphBuilder.BuildMultimodal(0, mediaLookahead: src.Arch("embedding_lookahead", false));
        }

        var states = graphBuilder.States;
        var draftProperties = new Dictionary<string, object>(MtpDraftHead.NextnProperties(graphBuilder.HasDraftHead));
        if (eagle is not null)
        {
            var merged = new Dictionary<string, WeightInfo>(weights, StringComparer.Ordinal);
            foreach (var (name, w) in Eagle3DraftHead.PrefixedWeights(eagle))
            {
                merged[name] = w;
            }

            weights = merged;
            owned.AddRange(eagle.OwnedResources);
            var draftStates = Eagle3DraftHead.States(eagle, options);
            states = [.. states.Where(st => !st.Group.StartsWith("mtp.", StringComparison.Ordinal)), .. draftStates];
            graphs[WellKnown.DraftGraph] = Eagle3DraftHead.Build(eagle, n => merged.GetValueOrDefault(n), hp.NEmbd, hp.PositionAxes, draftStates);
            draftProperties = new Dictionary<string, object> { [WellKnown.DraftLayers] = 1, [WellKnown.DraftHiddenSource] = Eagle3DraftHead.TapsOutput };
            if (Eagle3DraftHead.TokenMap(eagle) is { } tokenMap)
            {
                draftProperties[WellKnown.DraftTokenMap] = tokenMap;
            }
        }
        else if (dflash is not null)
        {
            var merged = new Dictionary<string, WeightInfo>(weights, StringComparer.Ordinal);
            foreach (var (name, w) in DflashDraftHead.PrefixedWeights(dflash))
            {
                merged[name] = w;
            }

            weights = merged;
            owned.AddRange(dflash.OwnedResources);
            var draftStates = DflashDraftHead.States(dflash, options);
            states = [.. states.Where(st => !st.Group.StartsWith("mtp.", StringComparison.Ordinal)), .. draftStates];
            graphs[WellKnown.DraftGraph] = DflashDraftHead.Build(dflash, n => merged.GetValueOrDefault(n), hp.NEmbd, hp.PositionAxes, draftStates);
            if (DflashDraftHead.BuildContext(dflash, n => merged.GetValueOrDefault(n), hp.NEmbd, hp.PositionAxes, draftStates) is { } context)
            {
                graphs[WellKnown.DraftContextGraph] = context;
            }

            draftProperties = DflashDraftHead.Properties(dflash);
        }
        else if (sharedKvDrafter is not null)
        {
            var draft = SharedKvDraftHead.Build(sharedKvDrafter, options, src.Weight("token_embedding.weight")!, hp);
            var merged = new Dictionary<string, WeightInfo>(weights, StringComparer.Ordinal);
            foreach (var w in draft.Weights)
            {
                merged[w.Name] = w;
            }

            weights = merged;
            owned.AddRange(sharedKvDrafter.OwnedResources);
            states = [.. states.Where(st => !st.Group.StartsWith("mtp.", StringComparison.Ordinal)), .. draft.States];
            graphs[WellKnown.DraftGraph] = draft.Graph;
            draftProperties = new Dictionary<string, object>
            {
                [WellKnown.DraftLayers] = draft.Layers,
                [WellKnown.DraftHiddenSource] = SharedKvDraftHead.FeaturesOutput,
                [WellKnown.DraftAnchored] = true,
            };
        }

        if (eagle is not null || dflash is not null || sharedKvDrafter is not null)
        {
            // A separate drafter replaces the NextN head: the multimodal variant of that head no longer applies.
            graphs.Remove(WellKnown.DraftMultimodalGraph);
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

        var props = new Dictionary<string, object>(draftProperties)
        {
            [WellKnown.VocabSize] = hp.Vocab,
            [WellKnown.ContextLength] = hp.ContextLength,
            [WellKnown.EmbeddingLength] = hp.NEmbd,
            [WellKnown.PositionAxes] = hp.PositionAxes,
            [WellKnown.EosTokenIds] = eos.ToArray(),
            ["n_layer"] = hp.NLayer,
            [WellKnown.EmbeddingPooling] = graphBuilder.Pooling,
            [WellKnown.EmbeddingNormalize] = graphBuilder.Normalize,
            [WellKnown.CausalAttention] = hp.Causal,
            [WellKnown.ClassifierLabelCount] = hp.Causal ? hp.Vocab
                : SequenceClassifierHead.IsPresent(src) ? SequenceClassifierHead.LabelCount(src)
                : TokenClassifierHead.IsPresent(src) ? TokenClassifierHead.LabelCount(src) : hp.Vocab,
        };
        if (SpanScoring.IsPresent(src))
        {
            props[WellKnown.SpanHeadType] = SpanScoring.HeadType(src);
            DecisionCalibration.CopyToProperties(src.Metadata, props);
        }

        if (graphBuilder.IsDiffusion)
        {
            props[WellKnown.DiffusionShiftLogits] = src.Arch("diffusion.shift_logits", false);
        }

        if (hp.RopeSectionsPerElement)
        {
            // XD-RoPE rotates text tokens on every axis, the extra one included.
            props[WellKnown.TextPositionAxes] = DecoderHyperParameters.MRopeAxes;
        }

        vision?.WriteProperties(props);
        if (graphBuilder.LongRopeThreshold > 0)
        {
            props[WellKnown.GraphContextThreshold] = graphBuilder.LongRopeThreshold;
            props[WellKnown.GraphLongContext] = graphBuilder.LongRope;
        }

        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = weights,
            Graphs = graphs,
            States = [.. states, .. audioStreamStates],
            SourceMetadata = metadata,
            OwnedResources = owned,
            Properties = props,
            Description = audioDescription,
            Attachments = audioDescription is not null || graphs.ContainsKey(ChunkedAudioTowerGraph.AudioEncodeGraph) ? attachments : new Dictionary<string, IWeightSource>(),
        };
    }

    /// <summary>
    /// Merges a chat audio tower source into the language model's: its <c>audio.*</c> weights into <paramref name="weights"/>, its
    /// <c>&lt;arch&gt;.audio.*</c> keys (tower and feature extractor) and attachments (the mel filter bank) into the returned metadata and attachments,
    /// so the definition describes the pair as one source (and a package saved from it loads without the companion).
    /// </summary>
    private static (IReadOnlyDictionary<string, object> Metadata, IReadOnlyDictionary<string, IWeightSource> Attachments) MergeAudioSource(
        ModelSource src, ModelSource audio, Dictionary<string, WeightInfo> weights)
    {
        // An mmproj's audio half replaces the checkpoint's own tower (a Gemma 4 safetensors checkpoint has one since #2154), as its vision half does.
        foreach (var name in weights.Keys.Where(k => k.StartsWith(AudioTowerParameters.WeightPrefix, StringComparison.Ordinal)).ToList())
        {
            weights.Remove(name);
        }

        foreach (var (name, w) in audio.Weights)
        {
            if (name.StartsWith(AudioTowerParameters.WeightPrefix, StringComparison.Ordinal))
            {
                weights[name] = w;
            }
        }

        string prefix = audio.Architecture + ".audio.";
        var metadata = src.Metadata.Where(p => !p.Key.StartsWith(prefix, StringComparison.Ordinal)).ToDictionary(StringComparer.Ordinal);
        foreach (var (key, value) in audio.Metadata)
        {
            if (key.StartsWith(prefix, StringComparison.Ordinal))
            {
                metadata[key] = value;
            }
        }

        var attachments = new Dictionary<string, IWeightSource>(src.Attachments, StringComparer.Ordinal);
        foreach (var (key, value) in audio.Attachments)
        {
            attachments.TryAdd(key, value);
        }

        return (metadata, attachments);
    }

    private static void CheckVision(ModelSource src, ModelSource visionSrc, VisionParameters vision, DecoderHyperParameters hp)
    {
        if (!string.Equals(visionSrc.Architecture, src.Architecture, StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"The vision tower source '{visionSrc.Path}' belongs to architecture '{visionSrc.Architecture}', not '{src.Architecture}'.");
        }

        if (hp.RopeSections.Length == 0 && hp.PositionAxes != 1 && vision.Sam is null && vision.ImagePositions != VisionParameters.GroupedImagePositions)
        {
            throw new NotSupportedException(
                "decoder: image input needs M-RoPE (rope.sections) or a single position axis unless the tower's image positions are grouped; the image prompt layout places image rows on a 2-D position grid.");
        }

        if (vision.OutHiddenSize != hp.NEmbd)
        {
            throw new InvalidDataException($"The vision tower produces {vision.OutHiddenSize}-wide embeddings but the language model's hidden size is {hp.NEmbd}.");
        }

        if (vision.DeepstackLayers.Length >= hp.LogicalLayers)
        {
            throw new InvalidDataException($"The vision tower has {vision.DeepstackLayers.Length} DeepStack layers but the language model only {hp.LogicalLayers} layers.");
        }
    }
}
