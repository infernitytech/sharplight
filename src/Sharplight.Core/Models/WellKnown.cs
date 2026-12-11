namespace Sharplight.Models;

/// <summary>Well-known graph and property names shared by adapters and runtimes.</summary>
public static class WellKnown
{
    /// <summary>Name of the autoregressive decoder graph: token ids in, logits out, advancing the KV cache.</summary>
    public const string DecodeGraph = "decode";
    /// <summary>
    /// Word alignment of an encoder-decoder speech model (Whisper): the inputs of <see cref="DecodeGraph"/> without a KV cache (tokens [T] and
    /// positions [T, 1] of the whole prompt and text, spans [T, 2] = (0, T) per row, the window's <see cref="InputRole.EncoderOutput"/> [E, width] with a fixed E, the rows of a full window) in; <see cref="AlignmentScoresOutput"/>
    /// f32 [A · T, E] out: the scaled query-key products of the cross-attention of the <c>speech.alignment_heads</c> (A heads, in their order,
    /// T rows each, before the softmax).
    /// </summary>
    public const string AlignGraph = "align";
    /// <summary>Name of the cross-attention score output of <see cref="AlignGraph"/>.</summary>
    public const string AlignmentScoresOutput = "alignment_scores";
    /// <summary>Name of the graph that turns preprocessed image patches into embeddings for the decoder.</summary>
    public const string VisionEncodeGraph = "vision_encode";
    /// <summary>
    /// Image-encoder graph of the vision task layer (ImageEncoderAdapter): input <c>patches</c> f32 [N, in_channels·patch²] (the normalized image cut
    /// into patches in raster order, each flattened channel-major), outputs <see cref="PooledOutput"/> f32 [1, hidden] (pooled, normed
    /// image embedding) and optionally <see cref="LogitsOutput"/> f32 [1, labels] (classifier head).
    /// </summary>
    public const string ImageEncodeGraph = "image_encode";
    /// <summary>
    /// The text tower of a dual-encoder (image + text) model: tokens i32 [L] (L fixed by the component, padded by the host) and <c>pool_index</c> i32 [1]
    /// (the row to pool) in; <see cref="PooledOutput"/> f32 [1, dim] (the text embedding in the image embedding space) and optionally the zero-shot
    /// <c>logit_scale</c> and <c>logit_bias</c> [1] out.
    /// </summary>
    public const string TextEncodeGraph = "text_encode";
    /// <summary>
    /// A set-prediction object detector: <c>pixels</c> f32 [1, 3, H, W] (the normalized image) in; <see cref="LogitsOutput"/> f32 [Q, C] (per query
    /// class scores) and <see cref="BoxesOutput"/> f32 [Q, 4] (center x, center y, width, height as fractions of the model input) out.
    /// </summary>
    public const string DetectGraph = "detect";
    /// <summary>Name of the box output of <see cref="DetectGraph"/>.</summary>
    public const string BoxesOutput = "boxes";
    /// <summary>
    /// Dense depth estimation: <c>patches</c> f32 [N, 3 · patch²] (the host-patchified normalized image, as <see cref="ImageEncodeGraph"/>) in;
    /// <see cref="DepthOutput"/> f32 [1, 1, H, W] (relative inverse depth at the model input resolution) out.
    /// </summary>
    public const string DepthGraph = "estimate_depth";
    /// <summary>Name of the depth map output of <see cref="DepthGraph"/>.</summary>
    public const string DepthOutput = "depth";
    /// <summary>
    /// Per-pixel (semantic) segmentation: <c>pixels</c> f32 [1, 3, H, W] (the normalized image) in; <see cref="SemanticLogitsOutput"/> f32 [1, K, h, w] (class scores
    /// per pixel at the model's output resolution, often a fraction of the input) out.
    /// </summary>
    public const string SemanticSegmentGraph = "segment_semantic";
    /// <summary>Name of the class score output of <see cref="SemanticSegmentGraph"/>.</summary>
    public const string SemanticLogitsOutput = "semantic_logits";
    /// <summary>
    /// Mask-classification (universal) segmentation, e.g. Mask2Former: <c>pixels</c> f32 [1, 3, H, W] (the normalized image) in; <see cref="LogitsOutput"/> f32 [Q, K + 1]
    /// (per query class logits, the last class "no object") and <see cref="MaskLogitsOutput"/> f32 [Q, h, w] (per query mask logits at the model's mask resolution) out.
    /// The host turns them into instances or panoptic segments (<c>Sharplight.Vision.IUniversalSegmenter</c>).
    /// </summary>
    public const string SegmentQueriesGraph = "segment_queries";
    /// <summary>Name of the per-query mask logits output of <see cref="SegmentQueriesGraph"/>.</summary>
    public const string MaskLogitsOutput = "mask_logits";
    /// <summary>
    /// Promptable segmentation, image stage: <c>pixels</c> f32 [1, 3, H, W] (the normalized image) in; the image embedding <see cref="SegmentEmbeddingOutput"/>
    /// [h·w, C] (rows in raster order) and the two high-resolution feature maps <see cref="SegmentFeatures0Output"/> and <see cref="SegmentFeatures1Output"/> ([1, C, H, W]) out. Run once per image.
    /// </summary>
    public const string SegmentEncodeGraph = "segment_encode";
    /// <summary>
    /// Promptable segmentation, prompt stage: the three outputs of <see cref="SegmentEncodeGraph"/> (inputs of the same names), <c>point_coords</c> f32 [P, 2]
    /// (x, y in pixels of the model input) and <c>point_kinds</c> i32 [P] (<c>Sharplight.Vision.SegmentPromptKinds</c>) in; <see cref="SegmentMasksOutput"/> f32 [M, h', w']
    /// (mask logits at the model's mask resolution: row 0 the single-mask candidate, the others the multi-mask candidates), <see cref="SegmentScoresOutput"/> f32 [M]
    /// (predicted IoU per candidate) and <see cref="SegmentObjectOutput"/> f32 [1] (object presence logit) out. P is the symbol <see cref="SegmentPointSymbol"/>.
    /// </summary>
    public const string SegmentDecodeGraph = "segment_decode";
    /// <summary>Name of the image embedding output of <see cref="SegmentEncodeGraph"/>.</summary>
    public const string SegmentEmbeddingOutput = "embedding";
    /// <summary>Name of the highest-resolution feature output of <see cref="SegmentEncodeGraph"/>.</summary>
    public const string SegmentFeatures0Output = "features_0";
    /// <summary>Name of the second feature output of <see cref="SegmentEncodeGraph"/>.</summary>
    public const string SegmentFeatures1Output = "features_1";
    /// <summary>Name of the mask logits output of <see cref="SegmentDecodeGraph"/>.</summary>
    public const string SegmentMasksOutput = "masks";
    /// <summary>Name of the IoU score output of <see cref="SegmentDecodeGraph"/>.</summary>
    public const string SegmentScoresOutput = "scores";
    /// <summary>Name of the object presence output of <see cref="SegmentDecodeGraph"/>.</summary>
    public const string SegmentObjectOutput = "object_score";
    /// <summary>Symbol of the prompt point count of <see cref="SegmentDecodeGraph"/>.</summary>
    public const string SegmentPointSymbol = "P";
    /// <summary>
    /// Image upscaling: <c>pixels</c> f32 [1, 3, H, W] (RGB in 0..1) in; <see cref="UpscaledOutput"/> f32 [1, 3, H · s, W · s] (RGB, about 0..1) out. The size is fixed
    /// per graph (the <see cref="UpscaleHeightDimension"/> and <see cref="UpscaleWidthDimension"/> of <see cref="AdapterOptions.Dimensions"/> rebuild it for other sizes).
    /// </summary>
    public const string UpscaleGraph = "upscale";
    /// <summary>Name of the image output of <see cref="UpscaleGraph"/>.</summary>
    public const string UpscaledOutput = "upscaled";
    /// <summary>Dimension name of the input height of <see cref="UpscaleGraph"/>.</summary>
    public const string UpscaleHeightDimension = "height";
    /// <summary>Dimension name of the input width of <see cref="UpscaleGraph"/>.</summary>
    public const string UpscaleWidthDimension = "width";
    /// <summary>Name of the pooled embedding output of <see cref="ImageEncodeGraph"/>.</summary>
    public const string PooledOutput = "pooled";
    /// <summary>Decoder taking token ids, an embeddings input and a per-row mask (<see cref="InputRole.EmbeddingMask"/>): text mixed with media embeddings.</summary>
    public const string DecodeMultimodalGraph = "decode_multimodal";
    /// <summary>Symbol of the token (row) count of a graph execution.</summary>
    public const string TokenSymbol = "T";
    /// <summary>Symbol of the context length that sizes KV caches.</summary>
    public const string ContextSymbol = "ctx";
    /// <summary>Runtime scalar: number of tokens already in the KV cache before this execution.</summary>
    public const string PastScalar = "n_past";
    /// <summary>
    /// Runtime scalar: the first row of the per-source states (cached cross-attention keys and values) that the current pass writes; 0
    /// for models that write the whole source at once.
    /// </summary>
    public const string SourcePastScalar = "source_past";
    /// <summary>Symbol of the run count of a multi-sequence graph (rows of <see cref="InputRole.SequenceRuns"/>).</summary>
    public const string RunSymbol = "U";
    /// <summary>
    /// Symbol of the length of the <see cref="InputRole.AttentionLookahead"/> input: T when some row of the pass looks ahead, 1 otherwise
    /// (bounded by the maximum token count).
    /// </summary>
    public const string LookaheadSymbol = "A";
    /// <summary>
    /// Symbol of the row count of the layers that compute only the <see cref="InputRole.PrunedRows"/> (#1317), bounded by the maximum token count.
    /// </summary>
    public const string PrunedSymbol = "P";
    /// <summary>
    /// Runtime scalar of the single-sequence form of a graph with <see cref="InputRole.PrunedRows"/>: the position of the first pruned row
    /// (<see cref="PastScalar"/> plus its row in the pass), the offset of the pruned layers' cached attention.
    /// </summary>
    public const string PrunedPastScalar = "pruned_past";

    /// <summary>
    /// Symbol of the length of the <see cref="InputRole.PrunedAttentionLookahead"/> input (#1326): <see cref="PrunedSymbol"/> when some pruned
    /// row looks ahead, 1 otherwise (bounded by the maximum token count).
    /// </summary>
    public const string PrunedLookaheadSymbol = "PA";

    /// <summary>
    /// Symbol of a step's kernel form in programs compiled with <see cref="Runtime.CompileOptions.RowInvariantRows"/> (#794): 1 for a
    /// speculative verification step, whose rows take the row-invariant kernels, 0 for any other step (prompt chunks, plain decode
    /// rows), which takes the kernels a compile without row-invariant rows makes. Unbound, it counts as 1 (bound 1).
    /// </summary>
    public const string RowInvariantStepSymbol = "row_invariant";

    /// <summary>
    /// Symbol of whether a multi-sequence step's runs table may hold empty runs (runs of 0 rows, #1057): 1 for a step padded to a shape
    /// bucket (<c>EngineOptions.StepShapeBuckets</c>: the run table filled up to the slot count), 0 for a step whose
    /// every run has rows, so that the longest run has at most rows - runs + 1 rows. Kernel choices that rely on that bound (the mixed
    /// attention step skipping its flash half when no run can be long) apply only at 0. Unbound, it counts as 1 (bound 1).
    /// </summary>
    public const string EmptyRunsStepSymbol = "empty_runs";

    /// <summary>
    /// Symbol of whether a multi-sequence step has a run shorter than <see cref="Runtime.CompileOptions.BatchInvariantFlashRunRows"/> rows (#1453):
    /// 0 when every run is at least that long (prompt chunks only), 1 otherwise. Batch-invariant compiles (<see cref="Runtime.CompileOptions.BatchInvariant"/>)
    /// run split-K decoding for the short runs at every step and skip its launches at 0. Unbound, it counts as 1 (bound 1).
    /// </summary>
    public const string ShortRunsStepSymbol = "short_runs";

    /// <summary>
    /// Symbol of whether every row of a multi-sequence step sees at most <see cref="ShortContextRows"/> positions of its sequence (its cache
    /// rows before the step plus the step's rows up to itself, #2849): 1 for such a prompt-bearing step, 0 otherwise. A sparse attention
    /// whose selection then holds every visible position (an IndexerTopK budget of at least that many positions) runs as dense causal
    /// attention at 1 (flash kernels sharing each key tile among query rows) and on its selection kernel at 0. Unbound, it counts as 0.
    /// </summary>
    public const string ShortContextStepSymbol = "short_context";

    /// <summary>Positions per row up to which a step counts as short (<see cref="ShortContextStepSymbol"/>).</summary>
    public const int ShortContextRows = 2048;

    /// <summary>
    /// Packed-sequence graph that turns a batch of sequences into one vector each (embedding models): inputs token ids [T],
    /// positions [T, 1] (each sequence starting at 0), optional token types [T], <see cref="InputRole.RowSpans"/> and
    /// <see cref="InputRole.SequenceSpans"/> [B, 2]; output <see cref="EmbeddingsOutput"/> [B, H] (pooled as the model's
    /// <see cref="EmbeddingPooling"/> property says and L2-normalized when <see cref="EmbeddingNormalize"/> is set) — or, for
    /// pooling "none", [T, H] (one vector per token).
    /// </summary>
    public const string EmbedGraph = "embed";
    /// <summary>
    /// Packed-sequence graph with the same inputs as <see cref="EmbedGraph"/> that scores each sequence with a head:
    /// output <see cref="LogitsOutput"/> [B, C] (cross-encoder classifier: C labels; decoder: the language model head over the
    /// sequence's last row, C = vocabulary).
    /// </summary>
    public const string ClassifyGraph = "classify";
    /// <summary>
    /// Packed-sequence graph of a token classifier (NER, part-of-speech tagging: <c>*ForTokenClassification</c>) with the inputs of
    /// <see cref="EmbedGraph"/>: output <see cref="LogitsOutput"/> [T, C], one row of C label logits per token of the packed sequences.
    /// </summary>
    public const string TokenClassifyGraph = "classify_tokens";
    /// <summary>
    /// Packed-sequence graph of a sparse (SPLADE) model with the inputs of <see cref="EmbedGraph"/>: the masked-LM logits of every token,
    /// max-pooled over each sequence and activated as the model's <see cref="Models.CanonicalKeys.SparseActivation"/> says; output
    /// <see cref="SparseEmbeddingsOutput"/> [B, V] (one weight per vocabulary entry, mostly zero). Models with
    /// <see cref="Models.CanonicalKeys.SparsePositionTopK"/> = k emit [T, 2k] instead: per token its k largest logits, then their vocabulary
    /// indices (as floats); the embedder activates, folds (<see cref="SparseFoldIndexWeight"/>) and pools them.
    /// </summary>
    public const string SparseEmbedGraph = "sparse_embed";
    /// <summary>
    /// Packed-sequence graph of a masked language model over biological sequences (<see cref="Models.CanonicalKeys.BioSequenceAlphabet"/> set: ESM-2)
    /// with the inputs of <see cref="EmbedGraph"/>: output <see cref="TokenFeaturesOutput"/> [T, V + H], per token the masked-LM logits over the
    /// V vocabulary entries followed by the H values of the final (normed) hidden state.
    /// </summary>
    public const string PredictMaskedGraph = "predict_masked";
    /// <summary>Name of the output of <see cref="PredictMaskedGraph"/>.</summary>
    public const string TokenFeaturesOutput = "token_features";
    /// <summary>
    /// Packed-sequence graph of a biological sequence model with a contact-prediction head (ESM's <c>contact_head</c>) with the inputs of
    /// <see cref="EmbedGraph"/>: output <see cref="AttentionQueriesKeysOutput"/> [T, channels · 2·D], every attention layer's rotated queries
    /// (multiplied by the attention scale) and keys, from which the client computes the attention maps and the contact map on the host.
    /// </summary>
    public const string PredictContactsGraph = "predict_contacts";
    /// <summary>Name of the output of <see cref="PredictContactsGraph"/>: per row and channel (layer-major, then head) D query values, then D key values.</summary>
    public const string AttentionQueriesKeysOutput = "attention_qk";
    /// <summary>
    /// Packed-sequence graph of a protein language model with a folding head (ESMFold) with the inputs of <see cref="EmbedGraph"/>: output
    /// <see cref="FoldingSequenceStateOutput"/> [T, C_s], per token the folding trunk's initial sequence state (every hidden state of the language
    /// model mixed and projected); the folding trunk and the structure module run on the host.
    /// </summary>
    public const string PredictStructureGraph = "predict_structure";
    /// <summary>Name of the output of <see cref="PredictStructureGraph"/>.</summary>
    public const string FoldingSequenceStateOutput = "sequence_state";
    /// <summary>Name of the output of <see cref="SparseEmbedGraph"/>.</summary>
    public const string SparseEmbeddingsOutput = "sparse_embeddings";
    /// <summary>
    /// Inference-free query weights of a sparse model (f32 [V], read on the host): a query is its tokens (no special tokens), each weighted
    /// by its entry (sentence-transformers' SparseStaticEmbedding, the query side of OpenSearch's doc-only models).
    /// </summary>
    public const string SparseQueryWeight = "sparse_query.weight";
    /// <summary>
    /// Vocabulary folding of a sparse model (integer [V], read on the host): entry i's weight moves to entry index[i] (the largest weight wins;
    /// Linkup SparseUp's vocab_fold_index merges case and leading-space variants of a word).
    /// </summary>
    public const string SparseFoldIndexWeight = "sparse_fold.index";
    /// <summary>Name of the embedding graph output (pooled vectors).</summary>
    public const string EmbeddingsOutput = "embeddings";
    /// <summary>Name of the logits output of the decoder and classifier graphs.</summary>
    public const string LogitsOutput = "logits";
    /// <summary>
    /// Name of the hidden-state output [T, H] of the decoder graphs: what the language model head reads (after the final norm),
    /// and what a draft head (<see cref="DraftGraph"/>) takes as its <see cref="InputRole.HiddenStates"/> input.
    /// </summary>
    public const string HiddenOutput = "hidden";
    /// <summary>
    /// Multi-token-prediction draft head (MTP / NextN layers) of a decoder, for speculative decoding: inputs token ids [T] (the
    /// token following each row's position), <see cref="InputRole.HiddenStates"/> [T, H] (the target decoder's
    /// <see cref="HiddenOutput"/> at that position, or for chained drafts this graph's own <see cref="HiddenOutput"/>), positions
    /// (the target positions of the hidden states) and output rows; outputs <see cref="LogitsOutput"/> [R, V] (the token two
    /// positions ahead) and <see cref="HiddenOutput"/> [T, H] (fed back for the next draft). Attention-only state (its own KV cache).
    /// </summary>
    public const string DraftGraph = "mtp_draft";
    /// <summary>
    /// The <see cref="DraftGraph"/> of a model with a vision or audio tower, with the media inputs of <see cref="DecodeMultimodalGraph"/>
    /// (<see cref="InputRole.Embeddings"/> and <see cref="InputRole.EmbeddingMask"/>): a row whose next row is an image or audio row combines
    /// that row's embedding, not its placeholder token's, with the target's hidden state.
    /// </summary>
    public const string DraftMultimodalGraph = "mtp_draft_multimodal";
    /// <summary>
    /// The context pass of a block drafter's <see cref="DraftGraph"/> (DFlash / DSpark): inputs the target features [T, F] alone
    /// (<see cref="InputRole.HiddenStates"/>), positions and output rows; writes the drafter's cache rows of context rows (each layer's keys and
    /// values of the target features) and nothing else, where the draft graph runs all of its layers over them. Its output is a placeholder.
    /// Compiled in the draft graph's state scope (shared caches) for the steps that only feed context rows.
    /// </summary>
    public const string DraftContextGraph = "mtp_draft_context";
    /// <summary>Number of draft (MTP / NextN) layers a model ships (int; 0 or absent: no <see cref="DraftGraph"/>).</summary>
    public const string DraftLayers = "draft_layers";
    /// <summary>
    /// The target token of every token of a draft head's own (smaller) vocabulary (int[]; absent: the head's logits are over the target's
    /// vocabulary). EAGLE-3 drafters predict over such a vocabulary.
    /// </summary>
    public const string DraftTokenMap = "draft_token_map";
    /// <summary>
    /// The reasoning efforts a model steers its layers by (string[], with <c>none</c> = thinking off; absent: no steering), see
    /// <see cref="Llm.ReasoningEffortSteering"/>. The graphs take the per-row factor as <see cref="InputRole.SteeringScale"/>.
    /// </summary>
    public const string ReasoningEfforts = "reasoning_effort.names";
    /// <summary>The steering factor of every <see cref="ReasoningEfforts"/> entry (float[], same order).</summary>
    public const string ReasoningEffortScales = "reasoning_effort.scales";
    /// <summary>The reasoning effort of requests that name none (string, one of <see cref="ReasoningEfforts"/>).</summary>
    public const string DefaultReasoningEffort = "reasoning_effort.default";
    /// <summary>
    /// Name of the decode-graph output a model's <see cref="DraftGraph"/> reads as its hidden states (string property; absent:
    /// <see cref="HiddenOutput"/>, the state after the final norm, which the MTP heads of Qwen3.5 / Qwen3-Next and the NextN heads
    /// of DeepSeek-V3 / GLM-4.5 read). For a head trained on another tap of the decoder (e.g. an EAGLE-style head on a
    /// pre-norm or intermediate state), the adapter adds that output to the decode graph and names it here.
    /// </summary>
    public const string DraftHiddenSource = "draft_hidden_source";
    /// <summary>
    /// Whether a <see cref="DraftGraph"/> drafts every token of a step from the same position (bool property; absent: false). Such a head
    /// (Gemma 4 assistants: the queries of the pending token's position against the target's keys and values) keeps one row per verified target
    /// row; a further draft replaces the head's last row instead of adding one, with that row's hidden-state input except for the first
    /// <see cref="HiddenOutput"/>-wide part, which carries the head's previous output.
    /// </summary>
    public const string DraftAnchored = "draft_anchored";
    /// <summary>
    /// Block drafting (int property; absent or 0: the <see cref="DraftGraph"/> drafts one token per pass). The draft graph denoises a block of
    /// the pending token and <see cref="DraftMaskToken"/> tokens in one bidirectional pass, after rows that carry the target's
    /// <see cref="DraftHiddenSource"/> features of the positions before it (DFlash drafters); the value is the block length it was trained on
    /// (at most one draft per mask row). Its hidden-state input rows are [features | context flag | per convolution tap: previous row, valid |
    /// with a candidate lattice: predecessor logits row, predecessor is the pending token] (see <see cref="DraftConvTaps"/> and
    /// <see cref="DraftLatticeCandidates"/>).
    /// </summary>
    public const string DraftBlockSize = "draft_block_size";
    /// <summary>The token of the block rows after the pending token of a block drafter (int property, <see cref="DraftBlockSize"/>).</summary>
    public const string DraftMaskToken = "draft_mask_token";
    /// <summary>
    /// Earlier rows of the same block a block drafter's per-row convolution reads (int property; absent: 0). Each takes two columns of the
    /// hidden-state input: the step row it reads and whether that row lies in the block.
    /// </summary>
    public const string DraftConvTaps = "draft_conv_taps";
    /// <summary>
    /// Candidates per row of a block drafter whose logits output is a candidate lattice (int property k; absent or 0: the logits output is the
    /// greedy token of every row, one column). A lattice row holds k candidate tokens and k·k scores, score[p·k + c] of candidate c after
    /// candidate p of the previous row (after the pending token for the first mask row); drafts follow the best successor of the previous choice.
    /// </summary>
    public const string DraftLatticeCandidates = "draft_lattice_candidates";
    /// <summary>
    /// A block drafter with a DSpark Markov head (bool property; absent: none): its draft graph chains the drafts of a block in the graph and
    /// outputs the draft of every row (one column, like greedy block drafters). Its hidden-state input rows end in five more columns (mask
    /// embedding index, mask flag, previous logits row, previous row is the pending token, pending token), and its block rows carry the
    /// target features of the last committed position.
    /// </summary>
    public const string DraftMarkovHead = "draft_markov_head";
    /// <summary>
    /// A DSpark block drafter whose pending-token row is itself a prediction slot (bool property; absent: false; llama.cpp
    /// <c>sample_from_anchor</c>, SpecForge / DFlash-lineage exports): a block of n rows (the pending token and n − 1 mask rows) drafts n tokens,
    /// row i the token after row i's position, and the Markov chain starts at the pending row. Without it row 0 only carries the pending token
    /// and row i ≥ 1 drafts the token at its own position.
    /// </summary>
    public const string DraftSampleFromAnchor = "draft_sample_from_anchor";
    /// <summary>
    /// A DSpark block drafter with a confidence head (bool property; absent: false): its logits rows carry a second column, the predicted
    /// probability that the row's draft is accepted, which the block drafter's minimum confidence (Sharplight Server) cuts drafts at.
    /// </summary>
    public const string DraftConfidence = "draft_confidence";
    /// <summary>
    /// The block rows the sliding windows of a block drafter's draft graph were sized for (int property; absent: none). Its non-causal windowed
    /// attention counts the window from a block's last row, so the windows are its anchor's window plus this many rows − 1 (DSpark's
    /// block-uniform mask, where every block row sees the anchor's window). A speculator that runs blocks of fewer rows shortens them by the
    /// difference.
    /// </summary>
    public const string DraftBlockWindowRows = "draft_block_window_rows";
    /// <summary>Symbol of the sequence count of a packed-sequence graph (rows of <see cref="InputRole.SequenceSpans"/>).</summary>
    public const string SequenceSymbol = "B";

    /// <summary>Property: vocabulary size (int).</summary>
    public const string VocabSize = "vocab_size";
    /// <summary>Property: maximum context length the model supports (int).</summary>
    public const string ContextLength = "context_length";
    /// <summary>
    /// Property: the graphs depend on whether the runtime context exceeds this many tokens (int; e.g. long RoPE frequency factors beyond the
    /// original context). Absent when the graphs do not depend on the context length. See <see cref="GraphLongContext"/>.
    /// </summary>
    public const string GraphContextThreshold = "graph.context_threshold";
    /// <summary>Property: whether the graphs were built for a context above <see cref="GraphContextThreshold"/> (bool).</summary>
    public const string GraphLongContext = "graph.long_context";
    /// <summary>Property: hidden size of the model (int).</summary>
    public const string EmbeddingLength = "embedding_length";
    /// <summary>
    /// Property: number of position axes the positions input carries (1 for plain RoPE, more for multi-axis RoPE) (int).
    /// </summary>
    public const string PositionAxes = "position_axes";
    /// <summary>
    /// Property: with several position axes, how many leading axes carry a text token's position; the others are 0 (int, default
    /// <see cref="DefaultTextPositionAxes"/>: time, row and column of M-RoPE). Models whose extra axis rotates text tokens too (XD-RoPE) set it
    /// to the axis count.
    /// </summary>
    public const string TextPositionAxes = "text_position_axes";
    /// <summary>Default of <see cref="TextPositionAxes"/>.</summary>
    public const int DefaultTextPositionAxes = 3;
    /// <summary>Property: token ids that end generation (int[]).</summary>
    public const string EosTokenIds = "eos_token_ids";
    /// <summary>Pooling of <see cref="EmbedGraph"/>: "mean", "cls" (first row), "last", "none" (string).</summary>
    public const string EmbeddingPooling = "embedding_pooling";
    /// <summary>Whether <see cref="EmbedGraph"/> L2-normalizes its output (bool).</summary>
    public const string EmbeddingNormalize = "embedding_normalize";
    /// <summary>Whether attention of the packed-sequence graphs is causal (decoder-based embedders) (bool).</summary>
    public const string CausalAttention = "causal_attention";
    /// <summary>Label count of <see cref="ClassifyGraph"/> (int; the vocabulary size for decoders).</summary>
    public const string ClassifierLabelCount = "classifier_labels";

    /// <summary>
    /// Encoder pass of an encoder-decoder model (T5, BART): input token ids [T] (the whole source sequence, bidirectional attention)
    /// and, when the model has learned positions, positions [T, 1]; output <see cref="EncoderOutput"/> [T, H]. Its output feeds the
    /// <see cref="InputRole.EncoderOutput"/> input [<see cref="EncoderSymbol"/>, H] of the model's <see cref="DecodeGraph"/>, whose
    /// cross-attention reads it on every step.
    /// </summary>
    public const string EncodeGraph = "encode";
    /// <summary>
    /// Name of the cache-aware streaming form of a speech encoder (Nemotron ASR streaming, <c>conformer_asr</c>): the new encoder rows of a stretch of
    /// features from caches of earlier rows, with the outputs of <see cref="EncodeGraph"/> for those rows (see <c>ConformerEncoder.BuildStream</c>).
    /// </summary>
    public const string EncodeStreamGraph = "encode_stream";
    /// <summary>
    /// Name of the window form of a speech encoder whose attention was trained with limited context (Parakeet Unified, <c>conformer_asr</c>): the
    /// <see cref="EncodeGraph"/> with an <see cref="InputRole.RowSpans"/> input [rows, 2] that limits every row's attention (first key, key count). Live
    /// transcription runs it over a sliding window of audio (NeMo's buffered streaming).
    /// </summary>
    public const string EncodeWindowGraph = "encode_window";
    /// <summary>Name of the output of <see cref="EncodeGraph"/> (the encoded source sequence, one row per source token).</summary>
    public const string EncoderOutput = "encoder_output";

    /// <summary>Output of an image-and-prompt encoder graph: the rows the vision tower and projector produce, before they are merged with the prompt.</summary>
    public const string ImageFeaturesOutput = "image_features";
    /// <summary>Symbol of the source-sequence length (rows of the <see cref="InputRole.EncoderOutput"/> input).</summary>
    public const string EncoderSymbol = "E";
    /// <summary>
    /// Symbol of the frame count of a variable-length audio encoder's <see cref="InputRole.AudioFeatures"/> input [channels, frames] (samples for
    /// encoders over the raw waveform); fixed-window encoders (Whisper) have a fixed frame count instead.
    /// </summary>
    public const string AudioFrameSymbol = "F";
    /// <summary>
    /// Prediction network of a transducer speech recognizer (RNN-T, TDT): input token ids [1] (<see cref="InputRole.TokenIds"/>) and the
    /// recurrent state inputs <see cref="TransducerHiddenState"/> and <see cref="TransducerCellState"/> [layers, J]; outputs
    /// <see cref="TransducerPrediction"/> [1, J] and the advanced states under the same names. The host keeps the states, so a hypothesis
    /// can be continued or abandoned without rolling the graph back.
    /// </summary>
    public const string TransducerPredictGraph = "predict";
    /// <summary>
    /// Joint network of a transducer speech recognizer: inputs one projected encoder row [1, J] (<see cref="InputRole.EncoderOutput"/>) and
    /// <see cref="TransducerPrediction"/> [1, J] (<see cref="InputRole.HiddenStates"/>); output <see cref="LogitsOutput"/> [1, tokens + durations].
    /// </summary>
    public const string TransducerJointGraph = "joint";
    /// <summary>Hidden-state input and output of <see cref="TransducerPredictGraph"/>.</summary>
    public const string TransducerHiddenState = "state_h";
    /// <summary>Cell-state input and output of <see cref="TransducerPredictGraph"/>.</summary>
    public const string TransducerCellState = "state_c";
    /// <summary>The prediction output of <see cref="TransducerPredictGraph"/> (the input of <see cref="TransducerJointGraph"/>).</summary>
    public const string TransducerPrediction = "prediction";
    /// <summary>Property of encoder-decoder models: the token the decoder starts from (int; T5: the pad token).</summary>
    public const string DecoderStartToken = "decoder_start_token";
    /// <summary>
    /// Masked-diffusion language models (Dream, LLaDA): one bidirectional pass over a single sequence with the inputs of
    /// <see cref="EmbedGraph"/>; output <see cref="LogitsOutput"/> [T, vocabulary], the prediction of every position (see
    /// <see cref="DiffusionShiftLogits"/>). The generation loop starts from the prompt followed by mask tokens
    /// (<see cref="CanonicalKeys.TokenizerMaskId"/>) and reveals them over several passes.
    /// </summary>
    public const string DenoiseGraph = "denoise";
    /// <summary>
    /// Property of diffusion models (bool): row i of the <see cref="DenoiseGraph"/> logits predicts position i + 1 (Dream: trained like an
    /// autoregressive model); false: it predicts position i (LLaDA).
    /// </summary>
    public const string DiffusionShiftLogits = "diffusion.shift_logits";
    /// <summary>
    /// Span scoring (decision models: a prompt holds questions and their options, the head gives every option a score): the packed-sequence
    /// inputs of <see cref="EmbedGraph"/> plus <see cref="InputRole.QuestionSpans"/> [<see cref="QuestionSymbol"/>, 6] and
    /// <see cref="InputRole.OptionSpans"/> [<see cref="OptionSymbol"/>, 3], which mark spans of the packed rows; output
    /// <see cref="ScoresOutput"/> [<see cref="OptionSymbol"/>, 1], one score per option (the options of a question are compared by a softmax
    /// over their scores). How the head reads the spans is the model's (<see cref="SpanHeadType"/>). Recurrent and hybrid models whose layers
    /// keep state instead have the inputs of <see cref="DecodeGraph"/> (tokens, positions, the <see cref="PastScalar"/> offset and their
    /// states) plus <see cref="InputRole.SequenceSpans"/> and the span tables: one sequence per run, started at offset 0 from reset states.
    /// </summary>
    public const string ScoreSpansGraph = "score_spans";
    /// <summary>
    /// <see cref="ScoreSpansGraph"/> of a decision model with a vision tower (Clef): token ids plus an embeddings input and a per-row mask
    /// (<see cref="InputRole.EmbeddingMask"/>), as in <see cref="DecodeMultimodalGraph"/>, so image rows from <see cref="VisionEncodeGraph"/> sit in
    /// the prompt; the rest (positions, sequence spans, span tables, output) is <see cref="ScoreSpansGraph"/>'s.
    /// </summary>
    public const string ScoreSpansMultimodalGraph = "score_spans_multimodal";
    /// <summary>Name of the output of <see cref="ScoreSpansGraph"/>: one score per option.</summary>
    public const string ScoresOutput = "scores";
    /// <summary>Symbol of the question count of <see cref="ScoreSpansGraph"/>.</summary>
    public const string QuestionSymbol = "Q";
    /// <summary>Symbol of the option count of <see cref="ScoreSpansGraph"/>.</summary>
    public const string OptionSymbol = "O";
    /// <summary>
    /// Property of models with a <see cref="ScoreSpansGraph"/> (string): the head type, e.g. "endpoint" (the last token of each option against
    /// the last token of its question) or "joint_schema" (pooled spans read by cross-attention layers, all questions decided jointly).
    /// </summary>
    public const string SpanHeadType = "span_head_type";
    /// <summary>
    /// Zero-shot entity extraction (GLiNER): the packed-sequence inputs of <see cref="EmbedGraph"/> for <see cref="SequenceSymbol"/> sequences (each
    /// the prompt <c>&lt;&lt;ENT&gt;&gt; type1 &lt;&lt;ENT&gt;&gt; type2 … &lt;&lt;SEP&gt;&gt; word1 word2 …</c> between the tokenizer's specials) plus row
    /// tables (<see cref="InputRole.Other"/>, by name): <see cref="EntityWordRowsInput"/> i32 [<see cref="EntityWordSymbol"/>] (the token row of each
    /// text word's first token, the words of all sequences one after the other), <see cref="EntityWordSpansInput"/> i32 [<see cref="SequenceSymbol"/>, 2]
    /// (first word and word count of each sequence; only heads with a BiLSTM over the words have it), <see cref="EntityTypeRowsInput"/> i32
    /// [C · <see cref="SequenceSymbol"/>] (per sequence the C rows embedding its entity types; C is fixed by the graph, unused entries name any row
    /// and their columns are ignored) and <see cref="EntitySpansInput"/> i32 [<see cref="EntityGroupRows"/> · <see cref="EntityGroupSymbol"/>, 2]
    /// (first and last word of each candidate span). Spans come in groups of <see cref="EntityGroupRows"/> spans of one sequence each
    /// (<see cref="EntityGroupSequencesInput"/> i32 [<see cref="EntityGroupSymbol"/>] names it; unused rows of a group repeat any span of it). Output
    /// <see cref="LogitsOutput"/> [<see cref="EntityGroupRows"/> · <see cref="EntityGroupSymbol"/>, C]: the logit of every span being an entity
    /// of every type of its sequence (a sigmoid gives the probability). Token-level heads (span mode "token_level") have no span input but
    /// <see cref="EntityGroupWordsInput"/> i32 [<see cref="EntityGroupRows"/> · <see cref="EntityGroupSymbol"/>] (groups of words of one sequence) and
    /// output [<see cref="EntityGroupRows"/> · <see cref="EntityGroupSymbol"/>, 3 · C]: the start, end and inside logits of every grouped word for
    /// every type (type-major).
    /// </summary>
    public const string ExtractEntitiesGraph = "extract_entities";
    /// <summary>Name of the word row input of <see cref="ExtractEntitiesGraph"/>.</summary>
    public const string EntityWordRowsInput = "word_rows";
    /// <summary>Name of the input of <see cref="ExtractEntitiesGraph"/> with the first word and word count of every sequence.</summary>
    public const string EntityWordSpansInput = "word_spans";
    /// <summary>Name of the entity type row input of <see cref="ExtractEntitiesGraph"/>.</summary>
    public const string EntityTypeRowsInput = "type_rows";
    /// <summary>Name of the candidate span input of <see cref="ExtractEntitiesGraph"/>.</summary>
    public const string EntitySpansInput = "spans";
    /// <summary>Name of the input of <see cref="ExtractEntitiesGraph"/> with the sequence of every span (or word) group.</summary>
    public const string EntityGroupSequencesInput = "group_sequences";
    /// <summary>Name of the grouped word input of a token-level <see cref="ExtractEntitiesGraph"/>.</summary>
    public const string EntityGroupWordsInput = "group_words";
    /// <summary>Symbol of the word count of <see cref="ExtractEntitiesGraph"/>.</summary>
    public const string EntityWordSymbol = "W";
    /// <summary>Symbol of the span (or word) group count of <see cref="ExtractEntitiesGraph"/>.</summary>
    public const string EntityGroupSymbol = "G";
    /// <summary>Spans (or words) per group of <see cref="ExtractEntitiesGraph"/>.</summary>
    public const int EntityGroupRows = 32;
    /// <summary>
    /// Entity type embeddings of a GLiNER bi-encoder (<see cref="CanonicalKeys.GlinerLabelsPrefix"/>): the packed-sequence inputs of
    /// <see cref="EmbedGraph"/> with one sequence per entity type (the label encoder's tokens, <c>[CLS] type [SEP]</c>), output
    /// <see cref="EmbeddingsOutput"/> [<see cref="SequenceSymbol"/>, D]: the mean of each sequence's rows, projected to the span head's width and
    /// through its prompt MLP — the type representations <see cref="ExtractEntitiesGraph"/> of a bi-encoder takes as
    /// <see cref="EntityTypeEmbeddingsInput"/>. They depend on the type alone, so they can be computed once and cached.
    /// </summary>
    public const string EncodeEntityTypesGraph = "encode_entity_types";
    /// <summary>
    /// Name of the entity type input of a bi-encoder's <see cref="ExtractEntitiesGraph"/>: f32 [C, D], one row of
    /// <see cref="EncodeEntityTypesGraph"/>'s output per type (C fixed by the graph; unused rows are ignored). Bi-encoders have no
    /// <see cref="EntityTypeRowsInput"/> and no <see cref="EntityGroupSequencesInput"/> (all sequences share the types), and their sequence is the
    /// text alone (no entity type prompt).
    /// </summary>
    public const string EntityTypeEmbeddingsInput = "type_embeddings";
}
