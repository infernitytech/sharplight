namespace Sharplight.Models;

/// <summary>Semantic role of a graph input so generic runtimes (LLM sessions, vision pipelines) can feed it.</summary>
public enum InputRole
{
    /// <summary>Token ids [T], i32.</summary>
    TokenIds,
    /// <summary>Position ids, shape [axes, T].</summary>
    Positions,
    /// <summary>Precomputed embeddings injected instead of token embeddings (multimodal).</summary>
    Embeddings,
    /// <summary>Indices of rows for which outputs (logits) are requested.</summary>
    OutputRows,
    /// <summary>Image / audio pixel or feature data.</summary>
    Media,
    /// <summary>An input without a runtime-defined meaning; the host feeds it by name.</summary>
    Other,
    /// <summary>
    /// Per-row selector [T, 1] f32 of a graph that takes both token ids and embeddings: 1 = take the row from the
    /// embeddings input, 0 = from the token embedding table (multimodal prompts mixing text and media).
    /// Declared last so the stored values of the other roles (saved packages) stay valid.
    /// </summary>
    EmbeddingMask,
    /// <summary>
    /// Multi-sequence graphs (<see cref="Graph.MultiSequence"/>): per-row table [T, 4] i32 of (slot, position in the slot's
    /// context, row count of the row's run, run index).
    /// </summary>
    SequenceRows,
    /// <summary>Multi-sequence graphs: per-run table [U, 4] i32 of (slot, first row, row count, first position); a run is a
    /// slot's consecutive rows, in context order.</summary>
    SequenceRuns,
    /// <summary>Token type (segment) ids [T] i32 of encoders with a token type embedding table (BERT: 0 = first text, 1 = second).</summary>
    TokenTypes,
    /// <summary>
    /// Packed-sequence graphs (several independent sequences concatenated along the token axis, e.g. <see cref="WellKnown.EmbedGraph"/>):
    /// per-row table [T, 2] i32 of (first row, row count) of the sequence the row belongs to. Attention only looks within it.
    /// </summary>
    RowSpans,
    /// <summary>Packed-sequence graphs: per-sequence table [B, 2] i32 of (first row, row count); rows of one sequence are consecutive.</summary>
    SequenceSpans,
    /// <summary>Per-row sampling parameters [R, 8] i32 of a <see cref="Graph.StandardOps.Sample"/> node (see <see cref="Graph.SamplingRow"/>).</summary>
    SamplingParameters,
    /// <summary>
    /// Paged multi-sequence graphs (<see cref="Graph.MultiSequence"/> with a block size): per-slot block table [S, B] i32; entry
    /// (s, j) is the physical cache block holding positions [j · block size, (j + 1) · block size) of slot s.
    /// </summary>
    KvBlockTable,
    /// <summary>
    /// Multi-sequence graphs with recurrent-state rollback (<see cref="Graph.MultiSequence"/> with rollback rows, see
    /// <see cref="Graph.RecurrentRollback"/>): per-run table [U, 4] i32 of (rows to replay from the slot's rollback records,
    /// record bank to replay from, tentative flag, 0).
    /// </summary>
    SequenceCommits,
    /// <summary>
    /// Hidden states [T, H] f32 of a target decoder fed to a draft head (<see cref="WellKnown.DraftGraph"/>), one row per token.
    /// </summary>
    HiddenStates,
    /// <summary>
    /// Encoder-decoder models: the encoded source sequence [<see cref="WellKnown.EncoderSymbol"/>, H] f32 (the
    /// <see cref="WellKnown.EncoderOutput"/> of the model's <see cref="WellKnown.EncodeGraph"/>) that the decoder's cross-attention reads.
    /// </summary>
    EncoderOutput,
    /// <summary>
    /// <see cref="WellKnown.ScoreSpansGraph"/>: per-question table [<see cref="WellKnown.QuestionSymbol"/>, 6] i32 of (first row, row
    /// count, kind, sequence index, first option, option count) of each question span in the packed rows; kind is a <c>Sharplight.Scoring.QuestionKind</c>
    /// value, and the options of a question are consecutive rows of the <see cref="OptionSpans"/> table.
    /// </summary>
    QuestionSpans,
    /// <summary>
    /// <see cref="WellKnown.ScoreSpansGraph"/>: per-option table [<see cref="WellKnown.OptionSymbol"/>, 3] i32 of (first row, row count,
    /// question index) of each option span in the packed rows; an option belongs to one question.
    /// </summary>
    OptionSpans,
    /// <summary>
    /// Per-row selector [T, 1] f32 of a graph whose layers have a second (media) weight set: 1 = the row goes through the media weights
    /// (CogVLM's visual experts), 0 = through the text weights. Rows of text tokens are always 0.
    /// </summary>
    MediaWeightMask,
    /// <summary>
    /// Multi-sequence graphs with bidirectional cached attention (<see cref="Graph.StandardOps.CachedAttention"/> with <c>causal</c> false):
    /// the <see cref="SequenceRows"/> table [T, 4] with the position of the last row of each row's run in place of the row's own position, so
    /// every row of a run sees the keys of the whole run.
    /// </summary>
    SequenceRunEndRows,
    /// <summary>
    /// Frame-level audio features [C, F] f32 (channels by frames, e.g. the log-mel spectrogram [mel bins, frames] of one window), computed on
    /// the host by the model's feature extractor (the <see cref="ModelComponentRoles.FeatureExtractor"/> component): the input of a speech
    /// encoder's <see cref="WellKnown.EncodeGraph"/>.
    /// </summary>
    AudioFeatures,
    /// <summary>
    /// Multi-sequence graphs with spare recurrent-state rows: per-run table [U, 2] i32 of (rows k, state row); a run with k &gt; 0 also
    /// stores its slot's recurrent state as it is after its first k rows into that (spare) row of every recurrent state (see
    /// <see cref="Graph.RecurrentSnapshots"/>).
    /// </summary>
    SequenceSnapshots,
    /// <summary>
    /// Paged multi-sequence graphs with window-sized caches (<see cref="Graph.MultiSequence"/> with window rows): the block table [S, B] i32 of
    /// the caches only sliding-window attention reads; entry (s, j) is the block of the window pool holding positions [j · block size,
    /// (j + 1) · block size) of slot s while the slot's window still reaches them (other entries name any block of the pool).
    /// </summary>
    KvWindowBlockTable,
    /// <summary>
    /// Graphs whose cached attention lets some rows see later rows of the same pass (<see cref="Graph.StandardOps.CachedAttention"/> attribute
    /// <c>lookahead</c>; Gemma 3's image rows attend to every row of their image): i32 [<see cref="WellKnown.LookaheadSymbol"/>]. With the
    /// symbol bound to T, entry t is how many rows after row t (of the same pass and sequence, at the following positions) row t also
    /// attends; with the symbol bound to 1 no row looks ahead (the single entry is ignored, a pass of plain causal rows).
    /// </summary>
    AttentionLookahead,
    /// <summary>
    /// Per-row factor [T, 1] f32 of the reasoning-effort steering vectors some layers add to their feed-forward output (Raon-1's
    /// <c>mlp.steering</c>): every row of a sequence carries the factor of the sequence's reasoning effort (<see cref="Llm.ReasoningEffortSteering"/>),
    /// so sequences with different efforts share a step.
    /// </summary>
    SteeringScale,
    /// <summary>
    /// Graphs that compute only some rows in their last layers (<see cref="WellKnown.PrunedSymbol"/>, #1317: layers that write no state, such as
    /// Gemma 4's KV-shared layers, only matter for the rows whose outputs are read): the rows of the pass those layers compute, i32
    /// [<see cref="WellKnown.PrunedSymbol"/>], ascending. They must hold every output row (<see cref="OutputRows"/>, which then index the pruned
    /// rows), and for each run the rows from its first computed row to its end (a suffix), so the cached attention of the pruned layers keeps
    /// consecutive positions (<see cref="WellKnown.PrunedPastScalar"/>, <see cref="PrunedSequenceRuns"/>). All rows (P = T) compute the whole pass,
    /// as runtimes do when they read the <c>hidden</c> output of every row.
    /// </summary>
    PrunedRows,
    /// <summary>The positions [P, A] i32 of the <see cref="PrunedRows"/> (the rows of <see cref="Positions"/> they select).</summary>
    PrunedPositions,
    /// <summary>
    /// Multi-sequence graphs with <see cref="PrunedRows"/>: the <see cref="SequenceRows"/> table [P, 4] of the pruned rows (slot, position,
    /// row count of the row's pruned run, run index).
    /// </summary>
    PrunedSequenceRows,
    /// <summary>
    /// Multi-sequence graphs with <see cref="PrunedRows"/>: the <see cref="SequenceRuns"/> table [U, 4] of the pruned runs (slot, first pruned
    /// row, pruned row count, position of that row), one per run of the pass (a run without pruned rows has 0 rows).
    /// </summary>
    PrunedSequenceRuns,
    /// <summary>
    /// Graphs with <see cref="PrunedRows"/> and <see cref="AttentionLookahead"/> (#1326, the multimodal graph of Gemma 4): the lookahead entries
    /// of the <see cref="PrunedRows"/>, i32 [<see cref="WellKnown.PrunedLookaheadSymbol"/>], read by the cached attention of the pruned layers.
    /// One entry per pruned row (the <see cref="AttentionLookahead"/> entries they select; each run's pruned rows are its suffix, so they reach
    /// pruned rows only) when some pruned row looks ahead, else a single ignored entry.
    /// </summary>
    PrunedAttentionLookahead,
}
