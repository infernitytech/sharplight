namespace Sharplight.Llm.Serving;

/// <summary>
/// The model-execution contract of the serving layer: a decoder holding <see cref="SlotCount"/> independent sequence
/// contexts (KV cache / recurrent state per slot) that advances any subset of them in one forward pass.
/// Implementations: <see cref="SessionBatchDecoder"/> (one slot over an <see cref="InferenceSession"/>, inputs run one
/// after another) and the multi-sequence decoder of the runtime, which batches rows of different slots together.
/// Not thread-safe: one scheduler thread drives it.
/// <para>
/// Buffer ownership (docs/api/buffers.md, #1512): the logits <see cref="Step"/> returns and the rows <see cref="HiddenStates"/> returns are
/// <b>borrowed</b> views of decoder-owned buffers, valid until the next <see cref="Step"/> (or other call that runs the model) and never to be kept.
/// A caller that needs them longer copies them, into a buffer rented from a <see cref="BufferPool"/> where it is per step. The engine guards
/// them in Debug builds (<see cref="StepViewGuard"/>): reading one after the next step throws.
/// </para>
/// </summary>
public interface IBatchDecoder : IDisposable
{
    /// <summary>Number of independent sequence contexts (slots) the decoder holds.</summary>
    public int SlotCount { get; }
    /// <summary>Maximum context length per slot.</summary>
    public int ContextLength { get; }
    /// <summary>Maximum rows (summed over all inputs) per <see cref="Step"/>.</summary>
    public int MaxBatchTokens { get; }
    /// <summary>Length of the logits arrays returned by <see cref="Step"/>.</summary>
    public int VocabSize { get; }
    /// <summary>
    /// Prompt token ids the decoder accepts are 0 to <c>EmbeddingRows - 1</c>: the rows of the model's token embedding table (#611;
    /// the source vocabulary of encoder-decoder models). <see cref="Step"/> rejects other ids with an <see cref="ArgumentOutOfRangeException"/>
    /// before running anything; <see cref="int.MaxValue"/> when the decoder has no such bound.
    /// </summary>
    public int EmbeddingRows => int.MaxValue;
    /// <summary>True when one <see cref="Step"/> really executes rows of several slots in one pass.</summary>
    public bool BatchesSequences { get; }
    /// <summary>Tokens currently in a slot's context.</summary>
    public int Length(int slot);
    /// <summary>Empties a slot.</summary>
    public void Reset(int slot);
    /// <summary>
    /// Whether <see cref="Truncate"/> works: true for pure-attention models (dropping KV rows), false when a slot holds
    /// recurrent state that cannot be rewound (then prefix reuse is limited to whole-context matches).
    /// </summary>
    public bool CanTruncate { get; }
    /// <summary>
    /// Shortens a slot's context to its first <paramref name="length"/> tokens (prefix reuse). A paged cache keeps less when
    /// <paramref name="length"/> falls inside a block shared with another slot or published and the device cannot copy KV rows (it
    /// never writes into shared blocks; with row copies it keeps the block and copies it on the next write): the context then ends at
    /// that block's start; read <see cref="Length"/> afterwards.
    /// </summary>
    public void Truncate(int slot, int length);
    /// <summary>
    /// Whether a slot's context may be continued by a later request whose prompt starts with it (prefix reuse). False for
    /// encoder-decoder models, whose prompt is the encoder's source sequence rather than the start of the decoder's context.
    /// </summary>
    public bool ReusesPrefixes => true;
    /// <summary>
    /// Fewest rows a prompt run must have to take the same attention arithmetic as the whole prompt computed in one run (0 or 1: any run).
    /// A batch-invariant decoder (<see cref="Runtime.CompileOptions.BatchInvariant"/>) chooses a run's attention form from its rows (flash
    /// attention from <see cref="Runtime.CompileOptions.BatchInvariantFlashRunRows"/> rows, split-K decoding below), so the engine never cuts a
    /// prompt into a shorter chunk, and never reuses or attaches cached context so far that fewer rows are left to compute, unless the whole
    /// prompt is shorter (#1473).
    /// </summary>
    public int MinPromptRunRows => 0;
    /// <summary>
    /// Most rows of one <see cref="SequenceInput.Speculative"/> input (pending token plus drafts) that <see cref="Truncate"/> can
    /// roll back until the slot's next step: unbounded when <see cref="CanTruncate"/>; for models with recurrent state the rollback
    /// rows the decoder was compiled with (0: speculative decoding is not possible).
    /// </summary>
    public int MaxSpeculativeRows => CanTruncate ? int.MaxValue : 0;
    /// <summary>
    /// Width of the embedding rows <see cref="SequenceInput.Embeddings"/> carries (the language model's hidden size, times 1 + the DeepStack
    /// layers where the model has them); 0 when the decoder takes token rows only (compiled without the multimodal graph).
    /// </summary>
    public int EmbeddingWidth => 0;
    /// <summary>
    /// Whether the rows of one embedding run (an image's rows within an input) attend to each other (Gemma 3; <see cref="Models.InputRole.AttentionLookahead"/>):
    /// a run split over two steps would have its first part miss the second, so the engine keeps an image's rows in one step where it can.
    /// </summary>
    public bool BidirectionalMediaRows => false;
    /// <summary>
    /// The reasoning efforts the decoder steers rows by (<see cref="SequenceInput.SteeringScale"/>, Raon-1's steering vectors); null when it
    /// does not steer.
    /// </summary>
    public ReasoningEffortSteering? ReasoningEfforts => null;
    /// <summary>Rope position axes per row (<see cref="SequenceInput.Positions"/>): 1 for plain rope, 3 or 4 for M-RoPE / XD-RoPE models.</summary>
    public int PositionAxes => 1;
    /// <summary>Leading position axes that carry a text row's position (the others are 0 for text rows): 3 for M-RoPE, all axes otherwise.</summary>
    public int TextPositionAxes => PositionAxes;
    /// <summary>Width H of the hidden states <see cref="HiddenStates"/> returns (0: the decoder does not expose them).</summary>
    public int HiddenSize => 0;
    /// <summary>
    /// Whether <see cref="Step"/> downloads the hidden states of every row (what a draft head needs; costs H floats per row).
    /// </summary>
    /// <exception cref="NotSupportedException">Setting it on a decoder without hidden states (<see cref="HiddenSize"/> 0).</exception>
    public bool CaptureHiddenStates
    {
        get => false;
        set => throw new NotSupportedException("This decoder does not expose hidden states.");
    }
    /// <summary>
    /// Hidden states [rows, <see cref="HiddenSize"/>] of the first <paramref name="rows"/> rows of input <paramref name="input"/>
    /// of the last <see cref="Step"/>, captured with <see cref="CaptureHiddenStates"/>. Borrowed: a view of a decoder buffer, valid until the
    /// next step or call; copy what must outlive it.
    /// </summary>
    /// <exception cref="NotSupportedException">The decoder does not expose hidden states.</exception>
    public ReadOnlyMemory<float> HiddenStates(int input, int rows) => throw new NotSupportedException("This decoder does not expose hidden states.");
    /// <summary>
    /// Most logits rows one <see cref="Step"/> can return in total (the sum of <see cref="SequenceInput.OutputRows"/>); at least
    /// <see cref="SlotCount"/>. Larger values allow speculative verification (several rows of one sequence).
    /// </summary>
    public int MaxLogitsRows => SlotCount;
    /// <summary>
    /// Runs one forward pass over the given inputs (at most one per slot, total rows ≤ <see cref="MaxBatchTokens"/>).
    /// Returns, in input order, the logits of each input: <see cref="SequenceInput.OutputRows"/> consecutive rows of
    /// <see cref="VocabSize"/> floats (row-major, oldest row first), or an empty slice for inputs without logits.
    /// Borrowed: the slices point into decoder-owned memory that the next call overwrites, so they are valid until the next <see cref="Step"/>
    /// only (callers may modify them in place meanwhile, e.g. masking); copy what must outlive the step (as the engine does for a forked
    /// sequence's first logits row, into a pooled buffer).
    /// </summary>
    public IReadOnlyList<Memory<float>> Step(IReadOnlyList<SequenceInput> inputs);
    /// <summary>
    /// Prepares the decode steps of 1 to <see cref="SlotCount"/> sequences (one row each, sampled the way <paramref name="deviceSampling"/>
    /// says) ahead of time, so that the first step of each batch size does not pay for its preparation (a provider that records command
    /// buffers per step shape records them now). Returns the number of shapes prepared; the default prepares nothing.
    /// </summary>
    /// <param name="deviceSampling">Whether the steps sample on the device (their logits are not downloaded).</param>
    public int PrepareDecodeSteps(bool deviceSampling) => 0;
    /// <summary>Memory held by this decoder's compiled model on whatever device it runs (GPU or CPU): weights, state, activations (0 when unknown).</summary>
    public long DeviceMemoryBytes => 0;

    // ---- paged KV cache (all members are trivial for a decoder whose slots own fixed cache ranges) ----------------------

    /// <summary>Tokens per KV block of a paged cache, 0 when every slot owns a fixed range of <see cref="ContextLength"/> rows.</summary>
    public int KvBlockSize => 0;
    /// <summary>Blocks of the paged cache (0 when not paged).</summary>
    public int KvBlocksTotal => 0;
    /// <summary>
    /// Blocks not held by any slot, cached ones included (<see cref="int.MaxValue"/> when not paged: slots never run out of cache).
    /// </summary>
    public int KvBlocksFree => int.MaxValue;
    /// <summary>Blocks a slot must newly take to append <paramref name="tokens"/> tokens (0 when not paged).</summary>
    public int KvBlocksNeeded(int slot, int tokens) => 0;
    /// <summary>Blocks that become free when the slot is reset (those no other slot shares; 0 when not paged).</summary>
    public int KvBlocksReleasable(int slot) => 0;

    // ---- window-sized KV caches of a paged cache (trivial when the decoder has none, or its window pool never runs out) ----

    /// <summary>
    /// Blocks of the pool of the caches only sliding-window attention reads (0: none). When it is smaller than every slot's window ring
    /// (<see cref="KvWindowSlotBlocks"/> per slot plus one step's rows), steps, admission and preemption must keep within
    /// <see cref="KvWindowBlocksFree"/> as within <see cref="KvBlocksFree"/>.
    /// </summary>
    public int KvWindowBlocksTotal => 0;
    /// <summary>
    /// Window blocks free once every slot gives back the window blocks its next query no longer reaches (as the next step does first;
    /// cached ones included); <see cref="int.MaxValue"/> when the decoder has no window pool.
    /// </summary>
    public int KvWindowBlocksFree => int.MaxValue;
    /// <summary>Window blocks a slot must newly take to append <paramref name="tokens"/> tokens, after that trim (0 without a window pool).</summary>
    public int KvWindowBlocksNeeded(int slot, int tokens) => 0;
    /// <summary>Window blocks that become free when the slot is reset (those no other slot shares; 0 without a window pool).</summary>
    public int KvWindowBlocksReleasable(int slot) => 0;
    /// <summary>Window blocks one slot holds at most between steps (its window, margin, partly filled and copy-on-write blocks; 0 without a window pool).</summary>
    public int KvWindowSlotBlocks => 0;
    /// <summary>
    /// Makes an empty slot start with the first <paramref name="tokens"/> tokens of <paramref name="source"/>'s context by sharing
    /// its full blocks (no computation, no copy). Returns the tokens shared: <paramref name="tokens"/> rounded down to whole blocks,
    /// and 0 when the cache is not paged. The slot's <see cref="Length"/> becomes that count.
    /// </summary>
    public int ShareKvPrefix(int slot, int source, int tokens) => 0;

    // ---- prefix caching by content (paged caches) ----------------------------------------------------------------------

    /// <summary>
    /// Whether full KV blocks can be published under a content hash and attached to other slots (<see cref="AttachKvBlocks"/>):
    /// paged caches of attention-only models, and of models with recurrent state when the device can snapshot that state
    /// (<see cref="KvStateSnapshots"/>).
    /// </summary>
    public bool CachesKvBlocks => false;
    /// <summary>
    /// How many of <paramref name="hashes"/> (content hashes of a slot's next blocks, each chained from the one before) are cached
    /// and can be attached; <paramref name="inUse"/> of them are held by other slots, so attaching them takes no free block.
    /// </summary>
    public int FindKvBlocks(ReadOnlySpan<UInt128> hashes, out int inUse)
    {
        inUse = 0;
        return 0;
    }
    /// <summary>
    /// Appends the cached blocks <see cref="FindKvBlocks"/> reports to a slot that holds whole blocks (for a model with recurrent state
    /// also restoring the state snapshot taken at the last of them) and returns the tokens added; the slot's
    /// <see cref="Length"/> grows by that many.
    /// </summary>
    public int AttachKvBlocks(int slot, ReadOnlySpan<UInt128> hashes) => 0;
    /// <summary>
    /// Publishes the slot's full blocks <paramref name="firstBlock"/>, <paramref name="firstBlock"/> + 1, ... under the content hashes
    /// <paramref name="hashes"/>: they stay cached after the slot releases them, until their memory is needed (least recently
    /// released first, a sequence's last blocks before its first).
    /// </summary>
    public void PublishKvBlocks(int slot, int firstBlock, ReadOnlySpan<UInt128> hashes)
    {
    }
    /// <summary>
    /// Recurrent state snapshots the decoder keeps for prefix caching (0: none, or the model has no recurrent state). A snapshot is
    /// the state after a published block; attaching that block restores it.
    /// </summary>
    public int KvStateSnapshots => 0;
    /// <summary>
    /// Snapshots the slot's recurrent state, which must be the state after its context so far, a whole number of blocks whose last
    /// block is published as <paramref name="hash"/>. Returns false when snapshots are not supported, or for a
    /// <paramref name="speculative"/> snapshot (one no later prompt is known to want, e.g. at a prefill chunk end) when every snapshot row
    /// holds a wanted one: speculative snapshots replace only free rows and each other, so they never push out a snapshot a prompt asked for.
    /// </summary>
    public bool SaveKvStateSnapshot(int slot, UInt128 hash, bool speculative = false) => false;
    /// <summary>
    /// Whether a speculative snapshot would get a row now (a free one, or one holding another speculative snapshot): false while every
    /// snapshot row holds a wanted snapshot or is reserved by a step, so a prompt chunk is not planned around one (#1284).
    /// </summary>
    public bool SpeculativeSnapshotRoom => KvStateSnapshots > 0;
    /// <summary>
    /// Whether a step can keep the recurrent state at a block boundary inside an input (<see cref="SequenceInput.StateSnapshotRows"/>,
    /// then <see cref="SaveKvStateSnapshotAt"/>), so that a snapshot there does not cost the prompt a pass of its own.
    /// </summary>
    public bool SnapshotsInsideSteps => false;
    /// <summary>
    /// States a step can keep inside one input (<see cref="SnapshotsInsideSteps"/>): 2 when it also takes
    /// <see cref="SequenceInput.StateSnapshotRows2"/> (a prompt chunk keeps a branch snapshot and its prompt-end one in the same step, #2885),
    /// 1 when only <see cref="SequenceInput.StateSnapshotRows"/>, 0 without in-step snapshots.
    /// </summary>
    public int SnapshotsInsideStep => SnapshotsInsideSteps ? 1 : 0;
    /// <summary>
    /// Keeps a state the last step stored for the slot's input (<see cref="SequenceInput.StateSnapshotRows"/> or
    /// <see cref="SequenceInput.StateSnapshotRows2"/>), the state after the slot's first <paramref name="length"/> tokens, as the snapshot of
    /// its block published as <paramref name="hash"/> (the block ending at <paramref name="length"/>). Returns false when the step stored no
    /// such state (no snapshot row was free, or another length).
    /// </summary>
    public bool SaveKvStateSnapshotAt(int slot, int length, UInt128 hash) => false;
    /// <summary>
    /// Makes the empty <paramref name="slot"/> continue <paramref name="source"/>'s context without computing it (several samples of one
    /// prompt): the slots share the source's KV blocks, a partly filled last block is copied when one of them first writes into it
    /// (copy-on-write), and recurrent state is copied. Returns false, changing nothing, when the decoder cannot (not paged, the device
    /// cannot copy, the slot is not empty).
    /// </summary>
    public bool ForkKv(int slot, int source) => false;
    /// <summary>
    /// Forgets all published content (block hashes and state snapshots) after a step failed, since the rows the failed step was to write are
    /// undefined: nothing computed before is attached again. Blocks slots hold stay theirs.
    /// </summary>
    public void DropPublishedKv()
    {
    }
    /// <summary>
    /// Window-sized caches (<see cref="KvWindowSlotBlocks"/> &gt; 0): the window blocks that a later prompt continuing the slot's context at a
    /// block boundary between <paramref name="from"/> and <paramref name="to"/> tokens reads stay cached long once the slot's window
    /// leaves them (evicted after every unmarked cached window block; <paramref name="firm"/>: after the plainly marked ones too), so a
    /// prompt end, a shared prefix or a branch inside a prompt stays attachable after a long continuation. Only published blocks the slot
    /// holds are marked.
    /// </summary>
    public void KeepKvWindow(int slot, int from, int to, bool firm)
    {
    }

    /// <summary>
    /// Window-sized caches: the firm marks of <see cref="KeepKvWindow"/> on cached (free) window blocks become plain ones, so the windows
    /// that earlier requests marked rank below those of the prompts admitted from now on (the engine calls it when it admits a prompt).
    /// </summary>
    public void LoosenKeptKvWindows()
    {
    }
    /// <summary>Free blocks that still hold published content (counted in <see cref="KvBlocksFree"/>).</summary>
    public int KvBlocksCached => 0;
    /// <summary>Cached blocks whose content was dropped to reuse their memory.</summary>
    public long KvBlocksEvicted => 0;
}
