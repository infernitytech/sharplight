using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving;

/// <summary>
/// <see cref="IBatchDecoder"/> that runs rows of several sequences in one forward pass (continuous batching): the
/// decoder graph rewritten by <see cref="MultiSequence.Transform(ComputeGraph, int, int, int)"/> and compiled with <c>slots · context</c> cache rows.
/// Each step packs every input's rows consecutively and fills the sequence row / run tables, positions and output rows.
/// A slot whose next input starts at position 0 starts from empty state (recurrent state is cleared by the kernels,
/// KV rows past a sequence's position are never read), so <see cref="Reset"/> costs nothing.
/// Paged (created with a KV block count): the caches are one pool of <see cref="KvBlockSize"/>-token blocks; a slot takes blocks
/// as its context grows and returns them on <see cref="Reset"/> / <see cref="Truncate"/>, and full blocks can be shared
/// between slots (<see cref="ShareKvPrefix"/>). The caller keeps steps within <see cref="KvBlocksFree"/>.
/// Recurrent models compiled with rollback rows (<see cref="MaxSpeculativeRows"/>): a <see cref="SequenceInput.Speculative"/>
/// input leaves the slot's recurrent state at its start and records its rows (see <see cref="RecurrentRollback"/>);
/// <see cref="Truncate"/> then keeps any prefix of it, and the slot's next step replays the kept rows before its own.
/// Create with <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>. Not thread-safe.
/// </summary>
/// <remarks>
/// Batching engine: moves to Sharplight Server with <see cref="InferenceEngine"/> (open-core split, #1946). The open sequential engine uses it only as the
/// one-slot decoder that rolls back rejected drafts (single-sequence speculative decoding, <see cref="Hosting.SequentialEngineFactory"/>); an
/// <see cref="InferenceSession"/> cannot truncate its context, so moving this type away without a one-slot rollback path costs the open engine speculation.
/// </remarks>
internal sealed class MultiSequenceDecoder : IBatchDecoder, IDeviceSamplingDecoder
{
    private static readonly SamplingRow?[] s_noSampling = [];
    private readonly CompiledModel _compiled;
    // A draft head's context pass (ContextGraph): compiled in the main model's state scope, so it writes the main model's caches; its inputs
    // by the main graph's input of the same role, and its target-features input.
    private readonly CompiledModel? _context;
    private readonly Dictionary<Value, Value> _contextInputs = [];
    private readonly Value? _contextFeatures;
    private bool _contextStep;   // the step being packed runs the context pass
    private readonly Value _tokens, _rows, _runs;
    private readonly Value? _positions, _outputRows, _samplingParams, _blockTable, _windowTable, _commits, _hiddenInput, _runEndRows, _snapshots;
    private readonly Value? _lookahead;   // image rows that attend to their whole image (Gemma 3): rows of the step each row also sees
    private readonly int[] _lookBuf = [];
    private bool _anyLookahead;           // whether some row of the packed step looks ahead
    private readonly Value? _steering;    // layers steered by reasoning effort (Raon-1): every row's factor
    private readonly float[] _steeringBuf = [];
    private readonly string[] _windowStates = [];      // window-sized KV caches (rows of the window pool)
    // Multimodal graph: embedding rows [T, width] and their row mask [T, 1]; the media weight mask [T, 1] of models with visual experts.
    private readonly Value? _embeddings, _embeddingMask, _mediaWeightMask;
    private readonly int _embeddingWidth;
    private float[] _embBuf = [], _maskBuf = [], _mediaBuf = [];
    private int _embRowsDirty;   // rows of _embBuf / _maskBuf / _mediaBuf at the start that may be non-zero
    // The graphs read embedding rows only where the mask is 1 (MaskedEmbeddingRows, #1336): a step uploads the embedding rows up to its last
    // media row (_embRowsUsed) instead of all of them, and _embBuf needs no clearing.
    private readonly bool _gatedEmbeddings;
    private int _embRowsUsed;
    private readonly KvBlockCache? _pool;          // paged: block tables, pool, content index, recurrent-state snapshots
    private readonly string[] _recurrentStates = [];   // states with a slot row (copied for snapshots)
    private readonly string[] _kvStates = [];          // paged KV caches with one row per token (copied for copy-on-write)
    private readonly int _posAxes;
    private readonly int _textPositionAxes;   // leading position axes that carry a text token's position (the rest are 0)
    private readonly int[] _length;
    private readonly RunParameters _run = new();
    private readonly int[] _tokBuf, _posBuf, _rowBuf, _outBuf;
    private readonly int[] _runEndRowBuf = [];   // bidirectional attention: the rows table with each run's last position
    private readonly int[] _runBuf;
    private readonly float[] _logits;
    private readonly int[] _paramBuf, _sampledBuf;
    private readonly float[] _logprobBuf;
    private readonly Memory<float>[] _results;
    // Recurrent-state rollback (rollback rows > 0): per slot the rows of the last speculative input still recorded, the context
    // length before it, the rows of it to replay at the slot's next step and the record bank they are in.
    private readonly int[] _commitBuf = [];
    private readonly int[] _pendingRows = [], _pendingBase = [], _pendingKeep = [], _readBank = [];
    // In-step snapshots (graph in snapshot form): the per-run table of the step, and per slot the snapshot row the last step stored a
    // state into and the context length that state is after (-1: none).
    private readonly int[] _snapBuf = [], _stagedRow = [], _stagedLength = [];
    // Hidden states: the "hidden" output [T, H] read after a step when captured; the draft-head input [T, H] when the graph has one.
    private readonly int _hiddenSize, _hiddenInputSize;
    private readonly string _hiddenOutput;
    private float[] _hiddenBuf = [];
    // A graph that computes only the output rows in its last layers (#1317): their rows of each step.
    private readonly PrunedRowInputs? _prunedRows;
    private int[] _inputRows = [];

    /// <inheritdoc/>
    public int SlotCount { get; }
    /// <inheritdoc/>
    public int ContextLength { get; }
    /// <inheritdoc/>
    public int MaxBatchTokens { get; }
    /// <inheritdoc/>
    public int VocabSize { get; }
    /// <inheritdoc/>
    public int EmbeddingRows { get; }
    /// <inheritdoc/>
    public int MaxLogitsRows { get; }
    /// <inheritdoc/>
    public bool BatchesSequences => true;
    /// <inheritdoc/>
    public bool CanTruncate { get; }
    /// <inheritdoc/>
    public int MinPromptRunRows => _compiled.Options.BatchInvariant ? CompileOptions.BatchInvariantFlashRunRows : 0;
    /// <inheritdoc/>
    public int MaxSpeculativeRows { get; }
    /// <inheritdoc/>
    public int HiddenSize => _hiddenSize;
    /// <inheritdoc/>
    public int EmbeddingWidth => _embeddingWidth;
    /// <inheritdoc/>
    public bool BidirectionalMediaRows => _lookahead is not null;
    /// <inheritdoc/>
    public ReasoningEffortSteering? ReasoningEfforts { get; }
    /// <inheritdoc/>
    public int PositionAxes => Math.Max(1, _posAxes);
    /// <inheritdoc/>
    public int TextPositionAxes => Math.Min(PositionAxes, _textPositionAxes);
    /// <inheritdoc/>
    public bool CaptureHiddenStates { get; set; }

    /// <summary>
    /// Whether prompt-bearing steps are padded to shape buckets (<see cref="ShapePaddingRows"/>; <see cref="EngineOptions.StepShapeBuckets"/>).
    /// </summary>
    internal bool PadsStepShapes { get; set; }

    /// <summary>
    /// Whether this decoder's prompt-bearing steps can run in shape buckets (<see cref="PadsStepShapes"/> and caches that allow it,
    /// <see cref="ShapePaddingRows"/>): then step shapes repeat, and a recording is a one-off cost of a shape, not of the step's rows.
    /// </summary>
    internal bool BucketsStepShapes => PadsStepShapes && _pool is not null && CanTruncate && _runEndRows is null && _hiddenInput is null
                                       && _commits is null && _snapshots is null;

    /// <summary>
    /// The price that decides whether a step's pad rows pay (<see cref="StepShapePrice.Pays"/>; a step whose pad rows do not pay runs at
    /// its exact shape), or null to pad wherever <see cref="PadsStepShapes"/> allows.
    /// </summary>
    internal StepShapePrice? ShapePrice { get; set; }

    /// <summary>
    /// Whether the compiled model keeps its work recorded per step shape (<see cref="CompiledModel.RecordsShapes"/>): only then can shape
    /// buckets save anything.
    /// </summary>
    internal bool RecordsStepShapes => _compiled.RecordsShapes;

    /// <summary>Rows the most recent step ran, its pad rows included (diagnostics and step prices).</summary>
    internal int LastRunRows { get; private set; }

    /// <summary>Pad rows of all steps so far (<see cref="ShapePaddingRows"/>; diagnostics and tests).</summary>
    internal long PadRowsRun { get; private set; }

    /// <summary>Pad rows of the most recent step (<see cref="ShapePaddingRows"/>; diagnostics and tests).</summary>
    internal int LastPadRows { get; private set; }

    /// <summary>Whether the most recent step ran in a shape bucket (<see cref="ShapePaddingRows"/>; diagnostics and tests).</summary>
    internal bool LastStepBucketed { get; private set; }

    /// <summary>
    /// Rows a padded step is a multiple of: within the 64- and 128-row token tiles of the GEMMs, so a padded step runs the GEMM tiles of
    /// its real rows (benchmarks.md §114).
    /// </summary>
    internal const int StepRowsBucket = 64;

    /// <summary>Logits rows a padded step is a multiple of (the extra rows repeat the last real one and are not sampled).</summary>
    internal const int LogitsRowsBucket = 8;

    /// <summary>
    /// Host work to do while a step runs on the device (<see cref="RunsAsynchronously"/>): invoked after the step is submitted and before
    /// its results are read. It must not use this decoder.
    /// </summary>
    internal Action? WhileRunning { get; set; }

    /// <summary>Whether a step's run returns before the device finishes it (<see cref="CompiledModel.RunsAsynchronously"/>).</summary>
    internal bool RunsAsynchronously => _compiled.RunsAsynchronously;

    /// <summary>Host-side phases of the most recent <see cref="Step(IReadOnlyList{SequenceInput}, IReadOnlyList{SamplingRow?}, Span{int}, Span{float})"/> (diagnostics).</summary>
    internal StepPhaseTimes LastStepPhases { get; private set; }
    /// <summary>Width of the graph's <see cref="InputRole.HiddenStates"/> input (a draft head's), 0 when it has none.</summary>
    internal int HiddenInputSize => _hiddenInputSize;
    internal CompiledModel Compiled => _compiled;
    /// <inheritdoc/>
    bool IDeviceSamplingDecoder.SamplesOnDevice => _samplingParams is not null;
    /// <inheritdoc/>
    public long DeviceMemoryBytes => _compiled.ResidentMemoryBytes + (_context?.ResidentMemoryBytes ?? 0);

    /// <summary>
    /// Width of the target-features input of the draft head's context pass (<see cref="StepContext"/>), or 0 when the decoder has none.
    /// </summary>
    internal int ContextFeatureSize => _contextFeatures is null ? 0 : (int)_contextFeatures.Shape[-1].Fixed;

    /// <summary>The model the step being packed runs (the main graph, or the context pass in <see cref="StepContext"/>).</summary>
    private CompiledModel StepModel => _contextStep ? _context! : _compiled;
    /// <inheritdoc/>
    public int KvBlockSize { get; }
    /// <inheritdoc/>
    public int KvBlocksTotal => _pool?.Total ?? 0;
    /// <inheritdoc/>
    public bool CachesKvBlocks => _pool?.CachesBlocks ?? false;
    /// <inheritdoc/>
    public int KvStateSnapshots => _pool?.SnapshotCapacity ?? 0;
    /// <inheritdoc/>
    public bool SnapshotsInsideSteps => _snapshots is not null && _pool is { SnapshotCapacity: > 0 } && DiagnosticSwitches.StepSnapshots;
    /// <inheritdoc/>
    public int KvBlocksCached => _pool?.Cached ?? 0;
    /// <inheritdoc/>
    public long KvBlocksEvicted => _pool?.Evictions ?? 0;
    /// <inheritdoc/>
    public int KvBlocksFree => _pool?.Free ?? int.MaxValue;
    /// <inheritdoc/>
    public int KvWindowBlocksTotal => _pool?.Window?.Total ?? 0;
    /// <inheritdoc/>
    public int KvWindowSlotBlocks => _pool?.Window?.SlotBlocks ?? 0;

    /// <inheritdoc/>
    public int KvWindowBlocksFree
    {
        get
        {
            TrimWindows();
            return _pool?.WindowFree ?? int.MaxValue;
        }
    }

    /// <inheritdoc/>
    public int KvWindowBlocksNeeded(int slot, int tokens)
    {
        Check(slot);
        TrimWindows();
        return _pool?.WindowNeeded(slot, _length[slot], tokens) ?? 0;
    }

    /// <inheritdoc/>
    public int KvWindowBlocksReleasable(int slot)
    {
        Check(slot);
        TrimWindows();
        return _pool?.WindowReleasable(slot) ?? 0;
    }

    /// <summary>
    /// Gives back the window blocks the slots' next queries no longer reach (published ones stay cached), as every step does first; a slot
    /// cut back later (rejected drafts of the step just run) keeps its margin, so trimming early changes nothing.
    /// </summary>
    private void TrimWindows()
    {
        if (_pool?.Window is null)
        {
            return;
        }

        for (int s = 0; s < SlotCount; s++)
        {
            _pool.Trim(s, _length[s]);
        }
    }

    /// <summary>Default rows per block of a paged cache (a multiple of the attention kernels' key tiles' granularity).</summary>
    public const int DefaultKvBlockSize = 16;

    /// <summary>
    /// Positions a window-sized cache keeps before a slot's window (<see cref="KvWindowBlocks.Margin"/>), so the slot can still be cut back
    /// by this many rows below its length at the start of its last step: a draft head that chains its draft steps rolls back over several
    /// steps. Rejected drafts of the step just run need no margin (the step's window blocks are only trimmed at the next step).
    /// </summary>
    internal const int WindowKvMargin = 64;

    /// <summary>
    /// The window margin of a target decoder (<see cref="WindowKvMargin"/> when it verifies drafts, else 0): without drafts, a cut below the
    /// window (a new prompt that diverges from the slot's context before its last step) starts the slot over, which attaches the cached
    /// blocks again (#247).
    /// </summary>
    internal static int WindowKvMarginFor(int draftTokens) => draftTokens > 0 ? WindowKvMargin : 0;

    /// <summary>The window-sized caches' keys per query (0: every cache has a row per position of the pool).</summary>
    public int KvWindow => _pool?.Window?.Window ?? 0;

    /// <summary>
    /// Rows of each window-sized cache of a paged decoder compiled from <paramref name="graph"/> (<see cref="MultiSequence.WindowedCaches"/>):
    /// enough window blocks for every slot, or for <paramref name="windowSlots"/> of them (<see cref="KvWindowBlocks.PoolBlocks"/>), plus the
    /// kept window of a one-slot decoder (<see cref="KvWindowBlocks.KeptWindowsFor"/>), or 0 when the graph has no window-sized caches or
    /// they would not be smaller than the pool of <paramref name="kvBlocks"/> blocks.
    /// </summary>
    internal static int WindowCacheRows(ComputeGraph graph, int slots, int maxBatchTokens, long kvBlocks, int blockSize = DefaultKvBlockSize,
        int margin = WindowKvMargin, int? windowSlots = null)
    {
        int windows = WindowPoolSlots(slots, windowSlots) + KvWindowBlocks.KeptWindowsFor(slots);
        var (window, caches) = MultiSequence.WindowedCaches(graph);
        if (caches.Count == 0 || blockSize <= 0)
        {
            return 0;
        }

        long blocks = KvWindowBlocks.PoolBlocks(windows, blockSize, window, margin, maxBatchTokens);
        return blocks < kvBlocks ? checked((int)blocks * blockSize) : 0;
    }

    /// <summary>
    /// Slots a window pool is sized for: <paramref name="windowSlots"/> within 1 .. <paramref name="slots"/>, or every slot when null or
    /// not positive.
    /// </summary>
    internal static int WindowPoolSlots(int slots, int? windowSlots) => windowSlots is > 0 ? Math.Min(slots, windowSlots.Value) : slots;

    /// <param name="compiled">A model compiled from <see cref="MultiSequence.Transform(ComputeGraph, int, int, int)"/>'s graph with context length
    /// <paramref name="slots"/> · <paramref name="contextLength"/> and symbol bounds U = slots, R ≥ slots.</param>
    /// <param name="slots">Number of sequence slots.</param>
    /// <param name="contextLength">Context length of each slot.</param>
    /// <param name="hasRecurrentState">Whether a slot holds state other than KV rows (then contexts cannot be truncated).</param>
    /// <param name="maxLogitsRows">Bound of the <c>R</c> symbol the model was compiled with (logits rows per step).</param>
    /// <param name="kvBlockSize">Paged cache: tokens per block (0: each slot owns <paramref name="contextLength"/> rows).</param>
    /// <param name="kvBlocks">Paged cache: blocks in the pool (the compiled cache rows / <paramref name="kvBlockSize"/>).</param>
    /// <param name="rollbackRows">Rollback rows the recurrent ops were compiled with (<see cref="MultiSequence.Result.RollbackRows"/>).</param>
    /// <param name="hiddenOutput">The graph output <see cref="HiddenStates(int, int)"/> reads (default <see cref="WellKnown.HiddenOutput"/>).</param>
    /// <param name="textPositionAxes">Leading position axes that carry a text row's position (<see cref="WellKnown.TextPositionAxes"/>).</param>
    /// <param name="snapshotRows">Paged recurrent model: spare rows of the recurrent states after the slots' for prefix-cache snapshots.</param>
    /// <param name="recurrentStates">Names of the states with a slot row (copied for snapshots).</param>
    /// <param name="kvStates">
    /// Names of the paged KV caches when every one has a row per token (copied block by block to fork slots, <see cref="ForkKv"/>; empty
    /// for a model without attention); null when some cache is laid out otherwise (compressed), which leaves forking off.
    /// </param>
    /// <param name="window">Keys per query of the window-sized caches (<see cref="MultiSequence.Result.Window"/>); 0 for none.</param>
    /// <param name="windowStates">Names of the window-sized caches (<see cref="MultiSequence.Result.WindowStates"/>).</param>
    /// <param name="efforts">The model's reasoning efforts, used when the graph takes <see cref="InputRole.SteeringScale"/>.</param>
    /// <param name="windowMargin">Positions the window-sized caches keep before a slot's window (<see cref="WindowKvMargin"/>).</param>
    /// <param name="context">A draft head's context pass, compiled in <paramref name="compiled"/>'s state scope (<see cref="StepContext"/>).</param>
    internal MultiSequenceDecoder(CompiledModel compiled, int slots, int contextLength, bool hasRecurrentState, int maxLogitsRows, int kvBlockSize = 0, int kvBlocks = 0,
        int rollbackRows = 0, string? hiddenOutput = null, int textPositionAxes = WellKnown.DefaultTextPositionAxes, int snapshotRows = 0,
        IReadOnlyList<string>? recurrentStates = null, IReadOnlyList<string>? kvStates = null, int window = 0, IReadOnlyList<string>? windowStates = null,
        ReasoningEffortSteering? efforts = null, int windowMargin = WindowKvMargin, CompiledModel? context = null)
    {
        _compiled = compiled;
        var g = compiled.Graph;
        if (context is not null)
        {
            _context = context;
            _contextFeatures = context.Graph.Input(InputRole.HiddenStates);
            foreach (var input in g.Inputs)
            {
                if (input.Input!.Role != InputRole.HiddenStates && context.Graph.TryInput(input.Input.Role) is { } mapped)
                {
                    _contextInputs[input] = mapped;
                }
            }
        }

        _tokens = g.Input(InputRole.TokenIds);
        _rows = g.Input(InputRole.SequenceRows);
        _runs = g.Input(InputRole.SequenceRuns);
        _positions = g.TryInput(InputRole.Positions);
        _outputRows = g.TryInput(InputRole.OutputRows);
        _prunedRows = PrunedRowInputs.For(g);
        _samplingParams = g.TryInput(InputRole.SamplingParameters);
        _blockTable = g.TryInput(InputRole.KvBlockTable);
        _windowTable = g.TryInput(InputRole.KvWindowBlockTable);
        _commits = g.TryInput(InputRole.SequenceCommits);
        _hiddenInput = g.TryInput(InputRole.HiddenStates);
        _runEndRows = g.TryInput(InputRole.SequenceRunEndRows);
        _snapshots = g.TryInput(InputRole.SequenceSnapshots);
        _lookahead = g.TryInput(InputRole.AttentionLookahead);
        _steering = g.TryInput(InputRole.SteeringScale);
        if (_steering is not null)
        {
            ReasoningEfforts = efforts ?? throw new ArgumentException("The graph takes reasoning-effort steering factors, but the model lists no reasoning efforts.", nameof(efforts));
        }

        _hiddenInputSize = _hiddenInput is null ? 0 : (int)_hiddenInput.Shape[-1].Fixed;
        _hiddenOutput = hiddenOutput ?? WellKnown.HiddenOutput;
        _hiddenSize = g.Outputs.TryGetValue(_hiddenOutput, out var hidden) ? (int)hidden.Shape[-1].Fixed : 0;
        if (_blockTable is not null)
        {
            KvBlockSize = kvBlockSize;
            _recurrentStates = [.. recurrentStates ?? []];
            _kvStates = [.. kvStates ?? []];
            bool snapshots = hasRecurrentState && snapshotRows > 0 && _recurrentStates.Length > 0 && compiled.CanCopyStateRows;
            bool fork = kvStates is not null && compiled.CanCopyStateRows && (!hasRecurrentState || _recurrentStates.Length > 0);
            KvWindowBlocks? windowBlocks = null;
            if (_windowTable is not null && window > 0)
            {
                _windowStates = [.. windowStates ?? []];
                long rows = compiled.Graph.States.Select(v => v.State!).First(st => _windowStates.Contains(st.Name)).Shape[0].Fixed;
                windowBlocks = new KvWindowBlocks(slots, kvBlockSize, (int)(rows / kvBlockSize), (int)_windowTable.Shape[1].Fixed, window, windowMargin,
                    compiled.CanCopyStateRows ? CopyWindowRows : null);
            }

            _pool = new KvBlockCache(slots, kvBlockSize, kvBlocks, (int)_blockTable.Shape[1].Fixed, hasRecurrentState, snapshots ? snapshotRows : 0,
                snapshots || (fork && hasRecurrentState) ? CopyStateRow : null, fork ? CopyKvRows : null, windowBlocks);
        }

        _embeddings = g.TryInput(InputRole.Embeddings);
        _embeddingMask = g.TryInput(InputRole.EmbeddingMask);
        _mediaWeightMask = g.TryInput(InputRole.MediaWeightMask);
        if ((_embeddings is null) != (_embeddingMask is null))
        {
            throw new NotSupportedException("A graph with an embeddings input needs its embedding mask (the multimodal decode graph), and the other way round.");
        }

        _embeddingWidth = _embeddings is null ? 0 : (int)_embeddings.Shape[-1].Fixed;
        _gatedEmbeddings = _embeddings is not null && MaskedEmbeddingRows.AreGated(g, _embeddings, _embeddingMask!)
            && (context is null || !_contextInputs.TryGetValue(_embeddings, out var contextEmbeddings)
                || (_contextInputs.TryGetValue(_embeddingMask!, out var contextMask) && MaskedEmbeddingRows.AreGated(context.Graph, contextEmbeddings, contextMask)));
        _posAxes = _positions is null ? 0 : _positions.Rank == 1 ? 1 : (int)_positions.Shape[-1].Fixed;
        _textPositionAxes = textPositionAxes;
        SlotCount = slots;
        ContextLength = contextLength;
        MaxBatchTokens = (int)compiled.Options.MaxTokens;
        VocabSize = (int)g.Outputs["logits"].Shape[-1].Fixed;
        EmbeddingRows = TokenEmbeddingRows.Of(g);
        CanTruncate = !hasRecurrentState;
        MaxSpeculativeRows = CanTruncate ? int.MaxValue : _commits is null ? 0 : rollbackRows;
        if (_commits is not null)
        {
            _commitBuf = new int[slots * RecurrentRollback.CommitColumns];
            _pendingRows = new int[slots];
            _pendingBase = new int[slots];
            _pendingKeep = new int[slots];
            _readBank = new int[slots];
        }

        if (_snapshots is not null)
        {
            _snapBuf = new int[slots * RecurrentSnapshots.Columns];
            _stagedRow = new int[slots];
            _stagedLength = new int[slots];
            Array.Fill(_stagedRow, -1);
        }

        _length = new int[slots];
        _tokBuf = new int[MaxBatchTokens];
        _posBuf = new int[MaxBatchTokens * Math.Max(1, _posAxes)];
        _rowBuf = new int[MaxBatchTokens * 4];
        if (_runEndRows is not null)
        {
            _runEndRowBuf = new int[MaxBatchTokens * 4];
        }

        _runBuf = new int[slots * 4];
        if (_lookahead is not null)
        {
            _lookBuf = new int[MaxBatchTokens];
        }

        if (_steering is not null)
        {
            _steeringBuf = new float[MaxBatchTokens];
        }

        MaxLogitsRows = Math.Max(slots, maxLogitsRows);
        _outBuf = new int[MaxLogitsRows];
        _paramBuf = new int[MaxLogitsRows * SamplingRow.Width];
        _sampledBuf = new int[MaxLogitsRows];
        _logprobBuf = new float[MaxLogitsRows];
        _logits = new float[(long)MaxLogitsRows * VocabSize > int.MaxValue ? throw new NotSupportedException("Logits buffer too large.") : MaxLogitsRows * VocabSize];
        _results = new Memory<float>[slots];
    }

    /// <summary>
    /// Compiles <paramref name="graph"/> (single-sequence decoder) for <paramref name="slots"/> sequences, with a device sampling head
    /// when <paramref name="deviceSampling"/> and the graph allows one.
    /// </summary>
    /// <param name="graph">The single-sequence decoder graph.</param>
    /// <param name="slots">Sequences per step.</param>
    /// <param name="contextLength">Context of each sequence.</param>
    /// <param name="maxBatchTokens">Rows per step.</param>
    /// <param name="placement">Devices and compile options.</param>
    /// <param name="deviceSampling">Append a device sampling head when the graph allows one.</param>
    /// <param name="kvCacheTokens">
    /// Paged KV cache of this many tokens shared by all slots (rounded up to whole blocks), or 0 for a cache of
    /// <paramref name="slots"/> · <paramref name="contextLength"/> rows in fixed per-slot ranges.
    /// </param>
    /// <param name="rollbackRows">
    /// Most rows of one speculative input whose recurrent state can be rolled back (pending token plus drafts); 0 for none.
    /// Only used by models with recurrent state (attention-only models roll back any number of rows).
    /// </param>
    /// <param name="hiddenOutput">The graph output a draft head reads as hidden states (default <see cref="WellKnown.HiddenOutput"/>).</param>
    /// <param name="textPositionAxes">Leading position axes that carry a text row's position (<see cref="WellKnown.TextPositionAxes"/>).</param>
    /// <param name="stateSnapshots">
    /// Paged cache of a model with recurrent state: snapshots of that state kept for prefix caching (each the size of one slot's
    /// recurrent state); 0 disables prefix caching for such models. Ignored for attention-only models and contiguous caches.
    /// </param>
    /// <param name="invariantRows">
    /// Steps of up to this many rows compute every row bit-identically to a single-row step (<see cref="CompileOptions.RowInvariantRows"/>):
    /// speculative verification rows then reproduce the logits of plain decoding.
    /// </param>
    /// <param name="windowKv">
    /// Paged only: caches that only sliding-window attention reads keep just the blocks a slot's window reaches, in a pool of their own
    /// (<see cref="WindowCacheRows"/>; <see cref="Runtime.DeviceFeatures.WindowKv"/>).
    /// </param>
    /// <param name="efforts">The model's reasoning efforts, used when the graph takes <see cref="InputRole.SteeringScale"/>.</param>
    /// <param name="windowMargin">
    /// Positions the window-sized caches keep before a slot's window (<see cref="WindowKvMargin"/>; <see cref="WindowKvMarginFor"/> for a
    /// target decoder); also sizes their pool.
    /// </param>
    /// <param name="windowSlots">
    /// Slots the window pool is sized for (<see cref="WindowPoolSlots"/>; null: all). Below <paramref name="slots"/> the pool runs out when more
    /// sequences hold full windows, and the caller keeps steps within <see cref="KvWindowBlocksFree"/> (the engine does).
    /// </param>
    /// <param name="contextGraph">
    /// A draft head's context pass (<see cref="WellKnown.DraftContextGraph"/>) over the states of <paramref name="graph"/>, compiled alongside it
    /// for <see cref="StepContext"/> where the two models' states land on one device (else the decoder has none).
    /// </param>
    internal static MultiSequenceDecoder Create(ComputeGraph graph, int slots, int contextLength, int maxBatchTokens, PlacementOptions placement, bool deviceSampling,
        long kvCacheTokens = 0, int rollbackRows = 0, string? hiddenOutput = null, int textPositionAxes = WellKnown.DefaultTextPositionAxes, int invariantRows = 0,
        int stateSnapshots = 0, bool windowKv = true, ReasoningEffortSteering? efforts = null, int windowMargin = WindowKvMargin, int? windowSlots = null,
        ComputeGraph? contextGraph = null)
    {
        int blockSize = kvCacheTokens > 0 ? DefaultKvBlockSize : 0;
        int blocksPerSlot = blockSize > 0 ? (contextLength + blockSize - 1) / blockSize : 0;
        int kvBlocks = blockSize > 0 ? (int)Math.Min(int.MaxValue / blockSize, (kvCacheTokens + blockSize - 1) / blockSize) : 0;
        int spare = blockSize > 0 ? Math.Max(0, stateSnapshots) : 0;
        int windowRows = blockSize > 0 && windowKv ? WindowCacheRows(graph, slots, maxBatchTokens, kvBlocks, blockSize, windowMargin, windowSlots) : 0;
        var ms = MultiSequence.Transform(graph, slots, blockSize, blocksPerSlot, rollbackRows, spare, windowRows);
        var decoderGraph = deviceSampling && SamplingHead.CanAppend(ms.Graph) ? SamplingHead.Append(ms.Graph) : ms.Graph;
        var c = placement.Compile;
        int maxLogitsRows = (int)Math.Min(maxBatchTokens, Math.Max(slots, c.SymbolBounds.GetValueOrDefault("R", 1)));
        var bounds = new Dictionary<string, long>(c.SymbolBounds)
        {
            [WellKnown.RunSymbol] = slots,
            ["R"] = maxLogitsRows,
        };
        var options = new CompileOptions
        {
            MaxTokens = maxBatchTokens,
            ContextLength = blockSize > 0 ? (long)kvBlocks * blockSize : (long)slots * contextLength,
            SymbolBounds = bounds,
            DisabledFeatures = c.DisabledFeatures,
            ActivationPrecision = c.ActivationPrecision,
            SplitHalfMatMul = c.SplitHalfMatMul,
            MatrixPrecision = c.MatrixPrecision,
            SegmentTiming = c.SegmentTiming,
            TimingLog = c.TimingLog,
            WeightWarmup = c.WeightWarmup,
            RowInvariantRows = Math.Max(c.RowInvariantRows, invariantRows),
            BatchInvariant = c.BatchInvariant,
            ExactSingleRowActivations = c.ExactSingleRowActivations,
            MatMulKernels = c.MatMulKernels,
            Performance = c.Performance,
            CacheFor = c.CacheFor,
            Progress = c.Progress,
            CancellationToken = c.CancellationToken,
            SharedWeights = c.SharedWeights,
            DiskExperts = c.DiskExperts,
        };
        var compiled = CompiledModel.Compile(decoderGraph, placement.WithCompile(options));
        CompiledModel? context = null;
        if (contextGraph is not null)
        {
            try
            {
                context = CompileContextPass(compiled, contextGraph, placement, options with { Progress = null },
                    g => MultiSequence.Transform(g, slots, blockSize, blocksPerSlot, rollbackRows, spare, windowRows).Graph);
            }
            catch
            {
                compiled.Dispose();
                throw;
            }
        }

        var recurrentStates = ms.States.Where(p => !MultiSequence.IsKvState(p.Key)).Select(p => p.Value.Name).ToList();
        var kv = ms.States.Where(p => MultiSequence.IsKvState(p.Key) && !ms.WindowStates.Contains(p.Value.Name)).ToList();
        var kvStates = kv.All(p => p.Key.Compression <= 1) ? kv.Select(p => p.Value.Name).ToList() : null;
        return new MultiSequenceDecoder(compiled, slots, contextLength, recurrentStates.Count > 0, maxLogitsRows, blockSize, kvBlocks, ms.RollbackRows, hiddenOutput,
            textPositionAxes, spare, recurrentStates, kvStates, ms.Window, ms.WindowStates, efforts, windowMargin, context);
    }

    /// <summary>
    /// Compiles a draft head's context pass in the state scope of <paramref name="main"/>, so it writes the main model's caches; null when its
    /// states are not all the main graph's or the two models do not both run on one device (each model would hold its own caches).
    /// </summary>
    private static CompiledModel? CompileContextPass(CompiledModel main, ComputeGraph contextGraph, PlacementOptions placement, CompileOptions options,
        Func<ComputeGraph, ComputeGraph> transform)
    {
        var graph = transform(contextGraph);
        var mainStates = StatesOf(main.Graph).ToHashSet();
        var states = StatesOf(graph).ToList();
        if (main.StateScope is null || states.Count == 0 || !states.All(mainStates.Contains) || SingleDevice(main) is not { } device)
        {
            return null;
        }

        var context = CompiledModel.Compile(graph, placement.WithCompile(options with { StateScope = main.StateScope }));
        if (SingleDevice(context) != device)
        {
            context.Dispose();
            return null;
        }

        return context;

        static IEnumerable<StateDefinition> StatesOf(ComputeGraph g)
            => g.Nodes.SelectMany(n => n.Inputs.Concat(n.Writes)).Where(v => v.Kind == ValueKind.State).Select(v => v.State!).Distinct();

        static IComputeDevice? SingleDevice(CompiledModel m)
        {
            var devices = m.Plan.Segments.Select(s => m.Plan.Slots[s.DeviceSlot].Device).Distinct().ToList();
            return devices.Count == 1 && m.Plan.StreamedSegments.Count == 0 ? devices[0] : null;
        }
    }

    /// <inheritdoc/>
    public int Length(int slot)
    {
        Check(slot);
        return _length[slot];
    }

    /// <inheritdoc/>
    public void Reset(int slot)
    {
        Check(slot);
        _length[slot] = 0;
        ClearPending(slot);
        _pool?.Release(slot, 0);
    }

    /// <inheritdoc/>
    public void DropPublishedKv() => _pool?.DropPublished();

    /// <summary>Forgets a slot's speculative rows (nothing to replay).</summary>
    private void ClearPending(int slot)
    {
        if (_commits is null)
        {
            return;
        }

        _pendingRows[slot] = 0;
        _pendingKeep[slot] = 0;
    }

    /// <summary>
    /// Sets an attention-only slot's length without computing anything: rows up to <paramref name="length"/> keep whatever the
    /// cache holds (a paged cache takes blocks for them). For draft heads, whose cache only affects draft quality (a gap after a
    /// reused prefix), never on recurrent models.
    /// </summary>
    /// <exception cref="InvalidOperationException">The decoder has recurrent state, or the paged cache has too few free blocks.</exception>
    internal void SetLength(int slot, int length)
    {
        Check(slot);
        if (!CanTruncate || length < 0 || length > ContextLength)
        {
            throw new InvalidOperationException("SetLength needs an attention-only decoder.");
        }

        if (length < _length[slot])
        {
            Truncate(slot, length);
            return;
        }

        if (_pool is not null)
        {
            if (KvBlocksNeeded(slot, length - _length[slot]) > _pool.Free || KvWindowBlocksNeeded(slot, length - _length[slot]) > _pool.WindowFree)
            {
                throw new InvalidOperationException("Not enough free KV blocks.");
            }

            _pool.Grow(slot, length);
        }

        _length[slot] = length;
    }

    /// <inheritdoc/>
    public int KvBlocksNeeded(int slot, int tokens)
    {
        Check(slot);
        return _pool?.Needed(slot, _length[slot], tokens) ?? 0;
    }

    /// <inheritdoc/>
    public int KvBlocksReleasable(int slot)
    {
        Check(slot);
        return _pool?.Releasable(slot) ?? 0;
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">The slot is not empty.</exception>
    public int ShareKvPrefix(int slot, int source, int tokens)
    {
        Check(slot);
        Check(source);
        if (_pool is null || slot == source)
        {
            return 0;
        }

        if (_length[slot] != 0)
        {
            throw new InvalidOperationException($"Slot {slot} must be empty to share a prefix.");
        }

        if (!CanTruncate)
        {
            return 0;   // the source's recurrent state is not the state after the shared blocks
        }

        int blocks = _pool.Share(slot, source, Math.Min(tokens, _length[source]) / KvBlockSize);
        _length[slot] = blocks * KvBlockSize;
        return _length[slot];
    }

    /// <inheritdoc/>
    public int FindKvBlocks(ReadOnlySpan<UInt128> hashes, out int inUse)
    {
        inUse = 0;
        return _pool?.Find(hashes, out inUse) ?? 0;
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">The slot's context is not a whole number of blocks.</exception>
    public int AttachKvBlocks(int slot, ReadOnlySpan<UInt128> hashes)
    {
        Check(slot);
        if (_pool is null)
        {
            return 0;
        }

        int added = _pool.Attach(slot, _length[slot], hashes) * KvBlockSize;
        if (added > 0)
        {
            ClearPending(slot);
            _length[slot] += added;
        }

        return added;
    }

    /// <inheritdoc/>
    public void PublishKvBlocks(int slot, int firstBlock, ReadOnlySpan<UInt128> hashes)
    {
        Check(slot);
        if (_pool is null || !_pool.CachesBlocks)
        {
            return;
        }

        int full = _length[slot] / KvBlockSize;
        if (firstBlock < full)
        {
            _pool.Publish(slot, firstBlock, hashes[..Math.Min(hashes.Length, full - firstBlock)]);
        }
    }

    /// <inheritdoc/>
    public void KeepKvWindow(int slot, int from, int to, bool firm)
    {
        Check(slot);
        if (_pool is { CachesBlocks: true })
        {
            _pool.KeepWindow(slot, from, Math.Min(to, _length[slot]), firm);
        }
    }

    /// <inheritdoc/>
    public void LoosenKeptKvWindows() => _pool?.LoosenWindows();

    /// <inheritdoc/>
    public bool SaveKvStateSnapshot(int slot, UInt128 hash, bool speculative = false)
    {
        Check(slot);
        if (_pool is null || _pool.SnapshotCapacity == 0 || _length[slot] % KvBlockSize != 0 || (_commits is not null && _pendingRows[slot] != 0))
        {
            return false;
        }

        return _pool.SaveSnapshot(slot, hash, speculative);
    }

    /// <inheritdoc/>
    public bool SpeculativeSnapshotRoom => _pool is { SpeculativeSnapshotRoom: true };

    /// <inheritdoc/>
    public bool SaveKvStateSnapshotAt(int slot, int length, UInt128 hash)
    {
        Check(slot);
        if (_pool is null || _stagedRow.Length == 0 || _stagedRow[slot] < 0 || _stagedLength[slot] != length || length > _length[slot])
        {
            return false;
        }

        int row = _stagedRow[slot];
        _stagedRow[slot] = -1;
        return _pool.CommitSnapshot(row, hash);
    }

    /// <summary>
    /// Fills the snapshots table of a step: an input asking for the state after some of its rows (<see cref="SequenceInput.StateSnapshotRows"/>,
    /// ending on a block boundary) gets a reserved snapshot row, which <see cref="SaveKvStateSnapshotAt"/> keeps after the step. Rows the
    /// previous step stored into and nobody kept are released first.
    /// </summary>
    private void FillSnapshots(IReadOnlyList<SequenceInput> inputs)
    {
        for (int s = 0; s < _stagedRow.Length; s++)
        {
            if (_stagedRow[s] >= 0)
            {
                _pool?.ReleaseSnapshot(_stagedRow[s]);
                _stagedRow[s] = -1;
            }
        }

        for (int u = 0; u < inputs.Count; u++)
        {
            var input = inputs[u];
            int k = input.StateSnapshotRows;
            int row = -1;
            if (SnapshotsInsideSteps && k > 0 && k <= input.Tokens.Length && !input.Speculative && (_length[input.Slot] + k) % KvBlockSize == 0)
            {
                row = _pool!.ReserveSnapshot(input.SpeculativeSnapshot);
            }

            _snapBuf[u * RecurrentSnapshots.Columns] = row >= 0 ? k : 0;
            _snapBuf[u * RecurrentSnapshots.Columns + 1] = Math.Max(0, row);
            if (row >= 0)
            {
                _stagedRow[input.Slot] = row;
                _stagedLength[input.Slot] = _length[input.Slot] + k;
            }
        }
    }

    /// <summary>True when an input of the step is <see cref="SequenceInput.Speculative"/> (a verification step, #794).</summary>
    private static bool AnySpeculative(IReadOnlyList<SequenceInput> inputs)
    {
        for (int i = 0; i < inputs.Count; i++)
        {
            if (inputs[i].Speculative)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Copies every recurrent state's row <paramref name="from"/> to row <paramref name="to"/> (slots, then snapshot rows).</summary>
    private bool CopyStateRow(int from, int to) => _compiled.CopyStateRows(_recurrentStates, from, to);

    /// <inheritdoc/>
    public int PrepareDecodeSteps(bool deviceSampling)
    {
        var run = new RunParameters();
        if (deviceSampling && _samplingParams is not null)
        {
            run.SkipOutputs.Add("logits");
        }

        if (_hiddenSize > 0)
        {
            run.SkipOutputs.Add(_hiddenOutput);
        }

        for (int n = 1; n <= SlotCount; n++)
        {
            run.Symbols[WellKnown.TokenSymbol] = n;
            run.Symbols["R"] = n;
            run.Symbols[WellKnown.RunSymbol] = n;
            run.Symbols[WellKnown.LookaheadSymbol] = 1;
            run.Symbols[WellKnown.PrunedSymbol] = n;
            run.Symbols[WellKnown.PrunedLookaheadSymbol] = 1;
            run.Symbols[WellKnown.RowInvariantStepSymbol] = 0;
            run.Symbols[WellKnown.EmptyRunsStepSymbol] = 0;
            run.Symbols[WellKnown.ShortRunsStepSymbol] = 1;
            _compiled.Prepare(run);
        }

        return SlotCount;
    }

    /// <summary>Copies <paramref name="count"/> token rows of every paged KV cache with a row per position (copy-on-write of a shared block).</summary>
    private bool CopyKvRows(int from, int to, int count) => _compiled.CopyStateRows(_kvStates, from, to, count);

    /// <summary>Copies <paramref name="count"/> rows of every window-sized KV cache (copy-on-write of a shared window block).</summary>
    private bool CopyWindowRows(int from, int to, int count) => _compiled.CopyStateRows(_windowStates, from, to, count);

    /// <inheritdoc/>
    public bool ForkKv(int slot, int source)
    {
        Check(slot);
        Check(source);
        if (_pool is null || _length[slot] != 0 || (_commits is not null && _pendingRows[source] != 0) || !_pool.Fork(slot, source))
        {
            return false;
        }

        _length[slot] = _length[source];
        return true;
    }


    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">The model has recurrent state and <paramref name="length"/> is neither 0 nor the current length.</exception>
    public void Truncate(int slot, int length)
    {
        Check(slot);
        if (length < 0 || length > _length[slot])
        {
            throw new ArgumentOutOfRangeException(nameof(length));
        }

        if (length != _length[slot] && length != 0 && !CanTruncate)
        {
            // Recurrent state: only rows of the last speculative input can be dropped; the next step replays the kept ones.
            if (_commits is null || _pendingRows[slot] == 0 || length < _pendingBase[slot])
            {
                throw new NotSupportedException("This model's recurrent state cannot be truncated (only the rows of its last speculative input).");
            }

            _pendingKeep[slot] = length - _pendingBase[slot];
        }
        else if (length == 0)
        {
            ClearPending(slot);
        }

        if (_pool is not null)
        {
            // Never write into a shared or published block: a cut inside one keeps it for copy-on-write where the device copies rows,
            // else drops the whole block (the context ends at its start; #743).
            length = _pool.Truncate(slot, length);
        }

        _length[slot] = length;
    }

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">Too many inputs, a slot twice, an empty input, more rows than <see cref="MaxBatchTokens"/>
    /// or more logits rows than <see cref="MaxLogitsRows"/>.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A token id is negative or not below <see cref="EmbeddingRows"/>.</exception>
    /// <exception cref="InvalidOperationException">A slot's context would overflow.</exception>
    public IReadOnlyList<Memory<float>> Step(IReadOnlyList<SequenceInput> inputs) => Step(inputs, s_noSampling, [], []);

    /// <inheritdoc/>
    public IReadOnlyList<Memory<float>> Step(IReadOnlyList<SequenceInput> inputs, IReadOnlyList<SamplingRow?> sampling, Span<int> tokens, Span<float> logprobs)
    {
        int count = inputs.Count;
        if (count == 0)
        {
            return [];
        }

        if (count > SlotCount)
        {
            throw new ArgumentException("More inputs than slots.");
        }

        long t0 = Stopwatch.GetTimestamp();
        var (T, R) = PackInputs(inputs);
        int padRows = ShapePaddingRows(inputs, T);
        bool bucketed = padRows >= 0;
        padRows = Math.Max(0, padRows);
        LastPadRows = padRows;
        LastStepBucketed = bucketed;
        PadRowsRun += padRows;
        if (_pool is not null)
        {
            GrowBlocksForStep(inputs, padRows);
        }

        bool anyLogits = R > 0;
        if (!anyLogits)
        {
            _outBuf[R++] = T - 1;   // the graph needs at least one output row
        }

        // A prompt-bearing step of a bucketed shape: pad rows on the last run, empty runs up to the slot count, logits rows of the
        // last real row (sampling skips them); the results below read the real rows only.
        int runs = count;
        int logitsRows = R;
        if (bucketed)
        {
            PadStep(inputs, T, padRows);
            T += padRows;
        }

        LastRunRows = T;
        if (bucketed)
        {
            runs = SlotCount;
            logitsRows = Math.Min(MaxLogitsRows, (R + LogitsRowsBucket - 1) / LogitsRowsBucket * LogitsRowsBucket);
            _outBuf.AsSpan(R, logitsRows - R).Fill(_outBuf[R - 1]);
        }

        bool needLogits = SetSamplingRows(inputs, sampling, logitsRows, anyLogits, out bool anySampled);
        if (anySampled && (tokens.Length < R || logprobs.Length < R))
        {
            throw new ArgumentException($"The step samples {R} rows on the device; the token and log-probability spans are shorter.");
        }

        long t1 = Stopwatch.GetTimestamp();
        SetStepInput(_tokens, _tokBuf.AsSpan(0, T));
        if (_steering is not null)
        {
            SetStepInput<float>(_steering, _steeringBuf.AsSpan(0, T));
        }

        if (_positions is not null)
        {
            SetStepInput<int>(_positions, _posBuf.AsSpan(0, T * _posAxes));
        }

        if (_embeddings is not null)
        {
            UploadEmbeddings(T);
        }

        SetStepInput<int>(_rows, _rowBuf.AsSpan(0, T * 4));
        SetStepInput<int>(_runs, _runBuf.AsSpan(0, runs * 4));
        if (_runEndRows is not null)
        {
            SetStepInput<int>(_runEndRows, _runEndRowBuf.AsSpan(0, T * 4));
        }

        if (_commits is not null)
        {
            SetStepInput<int>(_commits, _commitBuf.AsSpan(0, count * RecurrentRollback.CommitColumns));
        }

        if (_snapshots is not null)
        {
            FillSnapshots(inputs);
            SetStepInput<int>(_snapshots, _snapBuf.AsSpan(0, count * RecurrentSnapshots.Columns));
        }

        if (_prunedRows is not null && !_contextStep)
        {
            // The pruned layers compute each run's rows from its first output row (#1317), every row when the hidden states are read; a step padded
            // to a shape bucket rounds them up to a bucket of rows too. The output rows then index the pruned rows.
            _prunedRows.Set(_compiled, _run, _runBuf.AsSpan(0, runs * 4), runs, _outBuf.AsSpan(0, logitsRows), _positions is null ? [] : _posBuf.AsSpan(0, T * _posAxes),
                CaptureHiddenStates, bucketed ? StepRowsBucket : 0, _lookahead is not null && _anyLookahead ? _lookBuf.AsSpan(0, T) : default);
        }

        if (_outputRows is not null)
        {
            SetStepInput<int>(_outputRows, _outBuf.AsSpan(0, logitsRows));
        }

        _run.Symbols[WellKnown.TokenSymbol] = T;
        _run.Symbols["R"] = logitsRows;
        _run.Symbols[WellKnown.RunSymbol] = runs;
        // A bucketed step's runs table is filled with empty runs up to the slot count (#1057: kernel choices that assume every run has
        // rows must not apply to it).
        _run.Symbols[WellKnown.EmptyRunsStepSymbol] = bucketed ? 1 : 0;
        // Batch-invariant compiles skip the split-K decoding of short runs in steps of long runs only (#1453; pad rows never lengthen a short run).
        _run.Symbols[WellKnown.ShortRunsStepSymbol] = AnyShortRun(inputs) ? 1 : 0;
        // Speculative steps take the row-invariant kernels of a target decoder's compile, all others (prompt chunks, plain decode rows) the
        // plain ones, so a prompt chunk of 2 .. k + 1 rows computes what a session's does (#794).
        _run.Symbols[WellKnown.RowInvariantStepSymbol] = AnySpeculative(inputs) ? 1 : 0;
        if (_lookahead is not null)
        {
            // Steps without image rows bind one ignored entry, so they keep the usual attention kernels.
            SetStepInput<int>(_lookahead, _lookBuf.AsSpan(0, _anyLookahead ? T : 1));
            _run.Symbols[WellKnown.LookaheadSymbol] = _anyLookahead ? T : 1;
        }

        _run.SkipOutputs.Clear();
        if (!needLogits)
        {
            _run.SkipOutputs.Add("logits");
        }

        if (_hiddenSize > 0 && !CaptureHiddenStates)
        {
            _run.SkipOutputs.Add(_hiddenOutput);
        }

        long t2 = Stopwatch.GetTimestamp();
        StepModel.Run(_run);
        long t3 = Stopwatch.GetTimestamp();
        WhileRunning?.Invoke();
        long t4 = Stopwatch.GetTimestamp();
        for (int u = 0; u < count; u++)
        {
            var input = inputs[u];
            if (_commits is not null)
            {
                UpdatePending(input, u);
            }

            _length[input.Slot] += input.Tokens.Length;
        }

        if (padRows > 0)
        {
            // The blocks only pad rows wrote go back, so a slot holds the blocks of its context as without padding (a fork shares all of
            // a slot's blocks, and copies only a partly filled last one before writing to it). The device runs the next step after this
            // one, so a block taken again by another slot is written after the pad rows.
            int slot = inputs[^1].Slot;
            _pool!.Release(slot, _pool.BlocksFor(_length[slot]));
        }

        if (CaptureHiddenStates && _hiddenSize > 0)
        {
            NoteHiddenRows(inputs);
        }

        if (needLogits)
        {
            // The per-input results are slices of one buffer (no per-sequence copies).
            ReadLogits(logitsRows);
        }

        if (anySampled)
        {
            _compiled.GetOutput<int>(SamplingHead.TokensOutput, _sampledBuf.AsSpan(0, logitsRows));
            _compiled.GetOutput<float>(SamplingHead.LogprobsOutput, _logprobBuf.AsSpan(0, logitsRows));
        }

        for (int u = 0, r = 0; u < count; u++)
        {
            int rows = inputs[u].OutputRows;
            if (rows > 0 && u < sampling.Count && sampling[u] is not null)
            {
                _sampledBuf.AsSpan(r, rows).CopyTo(tokens[r..]);
                _logprobBuf.AsSpan(r, rows).CopyTo(logprobs[r..]);
                _results[u] = Memory<float>.Empty;
            }
            else
            {
                _results[u] = rows == 0 ? Memory<float>.Empty : _logits.AsMemory(r * VocabSize, rows * VocabSize);
            }

            r += rows;
        }
        LastStepPhases = new StepPhaseTimes(Stopwatch.GetElapsedTime(t0, t1).TotalMilliseconds, Stopwatch.GetElapsedTime(t1, t2).TotalMilliseconds,
            Stopwatch.GetElapsedTime(t2, t3).TotalMilliseconds, Stopwatch.GetElapsedTime(t4).TotalMilliseconds, StepModel.LastRunTimings,
            Stopwatch.GetElapsedTime(t3, t4).TotalMilliseconds);
        return new ArraySegment<Memory<float>>(_results, 0, count);
    }

    /// <summary>
    /// After a step: a speculative input's rows are now recorded (all kept unless <see cref="Truncate"/> says otherwise, in the
    /// bank the step did not read); any other input consumed the slot's replay.
    /// </summary>
    private void UpdatePending(SequenceInput input, int u)
    {
        int slot = input.Slot;
        if (_commitBuf[u * RecurrentRollback.CommitColumns + 2] != 0)
        {
            _pendingBase[slot] = _length[slot];
            _pendingRows[slot] = input.Tokens.Length;
            _pendingKeep[slot] = input.Tokens.Length;
            _readBank[slot] = 1 - _readBank[slot];
        }
        else
        {
            ClearPending(slot);
        }
    }

    /// <summary>
    /// After a step with <see cref="CaptureHiddenStates"/>: remembers where each input's rows start. Nothing is read yet;
    /// <see cref="HiddenStates(int, int)"/> reads only the rows asked for (e.g. the kept rows of a verification input).
    /// </summary>
    private void NoteHiddenRows(IReadOnlyList<SequenceInput> inputs)
    {
        if (_inputRows.Length < SlotCount)
        {
            _inputRows = new int[SlotCount];
        }

        for (int u = 0; u < inputs.Count; u++)
        {
            _inputRows[u] = _runBuf[u * 4 + 1];
        }
    }

    /// <inheritdoc/>
    /// <remarks>Reads just these rows from the device's output (valid until the next step).</remarks>
    /// <exception cref="InvalidOperationException">Hidden states were not captured in the last step.</exception>
    public ReadOnlyMemory<float> HiddenStates(int input, int rows) => HiddenStates(input, 0, rows);

    /// <summary>
    /// The hidden states of rows <paramref name="firstRow"/> to <paramref name="firstRow"/> + <paramref name="rows"/> of input
    /// <paramref name="input"/> of the last step (<see cref="HiddenStates(int, int)"/>); reads just these rows.
    /// </summary>
    /// <exception cref="InvalidOperationException">Hidden states were not captured in the last step.</exception>
    internal ReadOnlyMemory<float> HiddenStates(int input, int firstRow, int rows)
    {
        if (!CaptureHiddenStates || _hiddenSize == 0)
        {
            throw new InvalidOperationException("Hidden states are not captured (set CaptureHiddenStates before the step).");
        }

        if (_hiddenBuf.Length < (long)rows * _hiddenSize)
        {
            _hiddenBuf = new float[(long)Math.Max(rows, 16) * _hiddenSize];
        }

        var destination = _hiddenBuf.AsMemory(0, rows * _hiddenSize);
        _compiled.GetOutput(_hiddenOutput, HiddenByteOffset(input, firstRow), MemoryMarshal.AsBytes(destination.Span));
        return destination;
    }

    /// <summary>Byte offset of row <paramref name="row"/> of input <paramref name="input"/> in the last step's hidden-state output.</summary>
    private long HiddenByteOffset(int input, int row) => ((long)_inputRows[input] + row) * _hiddenSize * sizeof(float);

    /// <summary>
    /// Sets the draft-head input (<see cref="InputRole.HiddenStates"/>, [T, <see cref="HiddenInputSize"/>]) for the next
    /// <see cref="Step(IReadOnlyList{SequenceInput})"/>: one row per token of the step's inputs, in input order.
    /// </summary>
    internal void SetHiddenInput(ReadOnlySpan<float> rows) => _compiled.SetInput<float>(_hiddenInput!, rows);

    /// <summary>
    /// Validates the inputs and fills the per-step host buffers (tokens, row table, positions, runs, output rows). Returns the
    /// number of token rows and logits rows.
    /// </summary>
    private (int Tokens, int LogitsRows) PackInputs(IReadOnlyList<SequenceInput> inputs)
    {
        int count = inputs.Count;
        int T = 0;
        int R = 0;
        _anyLookahead = false;
        if (_embRowsDirty > 0)
        {
            // Rows a previous step filled: token rows of this step read zeros there (gated graphs never read their embedding rows).
            if (!_gatedEmbeddings)
            {
                _embBuf.AsSpan(0, _embRowsDirty * _embeddingWidth).Clear();
            }

            _maskBuf.AsSpan(0, _embRowsDirty).Clear();
            _mediaBuf.AsSpan(0, Math.Min(_mediaBuf.Length, _embRowsDirty)).Clear();
            _embRowsDirty = 0;
        }

        _embRowsUsed = 0;

        Span<bool> seen = stackalloc bool[SlotCount];
        for (int u = 0; u < count; u++)
        {
            var inp = inputs[u];
            Check(inp.Slot);
            if (seen[inp.Slot])
            {
                throw new ArgumentException($"Slot {inp.Slot} appears twice in one step.");
            }

            seen[inp.Slot] = true;
            int n = inp.Tokens.Length;
            if (n == 0)
            {
                throw new ArgumentException($"Empty input for slot {inp.Slot}.");
            }

            // Placeholder ids of embedding rows are gathered too (their embedding is replaced afterwards).
            TokenEmbeddingRows.Check(inp.Tokens.Span, EmbeddingRows, nameof(inputs));

            if (T + n > MaxBatchTokens)
            {
                throw new ArgumentException($"Step has more than {MaxBatchTokens} rows.");
            }

            int pos0 = _length[inp.Slot];
            if (pos0 + n > ContextLength)
            {
                throw new InvalidOperationException($"Context of slot {inp.Slot} full ({pos0} + {n} > {ContextLength}).");
            }

            int rows = inp.OutputRows;
            if (R + rows > MaxLogitsRows)
            {
                throw new ArgumentException($"Step asks for more than {MaxLogitsRows} logits rows.");
            }

            inp.Tokens.Span.CopyTo(_tokBuf.AsSpan(T));
            if (_steering is not null)
            {
                _steeringBuf.AsSpan(T, n).Fill(inp.SteeringScale ?? ReasoningEfforts!.DefaultScale);
            }

            var explicitPositions = inp.Positions.Span;
            if (!explicitPositions.IsEmpty && explicitPositions.Length != n * Math.Max(1, _posAxes))
            {
                throw new ArgumentException($"Input of slot {inp.Slot} has {explicitPositions.Length} position ids for {n} rows of {Math.Max(1, _posAxes)} axes.");
            }

            for (int i = 0; i < n; i++)
            {
                int row = T + i;
                int pos = pos0 + i;
                _rowBuf[row * 4] = inp.Slot;
                _rowBuf[row * 4 + 1] = pos;
                _rowBuf[row * 4 + 2] = n;
                _rowBuf[row * 4 + 3] = u;
                if (_runEndRows is not null)
                {
                    _rowBuf.AsSpan(row * 4, 4).CopyTo(_runEndRowBuf.AsSpan(row * 4));
                    _runEndRowBuf[row * 4 + 1] = pos0 + n - 1;
                }

                if (!explicitPositions.IsEmpty)
                {
                    explicitPositions.Slice(i * _posAxes, _posAxes).CopyTo(_posBuf.AsSpan(row * _posAxes));
                    continue;
                }

                // Text rows use the same position on the leading axes (M-RoPE: temporal/height/width), extra axes 0.
                for (int a = 0; a < _posAxes; a++)
                {
                    _posBuf[row * _posAxes + a] = a < _textPositionAxes ? pos + inp.PositionOffset : 0;
                }
            }

            if (inp.Embeddings is { Count: > 0 } || !inp.MediaWeights.IsEmpty)
            {
                PackEmbeddings(inp, T);
            }

            if (_lookahead is not null)
            {
                PackLookahead(inp, T);
            }

            _runBuf[u * 4] = inp.Slot;
            _runBuf[u * 4 + 1] = T;
            _runBuf[u * 4 + 2] = n;
            _runBuf[u * 4 + 3] = pos0;
            if (_commits is not null)
            {
                FillCommit(inp, u, pos0);
            }

            for (int i = n - rows; i < n; i++)
            {
                _outBuf[R++] = T + i;
            }

            T += n;
        }

        return (T, R);
    }

    /// <summary>
    /// Writes an input's embedding rows (and their row mask and media weights) at the step rows starting at <paramref name="first"/>.
    /// </summary>
    /// <exception cref="NotSupportedException">The decoder was compiled without the multimodal graph.</exception>
    /// <exception cref="ArgumentException">A run is not a whole number of rows or lies outside the input.</exception>
    /// <summary>
    /// Lookahead entries of an input's rows (<see cref="InputRole.AttentionLookahead"/>): the input's explicit <see cref="SequenceInput.Lookahead"/>
    /// (clipped to its last row), else the rows of each embedding run (one image's rows in this input) see the rest of the run; other rows none.
    /// </summary>
    /// <exception cref="ArgumentException">The explicit lookahead does not have one entry per row.</exception>
    private void PackLookahead(SequenceInput input, int first)
    {
        int n = input.Tokens.Length;
        _lookBuf.AsSpan(first, n).Clear();
        if (!input.Lookahead.IsEmpty)
        {
            var look = input.Lookahead.Span;
            if (look.Length != n)
            {
                throw new ArgumentException($"Input of slot {input.Slot} has {look.Length} lookahead entries for {n} rows.");
            }

            for (int i = 0; i < n; i++)
            {
                int ahead = Math.Clamp(look[i], 0, n - 1 - i);
                _lookBuf[first + i] = ahead;
                _anyLookahead |= ahead > 0;
            }

            return;
        }

        foreach (var run in input.Embeddings ?? [])
        {
            int rows = run.Rows(_embeddingWidth);
            for (int i = 0; i < rows; i++)
            {
                _lookBuf[first + run.Row + i] = rows - 1 - i;
            }

            _anyLookahead |= rows > 1;
        }
    }

    private void PackEmbeddings(SequenceInput input, int first)
    {
        if (_embeddings is null)
        {
            throw new NotSupportedException("This decoder takes token rows only; create it with media input (LlmModel.CreateBatchDecoder) for embedding rows.");
        }

        EnsureEmbeddingBuffers();
        int n = input.Tokens.Length;
        foreach (var run in input.Embeddings ?? [])
        {
            int rows = run.Rows(_embeddingWidth);
            if (rows * _embeddingWidth != run.Values.Length || run.Row < 0 || run.Row + rows > n)
            {
                throw new ArgumentException($"An embedding run of slot {input.Slot} ({run.Values.Length} values at row {run.Row}) is not whole rows of width {_embeddingWidth} inside the input's {n} rows.");
            }

            run.Values.Span.CopyTo(_embBuf.AsSpan((first + run.Row) * _embeddingWidth));
            _maskBuf.AsSpan(first + run.Row, rows).Fill(1);
            _embRowsUsed = Math.Max(_embRowsUsed, first + run.Row + rows);
            _mediaBuf.AsSpan(first + run.Row, rows).Fill(run.MediaWeights ? 1 : 0);
        }

        var media = input.MediaWeights.Span;
        if (!media.IsEmpty)
        {
            if (media.Length != n)
            {
                throw new ArgumentException($"Input of slot {input.Slot} has {media.Length} media weight flags for {n} rows.");
            }

            for (int i = 0; i < n; i++)
            {
                _mediaBuf[first + i] = media[i] ? 1 : 0;
            }
        }

        _embRowsDirty = first + n;
    }

    private void EnsureEmbeddingBuffers()
    {
        if (_embBuf.Length == 0)
        {
            _embBuf = new float[(long)MaxBatchTokens * _embeddingWidth];
            _maskBuf = new float[MaxBatchTokens];
            _mediaBuf = new float[MaxBatchTokens];
        }
    }

    /// <summary>
    /// Uploads the embedding rows, row mask and media weight mask of a step of <paramref name="rows"/> rows (zero for token rows). A gated graph
    /// takes the embedding rows up to the step's last media row only: none in a text-only step, where the whole upload was rows × width f32
    /// zeros (21 MB at 2,048 rows of Gemma 4 E4B, #1336).
    /// </summary>
    private void UploadEmbeddings(int rows)
    {
        EnsureEmbeddingBuffers();
        SetStepInput<float>(_embeddings!, _embBuf.AsSpan(0, (_gatedEmbeddings ? Math.Min(_embRowsUsed, rows) : rows) * _embeddingWidth));
        SetStepInput<float>(_embeddingMask!, _maskBuf.AsSpan(0, rows));
        if (_mediaWeightMask is not null)
        {
            SetStepInput<float>(_mediaWeightMask, _mediaBuf.AsSpan(0, rows));
        }
    }

    /// <summary>The commits row of input <paramref name="u"/>: replay the slot's kept speculative rows, record this input if speculative.</summary>
    private void FillCommit(SequenceInput input, int u, int position)
    {
        int slot = input.Slot;
        bool tentative = input.Speculative && input.Tokens.Length > 1;
        if (tentative && input.Tokens.Length > MaxSpeculativeRows)
        {
            throw new ArgumentException($"A speculative input of slot {slot} has {input.Tokens.Length} rows; at most {MaxSpeculativeRows} can be rolled back.");
        }

        var row = _commitBuf.AsSpan(u * RecurrentRollback.CommitColumns, RecurrentRollback.CommitColumns);
        row[0] = position == 0 ? 0 : _pendingKeep[slot];
        row[1] = _readBank[slot];
        row[2] = tentative ? 1 : 0;
        row[3] = 0;
    }

    /// <summary>Allocates the KV blocks every input of the step needs and uploads the block table when it changed.</summary>
    /// <param name="inputs">The step's inputs.</param>
    /// <param name="padRows">Rows the last input's run is padded with (<see cref="ShapePaddingRows"/>): their KV rows need blocks too.</param>
    private void GrowBlocksForStep(IReadOnlyList<SequenceInput> inputs, int padRows)
    {
        var pool = _pool!;
        int count = inputs.Count;
        // Window blocks the slots' next queries no longer reach go back first (published ones stay cached), then the step takes new ones.
        TrimWindows();

        int need = 0, windowNeed = 0;
        for (int u = 0; u < count; u++)
        {
            int slot = inputs[u].Slot, tokens = inputs[u].Tokens.Length + (u == count - 1 ? padRows : 0);
            need += KvBlocksNeeded(slot, tokens);
            windowNeed += pool.WindowNeeded(slot, _length[slot], tokens);
        }

        if (need > pool.Free)
        {
            throw new InvalidOperationException($"The step needs {need} KV blocks, {pool.Free} are free.");
        }

        if (windowNeed > pool.WindowFree)
        {
            throw new InvalidOperationException($"The step needs {windowNeed} window KV blocks, {pool.WindowFree} are free.");
        }

        for (int u = 0; u < count; u++)
        {
            int slot = inputs[u].Slot;
            if (!pool.Unshare(slot, _length[slot]))
            {
                throw new InvalidOperationException($"Slot {slot} shares the block it writes into and the device cannot copy it.");
            }

            pool.Grow(slot, _length[slot] + inputs[u].Tokens.Length + (u == count - 1 ? padRows : 0));
        }

        if (pool.TableDirty)
        {
            SetBothInputs(_blockTable!, pool.Table);
            pool.TableDirty = false;
        }

        if (pool.Window is { TableDirty: true } window)
        {
            SetBothInputs(_windowTable!, window.Table);
            window.TableDirty = false;
        }
    }

    /// <summary>
    /// Whether a step runs in a shape bucket, and the rows it is padded with up to a multiple of <see cref="StepRowsBucket"/>: a
    /// prompt-bearing step (some non-speculative input of several rows) of a decoder that pads (<see cref="PadsStepShapes"/>), so that steps of nearby
    /// row counts, run counts and logits rows share one recorded step (and its CUDA graph) instead of each paying a first run.
    /// Decode-only steps keep their exact (prepared) shapes, and so do speculative verification steps (#1437): their inputs of several rows
    /// are a token and its drafts, not a prompt chunk, so a step without a prompt chunk is a decode step, and pad rows never extend a
    /// speculative input (a step whose last input is one is bucketed by its runs and logits rows only). Padding a verification step of
    /// 2 × 4 rows to 64 multiplied its rows by eight and ran its real rows through other kernels than the exact step (the target features a
    /// block drafter reads after each verification moved by ~3e-4 relative on CUDA, enough to flip a DeepSeek-V4.1 DSpark draft whose
    /// top-2 gap was 6e-3). The pad rows extend the last run past its end: positions a sequence has
    /// not reached, whose KV rows its own later rows overwrite before any query reads them. So bucketing needs causal attention over
    /// paged caches (window-sized caches take blocks by position too; no recurrent state, bidirectional runs or hidden-state inputs),
    /// and pad rows a last input of several rows with room in its slot's context and blocks for them (else the step is bucketed by its
    /// runs and logits rows only). With a <see cref="ShapePrice"/>, a step whose pad rows cost more than a recording runs at its exact
    /// shape.
    /// </summary>
    /// <returns>The pad rows, or -1 when the step runs at its exact shape.</returns>
    private int ShapePaddingRows(IReadOnlyList<SequenceInput> inputs, int rows)
    {
        if (!PadsStepShapes || !AnyPromptChunk(inputs) || _pool is not { } pool || !CanTruncate || _runEndRows is not null
            || _hiddenInput is not null || _commits is not null || _snapshots is not null)
        {
            return -1;
        }

        int padded = Math.Min(MaxBatchTokens, (rows + StepRowsBucket - 1) / StepRowsBucket * StepRowsBucket);
        var last = inputs[^1];
        int pad = padded - rows;
        if (pad <= 0 || last.Tokens.Length < 2 || last.Speculative || _length[last.Slot] + last.Tokens.Length + pad > ContextLength)
        {
            return 0;
        }

        if (_compiled.Options.BatchInvariant && last.Tokens.Length < CompileOptions.BatchInvariantFlashRunRows)
        {
            // Batch-invariant steps take a run's attention form from its rows: pad rows would move a short run onto flash attention.
            return 0;
        }

        if (ShapePrice is { } price && !price.Pays(pad))
        {
            // The pad rows would cost more than the recording of a new shape they may save (a device whose rows are expensive).
            return -1;
        }

        int need = 0, windowNeed = 0;
        for (int u = 0; u < inputs.Count; u++)
        {
            int tokens = inputs[u].Tokens.Length + (u == inputs.Count - 1 ? pad : 0);
            need += KvBlocksNeeded(inputs[u].Slot, tokens);
            windowNeed += KvWindowBlocksNeeded(inputs[u].Slot, tokens);
        }

        return need <= pool.Free && windowNeed <= pool.WindowFree ? pad : 0;
    }

    /// <summary>Whether some input of a step has fewer rows than a batch-invariant step's flash attention takes (<see cref="WellKnown.ShortRunsStepSymbol"/>).</summary>
    private static bool AnyShortRun(IReadOnlyList<SequenceInput> inputs)
    {
        for (int i = 0; i < inputs.Count; i++)
        {
            if (inputs[i].Tokens.Length < CompileOptions.BatchInvariantFlashRunRows)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Whether some input of a step is a prompt chunk: several rows that are not a token and its drafts.</summary>
    private static bool AnyPromptChunk(IReadOnlyList<SequenceInput> inputs)
    {
        for (int i = 0; i < inputs.Count; i++)
        {
            if (inputs[i].Tokens.Length > 1 && !inputs[i].Speculative)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Appends <paramref name="padRows"/> rows (none or more) to the last run of a step packed into <paramref name="rows"/> rows (repeats of
    /// its last token at the positions after it) and fills the run table up to <see cref="SlotCount"/> with empty runs.
    /// </summary>
    private void PadStep(IReadOnlyList<SequenceInput> inputs, int rows, int padRows)
    {
        int u = inputs.Count - 1;
        var last = inputs[u];
        int n = last.Tokens.Length;
        int first = rows - n;
        int pos0 = _length[last.Slot];
        int axes = Math.Max(1, _posAxes);
        for (int i = 0; i < n; i++)
        {
            _rowBuf[(first + i) * 4 + 2] = n + padRows;
        }

        for (int i = 0; i < padRows; i++)
        {
            int row = rows + i;
            _tokBuf[row] = _tokBuf[rows - 1];
            if (_steering is not null)
            {
                _steeringBuf[row] = _steeringBuf[rows - 1];
            }

            if (_lookahead is not null)
            {
                _lookBuf[row] = 0;
            }

            _rowBuf[row * 4] = last.Slot;
            _rowBuf[row * 4 + 1] = pos0 + n + i;
            _rowBuf[row * 4 + 2] = n + padRows;
            _rowBuf[row * 4 + 3] = u;
            if (_positions is not null)
            {
                // The last row's positions advanced by one per pad row on the text axes (explicit positions included).
                for (int a = 0; a < axes; a++)
                {
                    int previous = _posBuf[(rows - 1) * axes + a];
                    _posBuf[row * axes + a] = a < _textPositionAxes ? previous + i + 1 : previous;
                }
            }
        }

        _runBuf[u * 4 + 2] = n + padRows;
        for (int r = inputs.Count; r < SlotCount; r++)
        {
            _runBuf[r * 4] = last.Slot;
            _runBuf[r * 4 + 1] = rows + padRows;
            _runBuf[r * 4 + 2] = 0;
            _runBuf[r * 4 + 3] = 0;
        }
    }

    /// <summary>Downloads <paramref name="rows"/> logits rows; large batches are read by several threads (memory-bandwidth bound).</summary>
    private void ReadLogits(int rows)
    {
        const long ParallelReadBytes = 4L << 20;
        long rowBytes = (long)VocabSize * sizeof(float);
        int parts = (int)Math.Min(Math.Min(rows, Environment.ProcessorCount / 2), rows * rowBytes / ParallelReadBytes + 1);
        if (parts <= 1)
        {
            _compiled.GetOutput<float>("logits", _logits.AsSpan(0, rows * VocabSize));
            return;
        }

        Parallel.For(0, parts, part =>
        {
            int first = rows * part / parts;
            int end = rows * (part + 1) / parts;
            var destination = MemoryMarshal.AsBytes(_logits.AsSpan(first * VocabSize, (end - first) * VocabSize));
            _compiled.GetOutput("logits", first * rowBytes, destination);
        });
    }

    /// <summary>
    /// Fills the sampling parameters input (one row per output row; rows sampled on the CPU are skipped). Returns whether any output
    /// row still needs its logits downloaded.
    /// </summary>
    private bool SetSamplingRows(IReadOnlyList<SequenceInput> inputs, IReadOnlyList<SamplingRow?> sampling, int rows, bool anyLogits, out bool anySampled)
    {
        anySampled = false;
        if (_samplingParams is null)
        {
            if (sampling.Any(s => s is not null))
            {
                throw new InvalidOperationException("This decoder was compiled without a device sampling head.");
            }

            return anyLogits;
        }

        bool needLogits = false;
        int r = 0;
        for (int u = 0; u < inputs.Count; u++)
        {
            int outputRows = inputs[u].OutputRows;
            var row = u < sampling.Count ? sampling[u] : null;
            for (int i = 0; i < outputRows; i++)
            {
                var dst = _paramBuf.AsSpan(r++ * SamplingRow.Width, SamplingRow.Width);
                if (row is { } sampled)
                {
                    // Row i of a verification input continues the sequence's random stream.
                    (sampled with { Counter = unchecked(sampled.Counter + (uint)i) }).WriteTo(dst);
                    anySampled = true;
                }
                else
                {
                    SamplingRow.WriteSkip(dst);
                    needLogits = true;
                }
            }
        }

        for (; r < rows; r++)
        {
            SamplingRow.WriteSkip(_paramBuf.AsSpan(r * SamplingRow.Width, SamplingRow.Width));
        }

        SetStepInput<int>(_samplingParams, _paramBuf.AsSpan(0, rows * SamplingRow.Width));
        return needLogits;
    }

    private void Check(int slot)
    {
        if ((uint)slot >= (uint)SlotCount)
        {
            throw new ArgumentOutOfRangeException(nameof(slot));
        }
    }

    /// <summary>
    /// Sets an input of the step being packed: of the main model, or in <see cref="StepContext"/> of the context pass (where it takes it).
    /// </summary>
    private void SetStepInput<T>(Value input, ReadOnlySpan<T> data)
        where T : unmanaged
    {
        if (!_contextStep)
        {
            _compiled.SetInput(input, data);
        }
        else if (_contextInputs.TryGetValue(input, out var mapped))
        {
            _context!.SetInput(mapped, data);
        }
    }

    /// <summary>Sets an input that persists across steps (the block tables) in the main model and the context pass.</summary>
    private void SetBothInputs(Value input, ReadOnlySpan<int> data)
    {
        _compiled.SetInput(input, data);
        if (_context is not null && _contextInputs.TryGetValue(input, out var mapped))
        {
            _context.SetInput(mapped, data);
        }
    }

    /// <summary>
    /// A step of a draft head's context pass (<see cref="Models.WellKnown.DraftContextGraph"/>, <see cref="ContextFeatureSize"/> &gt; 0): writes
    /// the drafter's cache rows of the inputs' positions from the target features <paramref name="features"/> ([rows, <see cref="ContextFeatureSize"/>],
    /// one row per token of the inputs, in input order) without running the drafter's layers over them, as a step of the main graph over the
    /// same rows as context rows (no logits) would leave the cache. The inputs' tokens are not read.
    /// </summary>
    /// <exception cref="InvalidOperationException">The decoder has no context pass.</exception>
    /// <exception cref="ArgumentException">An input asks for logits, or <paramref name="features"/> does not hold one row per token.</exception>
    internal void StepContext(IReadOnlyList<SequenceInput> inputs, ReadOnlySpan<float> features)
    {
        int rows = ContextRows(inputs);
        if (features.Length != (long)rows * ContextFeatureSize)
        {
            throw new ArgumentException($"The context step has {rows} rows; the features hold {features.Length} values.", nameof(features));
        }

        _context!.SetInput(_contextFeatures!, features);
        RunContext(inputs);
    }

    /// <summary>
    /// A step of the context pass as <see cref="StepContext(IReadOnlyList{SequenceInput}, ReadOnlySpan{float})"/>, with the target features copied
    /// on the device (#950) from the hidden states of <paramref name="source"/>'s last step: rows <paramref name="firstRow"/> on of its input
    /// <paramref name="sourceInput"/>, one per token of <paramref name="inputs"/> (<see cref="CompiledModel.TrySetInputFrom"/>).
    /// </summary>
    /// <returns>False when the features cannot be copied on the device (another device or provider, other widths); nothing ran then.</returns>
    /// <exception cref="InvalidOperationException">The decoder has no context pass.</exception>
    /// <exception cref="ArgumentException">An input asks for logits.</exception>
    internal bool TryStepContext(IReadOnlyList<SequenceInput> inputs, MultiSequenceDecoder source, int sourceInput, int firstRow)
    {
        int rows = ContextRows(inputs);
        if (!source.CaptureHiddenStates || source._hiddenSize != ContextFeatureSize || rows == 0
            || !_context!.TrySetInputFrom(_contextFeatures!, source._compiled, source._hiddenOutput, source.HiddenByteOffset(sourceInput, firstRow),
                (long)rows * ContextFeatureSize * sizeof(float)))
        {
            return false;
        }

        RunContext(inputs);
        return true;
    }

    /// <summary>Checks a context step's inputs (a context pass, no logits rows) and returns their rows.</summary>
    private int ContextRows(IReadOnlyList<SequenceInput> inputs)
    {
        if (_context is null)
        {
            throw new InvalidOperationException("The decoder has no context pass.");
        }

        int rows = 0;
        foreach (var input in inputs)
        {
            if (input.OutputRows > 0)
            {
                throw new ArgumentException("A context step has no logits rows.", nameof(inputs));
            }

            rows += input.Tokens.Length;
        }

        return rows;
    }

    /// <summary>Runs a context step whose features are set.</summary>
    private void RunContext(IReadOnlyList<SequenceInput> inputs)
    {
        _contextStep = true;
        try
        {
            Step(inputs);
        }
        finally
        {
            _contextStep = false;
        }
    }

    /// <summary>Releases the compiled model and its device memory.</summary>
    public void Dispose()
    {
        // The context pass borrows the main model's states: it goes first.
        _context?.Dispose();
        _compiled.Dispose();
    }
}
