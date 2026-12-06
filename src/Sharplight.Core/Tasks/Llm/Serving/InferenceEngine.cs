using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading.Channels;
using Sharplight.Graph;
using Sharplight.Llm.Serving.Speculative;
using Sharplight.Llm.Structured;
using Sharplight.Runtime;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Continuous-batching scheduler over an <see cref="IBatchDecoder"/>. A single scheduler thread owns the decoder; every step it
/// mixes the decode tokens of all running sequences with prompt chunks of newly admitted ones (decode first, then chunked
/// prefill, within a per-step token budget, so a long prompt never stalls the running streams), samples, streams text deltas
/// and frees finished slots. With a one-slot decoder requests simply run one after another; with a multi-slot decoder they are
/// batched together.
/// <para>
/// Decode micro-batches (<see cref="InferenceEngine(IReadOnlyList{IBatchDecoder}, ITokenizer, EngineOptions?)"/>): an engine over several
/// decoders of one model runs one such scheduler (lane) per decoder, so over a pipeline of stages several batches are in flight at once.
/// </para>
/// <para>
/// Optional per-request features: output constraints (<see cref="GenerationRequest.Constraint"/>, applied as a token mask
/// before sampling), minimum lengths, priorities with per-tenant fair queuing, and speculative decoding
/// (<see cref="EngineOptions.Speculator"/>) that verifies several draft tokens of a sequence in one forward pass.
/// </para>
/// <para>
/// Masked-diffusion models (a <see cref="DiffusionBatchDecoder"/>) are scheduled the same way, but a running request is a whole sequence
/// (prompt plus a span of <see cref="GenerationRequest.MaxTokens"/> mask tokens) that every step denoises once, together with the other
/// running sequences, on the schedule of <see cref="GenerationRequestBase.TextDiffusion"/>; the tokens are streamed as their blocks become final
/// (the whole span at once without blocks). The reveal rule picks the most likely tokens, so sampling settings, log-probabilities and
/// minimum lengths do not apply; output constraints are rejected.
/// </para>
/// <para>
/// Thread safety: all members may be called from any thread. The engine owns the decoder and disposes it. Idle slots keep their
/// context, so a later prompt that shares a prefix with it skips recomputing the shared part (<see cref="EngineOptions.PrefixCache"/>).
/// </para>
/// </summary>
/// <example>
/// <code>
/// using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions { ModelPath = path, Devices = [slot] }));
/// using var engine = new InferenceEngine(model.CreateBatchDecoder(slots: 4), model.Tokenizer);
/// var request = new GenerationRequest
/// {
///     PromptTokens = model.Tokenizer.Encode("Once upon a time", addSpecial: true, parseSpecial: false),
///     MaxTokens = 64,
///     Sampling = SamplingOptions.Greedy,
/// };
/// await foreach (var chunk in engine.GenerateAsync(request))
/// {
///     Console.Write(chunk.Text);
/// }
/// </code>
/// </example>
public sealed class InferenceEngine : IDisposable
{
    /// <summary>How a sequence ends after a token was emitted (null = it continues).</summary>
    private readonly record struct Ending(FinishReason Reason, string? StopSequence, bool Flush);

    /// <summary>Result of sampling one step's logits of a sequence (computed in parallel, applied on the scheduler thread).</summary>
    private struct Outcome
    {
        public int Accepted;
        public Ending? Ending;
        public string? Error;
        /// <summary>The error is the model's output itself (no usable logits): what was computed for the sequence is suspect.</summary>
        public bool Suspect;
    }

    /// <summary>
    /// Below this many sequences sampled on the CPU (<see cref="HostSampledInputs"/>), sampling runs on the scheduler thread alone. Tokens
    /// chosen on the device are only committed (microseconds per sequence), so their steps never fork: a <c>Parallel.For</c> waits for
    /// its slowest thread-pool worker, and on a host whose CPUs are busy with other processes a worker that is preempted or not yet
    /// scheduled holds the step (and the GPU) for a scheduler time slice, 3-6 ms (#1653).
    /// </summary>
    private const int ParallelSamplingThreshold = 4;

    private readonly IBatchDecoder _decoder;
    // Debug-only guard of the decoder's borrowed step views (logits, hidden states): valid until the next Step (#1512).
    private readonly StepViewGuard _stepViews = new();
    /// <summary>The scheduler lanes (this engine first); only the first lane's list holds the others.</summary>
    private readonly InferenceEngine[] _lanes;
    /// <summary>The engine the caller holds (the first lane): it numbers the requests of all lanes.</summary>
    private readonly InferenceEngine _root;
    /// <summary>Prompt tokens that pick a request's preferred lane (prompts sharing them share cached blocks there).</summary>
    private const int LaneAffinityTokens = 64;
    private readonly DiffusionBatchDecoder? _diffusion;
    private static readonly TextDiffusionOptions DefaultDiffusion = new();
    private readonly List<DiffusionSequence> _diffusionBatch = [];
    private readonly ITokenizer _tokenizer;
    private readonly EngineOptions _opt;
    private readonly EngineSlot[] _slots;
    private readonly RequestQueue _queue;
    private readonly List<EngineSequence> _active = [];
    private readonly object _gate = new();
    private readonly Thread _thread;
    private readonly HashSet<int> _eog;
    private readonly TaskCompletionSource _idle = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly int _budget;
    private readonly int _minBudget;
    private int _load;

    /// <summary>Whether the current step's budget took the smaller prompt chunks (<see cref="PromptRowsPerSequence"/>; for the trace).</summary>
    private bool _smallChunks;
    /// <summary>Whether <see cref="LatencyBound"/> cut the current step's budget (for the trace).</summary>
    private bool _latencyBound;
    /// <summary>Wave hold (<see cref="EngineOptions.MaxWaveHold"/>): when the current wave began (0: no wave).</summary>
    private long _waveStart;
    /// <summary>Wave hold: sequences held now.</summary>
    private int _waveHeld;
    /// <summary>The predicted milliseconds of the step <see cref="LatencyBound"/> cut (for the trace).</summary>
    private double _latencyPredictedMs;
    /// <summary>The target and the floor (rows) of the step <see cref="LatencyBound"/> cut (for the trace).</summary>
    private double _latencyTargetMs;
    private int _latencyFloor;
    /// <summary>Prompt rows a step bounded by <see cref="EngineOptions.MaxInterTokenLatency"/> may always carry beside its decode rows.</summary>
    private const int LatencyFloorPromptRows = 16;
    /// <summary>
    /// Share of a generation, as its divisor, within which the waiting prompt rows enter under <see cref="EngineOptions.MaxInterTokenLatency"/>
    /// (<see cref="LatencyBound"/>): a stream that prefills does not decode, so prompts that take longer cost throughput.
    /// </summary>
    private const int LatencyPromptPaceDivisor = 16;
    /// <summary>Weight of the previous sums per finished request in <see cref="_paceGenerated"/> / <see cref="_paceRequests"/>.</summary>
    private const double PaceDecay = 0.95;
    /// <summary>Decayed sums of the tokens generated by finished requests and of their count (the load's tokens per generation).</summary>
    private double _paceGenerated, _paceRequests;
    private long _loadTimestamp;
    /// <summary>A step this long after the previous one sees the load of its own sequences only (see <see cref="StepTokens"/>).</summary>
    private static readonly TimeSpan LoadHoldTime = TimeSpan.FromSeconds(1);
    private readonly StepProfiler? _profiler = StepProfiler.Create();
    /// <summary>
    /// Whether committed tokens are decoded and streamed while the next step runs on the device (an asynchronous decoder, see
    /// <see cref="FlushEmits()"/>), instead of before it is scheduled.
    /// </summary>
    private readonly bool _deferEmits;
    /// <summary>Sequences with deferred tokens (<see cref="EngineSequence.PendingEmits"/>).</summary>
    private readonly List<EngineSequence> _emitPending = [];
    private readonly int _prefillChunk;
    /// <summary>Fewest rows of a prompt chunk (<see cref="IBatchDecoder.MinPromptRunRows"/>; 0: any), see <see cref="WholeRunChunk"/>.</summary>
    private readonly int _minPromptRun;
    private long _nextId, _tick;
    private int _rr, _transit;
    private bool _stop, _draining;
    /// <summary>
    /// Set by <see cref="CancelAll"/>: the scheduler cancels every running sequence at its next <see cref="Reap"/>, including one that
    /// <see cref="Admit"/> had taken from the queue but not yet made active when CancelAll ran (#692).
    /// </summary>
    private volatile bool _cancelAll;
    private int _disposed;
    /// <summary>Error of a failed slot reset outside <see cref="FailAll"/>: the device failed, so every running request does.</summary>
    private Exception? _resetFailure;
    /// <summary>The device loss a step reported: the lane serves nothing any more (<see cref="DeviceLost"/>).</summary>
    private volatile DeviceLostException? _deviceLost;
    private bool _admissionPaused;   // tests: queued requests wait until ResumeAdmission (running ones keep stepping)
    private volatile int _kvTokens, _kvActiveTokens, _kvBlocksCached;
    private long _kvBlocksEvicted;

    // Prefix caching by block content (paged decoders): the block hashes a prefilling sequence will compute (others with the same
    // blocks wait for them instead of computing them twice) and, for models with recurrent state, the block boundaries whose state
    // should be snapshotted (shared prefixes seen at admission and the ends of prompts).
    private readonly Dictionary<UInt128, EngineSequence> _computing = [];
    private readonly HashSet<UInt128> _wantSnapshot = [];     // ends of prefixes shared with other contexts
    private readonly HashSet<UInt128> _wantPromptEnd = [];    // ends of prompts (a conversation's next turn)
    private readonly HashSet<UInt128> _wantBranch = [];       // inner boundaries of long prompts (a later prompt branching inside them)
    private readonly HashSet<UInt128> _takeSnapshot = [];     // boundaries a prompt's chunk was cut at to keep the state there
    // Prompt-end snapshots taken and later restored (how often a prompt is continued by a later one), counted apart for prompts that
    // continued an earlier prompt themselves (index 1: a conversation's later turns) and others (index 0); the keys not restored yet
    // with the class of the prompt that left them.
    private readonly Dictionary<UInt128, int> _promptEndKeys = [];
    private readonly long[] _promptEndSaved = new long[2], _promptEndRestored = new long[2];
    // Branch snapshots (inner boundaries of long prompts, #1266) paid for and later restored, and the keys not restored yet. Paid for
    // counts every one a prompt chunk was planned around (#1284: cut there, or the state kept inside the step), stored or not: with
    // the snapshot rows full of wanted snapshots a speculative one gets no row, and counting only the stored ones left the learnt rate
    // at its prior, so every prompt of a serving run without shared prefixes took one more pass for nothing (TTFT p50 2x).
    private readonly HashSet<UInt128> _branchKeys = [];
    private readonly HashSet<UInt128> _branchPlanned = [];   // boundaries counted in _branchSaved when planned, not stored yet
    private long _branchSaved, _branchRestored;
    // What steps and state copies cost, learnt from the steps run (prices the prefix cache's waits, recomputations and snapshots).
    private readonly StepCostModel _cost;
    private readonly TileStepCost? _tiles;
    /// <summary>Step prices by decode and prompt rows for <see cref="LatencyBound"/> (#1555).</summary>
    private readonly PromptRowCost _rowCost;
    /// <summary>Whether latency-bounded steps are sized on token-tile edges (<see cref="EngineOptions.TileEdgeSteps"/>, #1777).</summary>
    private readonly bool _tileEdges;
    /// <summary>Whether padding a step to a shape bucket pays (<see cref="EngineOptions.PricedStepShapes"/>), or null.</summary>
    private readonly StepShapePrice? _shapePrice;
    /// <summary>The admission policy at KV saturation (<see cref="EngineOptions.KvAdmission"/>, or the process override).</summary>
    private readonly KvAdmissionPolicy _kvAdmission;
    /// <summary>Prompt rows the current step held back for a later one (<see cref="HoldRowsPastTile"/>; scheduler trace).</summary>
    private int _heldRows;

    // Image and audio prompts: encoder outputs by content hash, and the contents the next encode stage runs (scratch).
    private readonly MediaEmbeddingCache _mediaCache;
    private readonly List<(EngineSequence Sequence, int Index)> _mediaPending = [];

    // Scratch of the scheduler thread, reused every step.
    private readonly List<SequenceInput> _inputs = [];
    private readonly List<EngineSequence> _stepSeqs = [];
    private readonly List<int> _stepBaseLength = [];
    private readonly List<bool> _stepReplay = [];
    private Outcome[] _outcomes = [];

    // Device sampling (null when the decoder cannot sample on the device): per-input rows of the current step and the tokens /
    // log-probabilities the device chose for them.
    private readonly IDeviceSamplingDecoder? _deviceSampler;
    private SamplingRow?[] _deviceRows = [];
    private int[] _sampledTokens = [];
    // Per input of the step: index of its first logits row in _sampledTokens / _sampledLogprobs.
    private int[] _deviceRowOffset = [];
    private float[] _sampledLogprobs = [];

    // Speculative decoding (null when off or unsupported by the decoder).
    private readonly ISpeculator? _speculator;
    private readonly List<SpeculationRequest> _specBatch = [];
    private int[] _observeTokens = new int[64];
    /// <summary>Whether the last step turned on hidden-state capture for a <see cref="GenerationRequest.HiddenStates"/> sink (turned off again when none is left).</summary>
    private bool _sinkCapture;
    private readonly SpeculationRequest[] _specRequests;
    private readonly ContextView[] _specViews;

    /// <summary>The live counters (shared by all lanes); callers outside the engine read <see cref="GetMetrics"/>.</summary>
    internal EngineMetrics Metrics { get; }
    /// <summary>How long preparing the decode steps took when the engine started (<see cref="EngineOptions.PrepareDecodeSteps"/>; summed over the lanes).</summary>
    public TimeSpan PrepareTime { get; private set; }
    /// <summary>The tokenizer of the served model, for encoding prompts.</summary>
    public ITokenizer Tokenizer => _tokenizer;
    /// <summary>The model's Jinja chat template (<see cref="LlmModel.ChatTemplate"/>) for a <see cref="Chat.ModelService"/> over this engine, or null.</summary>
    internal string? ChatTemplate { get; init; }
    /// <summary>The model's recommended sampling (<see cref="LlmModel.RecommendedSampling"/>) for a <see cref="Chat.ModelService"/> over this engine, or null.</summary>
    internal SamplingDefaults? RecommendedSampling { get; init; }
    /// <summary>Image prompts of an engine whose decoders take media rows (owned: disposed with the engine), or null.</summary>
    internal ImagePrompts? Images { get; init; }
    /// <summary>Audio prompts of an engine whose decoders take media rows (owned: disposed with the engine), or null.</summary>
    internal AudioPrompts? Audio { get; init; }
    /// <summary>Number of sequences that can run at the same time (over all lanes).</summary>
    public int SlotCount => _lanes.Sum(l => l._decoder.SlotCount);
    /// <summary>
    /// Scheduler lanes: one per decoder given to the engine, each with its own scheduler thread stepping its own sequences as soon as its
    /// previous step returned (decode micro-batches in flight over a pipeline; see the constructor taking several decoders). 1 for an
    /// engine over one decoder.
    /// </summary>
    public int LaneCount => _lanes.Length;

    /// <summary>
    /// The device loss a step of the engine (any lane) reported, or null while its device works. Once set, the requests that were running
    /// or waiting have ended with it (<see cref="GenerationChunk.Failure"/>), <see cref="Submit"/> throws it, and the engine serves nothing
    /// any more: the host disposes the model, reopens the device (<see cref="DevicePool.Retire"/>) and loads again.
    /// </summary>
    public DeviceLostException? DeviceLost => _lanes.Select(lane => lane._deviceLost).FirstOrDefault(lost => lost is not null);
    /// <summary>Context length of one sequence: prompt plus generated tokens (at most the whole paged KV cache; the shortest lane's).</summary>
    public int ContextLength => _lanes.Length == 1 ? OwnContextLength : _lanes.Min(l => l.OwnContextLength);
    private int OwnContextLength => _decoder.KvBlockSize > 0 ? (int)Math.Min(_decoder.ContextLength, (long)_decoder.KvBlocksTotal * _decoder.KvBlockSize) : _decoder.ContextLength;
    private bool Paged => _decoder.KvBlockSize > 0;
    /// <summary>Prefix caching by block content: a paged decoder that publishes and attaches blocks, and the prefix cache enabled.</summary>
    private bool CachesBlocks => _opt.PrefixCache && _decoder.CachesKvBlocks;
    /// <summary>Prefix caching of a model with recurrent state (blocks attach together with state snapshots).</summary>
    private bool SnapshotsState => CachesBlocks && _decoder.KvStateSnapshots > 0;
    /// <summary>Prefix caching over window-sized caches: prompt ends and shared prefixes keep their window blocks cached longest (#714).</summary>
    private bool KeepsWindows => CachesBlocks && _decoder.KvWindowSlotBlocks > 0;

    /// <summary>
    /// Paged KV cache: generated tokens per sequence that admission keeps room for, so that newly admitted sequences do not
    /// immediately preempt each other as they grow (more is idle capacity, less means more preemptions). At most a quarter
    /// of a slot's share of the pool, so that a small pool still runs several sequences.
    /// </summary>
    private const int KvGrowthReserve = 64;
    /// <summary>Vocabulary size of the served model (length of a logits row; the domain of token masks).</summary>
    public int VocabSize => _decoder.VocabSize;
    /// <summary>True once <see cref="DrainAsync"/> or <see cref="Dispose"/> began: new requests are rejected.</summary>
    public bool IsDraining => _draining;
    /// <summary>True when speculative decoding is active (a speculator was configured and the decoder can roll back rows).</summary>
    public bool Speculates => _speculator is not null;

    /// <summary>Starts the scheduler thread. The engine takes ownership of <paramref name="decoder"/> and of <see cref="EngineOptions.Speculator"/>.</summary>
    /// <param name="decoder">The model execution; obtain it from <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>.</param>
    /// <param name="tokenizer">Tokenizer of the same model (end-of-generation tokens, detokenization).</param>
    /// <param name="options">Scheduler settings; defaults when null.</param>
    internal InferenceEngine(IBatchDecoder decoder, ITokenizer tokenizer, EngineOptions? options = null)
        : this(decoder, tokenizer, options, null, null)
    {
    }

    /// <summary>
    /// Starts one scheduler lane per decoder (decode micro-batches): each lane is a scheduler of its own (thread, slots, queue, prefix
    /// cache) over its decoder, and every lane steps as soon as its previous step returned. Over a pipeline of stages (remote segment
    /// workers, docs/multinode.md) one lane's step then runs on one stage while another's runs on the next, so the stages stay busy instead
    /// of waiting for one batch to pass through all of them. Requests go to a lane by prompt prefix (a conversation's turns, and prompts
    /// sharing their first tokens, find their cached blocks) unless that lane holds clearly more sequences than the least loaded one.
    /// The metrics, <see cref="SlotCount"/> and shutdown cover all lanes. In one process on one device, lanes only add memory: use them
    /// for pipelines. The engine takes ownership of the decoders.
    /// </summary>
    /// <param name="decoders">One decoder per lane, of the same model (e.g. several <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> of one model).</param>
    /// <param name="tokenizer">Tokenizer of the model.</param>
    /// <param name="options">Scheduler settings of every lane (<see cref="EngineOptions.MaxQueue"/> applies per lane); defaults when null.</param>
    /// <exception cref="ArgumentException">No decoder, or a speculator with more than one decoder (lanes do not speculate).</exception>
    internal InferenceEngine(IReadOnlyList<IBatchDecoder> decoders, ITokenizer tokenizer, EngineOptions? options = null)
        : this(First(decoders, options), tokenizer, options, null, null)
    {
        if (decoders.Count == 1)
        {
            return;
        }

        var lanes = new InferenceEngine[decoders.Count];
        lanes[0] = this;
        try
        {
            for (int i = 1; i < decoders.Count; i++)
            {
                lanes[i] = new InferenceEngine(decoders[i], tokenizer, _opt, Metrics, this);
                PrepareTime += lanes[i].PrepareTime;
            }
        }
        catch
        {
            for (int i = 1; i < decoders.Count; i++)
            {
                if (lanes[i] is { } lane)
                {
                    lane.Dispose();
                }
                else
                {
                    decoders[i].Dispose();
                }
            }

            Dispose();
            throw;
        }

        _lanes = lanes;
    }

    /// <summary>The first lane's decoder, after checking the lane arguments.</summary>
    private static IBatchDecoder First(IReadOnlyList<IBatchDecoder> decoders, EngineOptions? options)
    {
        if (decoders.Count == 0)
        {
            throw new ArgumentException("An engine needs at least one decoder.", nameof(decoders));
        }

        if (decoders.Count > 1 && options?.Speculator is not null)
        {
            throw new ArgumentException("Speculative decoding is not supported with several scheduler lanes.", nameof(options));
        }

        return decoders[0];
    }

    private InferenceEngine(IBatchDecoder decoder, ITokenizer tokenizer, EngineOptions? options, EngineMetrics? metrics, InferenceEngine? root)
    {
        Metrics = metrics ?? new();
        _root = root ?? this;
        _lanes = [this];
        _decoder = decoder;
        _diffusion = decoder as DiffusionBatchDecoder;
        _deviceSampler = decoder is IDeviceSamplingDecoder { SamplesOnDevice: true } d ? d : null;
        _tokenizer = tokenizer;
        _opt = options ?? new();
        _slots = [.. Enumerable.Range(0, decoder.SlotCount).Select(i => new EngineSlot(i))];
        _queue = new RequestQueue(_opt.FairShareHalfLife);
        _eog = [.. tokenizer.EndOfGenerationIds];
        _budget = Math.Max(1, _opt.MaxBatchTokens > 0 ? Math.Min(_opt.MaxBatchTokens, decoder.MaxBatchTokens) : decoder.MaxBatchTokens);
        _minBudget = _opt.MinBatchTokens > 0 ? Math.Min(_opt.MinBatchTokens, _budget) : _budget;
        _prefillChunk = _opt.PrefillChunk > 0 ? _opt.PrefillChunk : _budget;
        // Two runs' worth of rows per step and chunk let every prompt split into runs of at least that many rows (WholeRunChunk); below
        // that the rule could stall a prompt, so the engine chunks as usual.
        int minRun = decoder.MinPromptRunRows;
        _minPromptRun = minRun > 1 && _prefillChunk >= 2 * minRun && _budget >= 2 * minRun ? minRun : 0;
        _cost = _opt.StepCost ?? new StepCostModel();
        _kvAdmission = DiagnosticSwitches.KvAdmission ?? _opt.KvAdmission;
        _tileEdges = (DiagnosticSwitches.TileEdgeSteps ?? _opt.TileEdgeSteps) && _opt.BatchTokensGranule > 1;
        _rowCost = new PromptRowCost(_tileEdges ? _opt.BatchTokensGranule : 0);
        _tiles = (DiagnosticSwitches.TileAwarePrompts ?? _opt.TileAwarePrompts) && _opt.BatchTokensGranule > 1 ? new TileStepCost(_opt.BatchTokensGranule) : null;
        _mediaCache = new MediaEmbeddingCache(Math.Max(0, _opt.MediaCacheBytes));
        _specRequests = new SpeculationRequest[decoder.SlotCount];
        _specViews = new ContextView[decoder.SlotCount];
        if (_opt.Speculator is { } spec)
        {
            if (decoder.MaxSpeculativeRows > 1 && decoder.MaxLogitsRows > 1 && (!spec.UsesHiddenStates || decoder.HiddenSize > 0))
            {
                _speculator = spec;
                for (int i = 0; i < _specRequests.Length; i++)
                {
                    _specViews[i] = new ContextView();
                    _specRequests[i] = new SpeculationRequest { Slot = i, Draft = new int[spec.MaxDraftTokens] };
                }
            }
            else
            {
                // Without rollback of rejected drafts (recurrent state compiled without rollback rows) or spare logits rows nothing
                // can be verified; a draft head needs the decoder's hidden states.
                spec.Dispose();
            }
        }

        if (_opt.PrepareDecodeSteps && decoder.BatchesSequences && _diffusion is null)
        {
            long t0 = Stopwatch.GetTimestamp();
            int shapes = decoder.PrepareDecodeSteps(_deviceSampler is not null);
            PrepareTime = Stopwatch.GetElapsedTime(t0);
            if (DiagnosticSwitches.SchedulerTrace)
            {
                Console.Error.WriteLine($"[sched] prepared {shapes} decode step shapes in {PrepareTime.TotalMilliseconds:F0} ms");
            }
        }

        if (decoder is MultiSequenceDecoder multi)
        {
            // Shape buckets save only the recording of new step shapes: none on a device that records nothing, and with prices only
            // where the pad rows cost less than such a recording (#651).
            multi.PadsStepShapes = (DiagnosticSwitches.StepShapeBuckets ?? _opt.StepShapeBuckets) && multi.RecordsStepShapes;
            if (multi.PadsStepShapes && (DiagnosticSwitches.PricedStepShapes ?? _opt.PricedStepShapes))
            {
                _shapePrice = new StepShapePrice();
                multi.ShapePrice = _shapePrice;
            }
        }

        if (decoder is MultiSequenceDecoder { RunsAsynchronously: true } asynchronous && DiagnosticSwitches.DeferEmits)
        {
            _deferEmits = true;
            asynchronous.WhileRunning = FlushEmits;
        }

        _thread = new Thread(Run) { Name = "sharplight-scheduler", IsBackground = true };
        _thread.Start();
    }

    /// <summary>
    /// Tests: holds submitted requests in the queue (running sequences keep stepping) until <see cref="ResumeAdmission"/>, so that requests
    /// submitted one after another are admitted in one pass, as if they had arrived together.
    /// </summary>
    internal void PauseAdmission()
    {
        if (_lanes.Length > 1)
        {
            foreach (var lane in _lanes.Skip(1))
            {
                lane.PauseAdmission();
            }
        }

        lock (_gate)
        {
            _admissionPaused = true;
        }
    }

    /// <summary>Tests: admits the requests queued since <see cref="PauseAdmission"/> (in one admission pass).</summary>
    internal void ResumeAdmission()
    {
        if (_lanes.Length > 1)
        {
            foreach (var lane in _lanes.Skip(1))
            {
                lane.ResumeAdmission();
            }
        }

        lock (_gate)
        {
            _admissionPaused = false;
            Monitor.PulseAll(_gate);
        }
    }

    /// <summary>A consistent snapshot of queue depth, slot usage, token counters and latency histograms.</summary>
    public EngineMetricsSnapshot GetMetrics()
    {
        int q = 0, a = 0, slots = 0;
        long capacity = 0, kv = 0, kvActive = 0, cached = 0, evicted = 0;
        foreach (var lane in _lanes)
        {
            lock (lane._gate)
            {
                q += lane._queue.Count;
                a += lane._active.Count;
            }

            slots += lane._slots.Length;
            capacity += lane.Paged ? (long)lane._decoder.KvBlocksTotal * lane._decoder.KvBlockSize : (long)lane._slots.Length * lane._decoder.ContextLength;
            kv += lane._kvTokens;
            kvActive += lane._kvActiveTokens;
            cached += lane._kvBlocksCached;
            evicted += Interlocked.Read(ref lane._kvBlocksEvicted);
        }

        return Metrics.Snapshot(q, a, slots) with
        {
            KvCapacityTokens = capacity, KvTokens = kv, KvActiveTokens = kvActive,
            KvBlocksCached = (int)Math.Min(int.MaxValue, cached), KvBlocksEvicted = evicted,
        };
    }

    /// <summary>
    /// The lane a request runs on: the one its first prompt tokens and cache namespace hash to (where its prefix is likely cached) while that
    /// lane has a free slot and holds at most a quarter of its slots more sequences (running and queued) than the least loaded lane; else the
    /// least loaded lane.
    /// </summary>
    private InferenceEngine Route(GenerationRequest request)
    {
        var hash = new HashCode();
        hash.Add(request.CachePartition);
        hash.Add(request.CacheSalt);
        foreach (int t in request.PromptTokens.Span.Slice(0, Math.Min(request.PromptTokens.Length, LaneAffinityTokens)))
        {
            hash.Add(t);
        }

        var preferred = _lanes[(int)((uint)hash.ToHashCode() % (uint)_lanes.Length)];
        int preferredLoad = preferred.Load();
        // The least loaded lane by sequences beyond its slots (lanes may differ by a slot).
        var least = preferred;
        int leastLoad = preferredLoad;
        foreach (var lane in _lanes)
        {
            int load = lane.Load();
            if (load - lane._slots.Length < leastLoad - least._slots.Length)
            {
                least = lane;
                leastLoad = load;
            }
        }

        // Affinity only while the preferred lane has a free slot: a request queued behind a full lane would wait for a whole sequence while
        // another lane has room.
        int slack = Math.Max(1, preferred._slots.Length / 4);
        return preferredLoad < preferred._slots.Length && preferredLoad - leastLoad <= slack ? preferred : least;
    }

    /// <summary>Sequences this lane holds: queued, being admitted and running.</summary>
    private int Load()
    {
        lock (_gate)
        {
            return _queue.Count + _active.Count + _transit;
        }
    }

    // ---- submission -------------------------------------------------------------------------------------------------

    /// <summary>Queues a request and returns immediately; read the output through the returned handle.</summary>
    /// <param name="request">The prompt tokens and generation settings.</param>
    /// <param name="cancellationToken">Cancels the request (it then finishes with <see cref="FinishReason.Cancelled"/>).</param>
    /// <exception cref="PromptTooLongException">The prompt leaves no room for at least one generated token.</exception>
    /// <exception cref="QueueFullException"><see cref="EngineOptions.MaxQueue"/> requests are already waiting.</exception>
    /// <exception cref="EngineStoppedException">The engine is draining or disposed.</exception>
    /// <exception cref="DeviceLostException">The engine's device was lost (<see cref="DeviceLost"/>).</exception>
    /// <exception cref="EngineException">The prompt is empty or contains ids outside the vocabulary (code <c>invalid_request</c>).</exception>
    public GenerationHandle Submit(GenerationRequest request, CancellationToken cancellationToken = default)
        => _lanes.Length == 1 ? SubmitToLane(request, cancellationToken) : Route(request).SubmitToLane(request, cancellationToken);

    private GenerationHandle SubmitToLane(GenerationRequest request, CancellationToken cancellationToken)
    {
        int n = request.PromptTokens.Length;
        if (n == 0)
        {
            Metrics.Rejected();
            throw new EngineException("The prompt is empty.", "invalid_request");
        }
        int vocabulary = Math.Min(_decoder.VocabSize, _decoder.EmbeddingRows);
        foreach (var t in request.PromptTokens.Span)
        {
            if ((uint)t >= (uint)vocabulary)
            {
                Metrics.Rejected();
                throw new EngineException($"Token id {t} is outside the vocabulary of {vocabulary} tokens.", "invalid_request");
            }
        }

        if (n >= OwnContextLength)
        {
            Metrics.Rejected();
            throw new PromptTooLongException(n, OwnContextLength - 1);
        }

        if (request.HiddenStates is not null && (_decoder.HiddenSize == 0 || _diffusion is not null))
        {
            Metrics.Rejected();
            throw new EngineException("This model's decoder does not expose hidden states, which the request needs (a spoken answer in the model's own voice).", "invalid_request");
        }

        float? steering = SteeringScale(request);
        if (steering is { } scale && BitConverter.SingleToInt32Bits(scale) != BitConverter.SingleToInt32Bits(_decoder.ReasoningEfforts!.DefaultScale))
        {
            // The KV of steered layers depends on the factor: only requests with the same factor share cached prefixes.
            request = request with { CacheSalt = $"{request.CacheSalt}\0steering:{BitConverter.SingleToInt32Bits(scale):x8}" };
        }

        var layout = MediaLayout(request);
        int room = OwnContextLength - n;
        int maxTokens = request.MaxTokens > 0 ? Math.Min(request.MaxTokens, room) : room;
        if (_diffusion is not null)
        {
            maxTokens = DiffusionSpan(request, maxTokens);
        }

        var ch = Channel.CreateUnbounded<GenerationChunk>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = false });
        long now = Stopwatch.GetTimestamp();
        EngineSequence? seq = null;
        var handle = new GenerationHandle(Interlocked.Increment(ref _root._nextId), ch, () => RequestCancel(seq!));
        seq = new EngineSequence(handle.Id, request, ch.Writer, maxTokens, now, layout) { SteeringScale = steering };
        seq.Content = WithAttentionForm(seq.Content, seq.Prompt.Length);
        if ((request.Timeout ?? _opt.DefaultTimeout) is { } to)
        {
            seq.DeadlineTicks = now + (long)(to.TotalSeconds * Stopwatch.Frequency);
        }

        if ((request.QueueTimeout ?? _opt.DefaultQueueTimeout) is { } qt)
        {
            seq.QueueDeadlineTicks = now + (long)(qt.TotalSeconds * Stopwatch.Frequency);
        }

        lock (_gate)
        {
            if (_stop || _draining)
            {
                Metrics.Rejected();
                throw new EngineStoppedException();
            }
            if (_deviceLost is { } lost)
            {
                Metrics.Rejected();
                throw lost.Again();
            }
            if (_queue.Count >= _opt.MaxQueue)
            {
                Metrics.Rejected();
                throw new QueueFullException(_opt.MaxQueue);
            }
            _queue.Add(seq);
            Metrics.Submitted();
            Monitor.PulseAll(_gate);
        }
        if (cancellationToken.CanBeCanceled)
        {
            seq.Registration = cancellationToken.Register(() => RequestCancel(seq));
        }

        return handle;
    }

    /// <summary>The steering factor of the request's reasoning effort; null for a decoder that does not steer.</summary>
    /// <exception cref="EngineException">The model does not know the effort (code <c>invalid_request</c>).</exception>
    private float? SteeringScale(GenerationRequest request)
    {
        if (_decoder.ReasoningEfforts is not { } efforts)
        {
            return null;
        }

        if (!efforts.TryGetScale(request.ReasoningEffort, out float scale))
        {
            Metrics.Rejected();
            throw new EngineException($"Unknown reasoning effort '{request.ReasoningEffort}'; this model takes {string.Join(", ", efforts.Names)}.", "invalid_request");
        }

        return scale;
    }

    /// <summary>
    /// The layout of a request with media rows, prompt positions or media weights (validated against the decoder), or null for a plain
    /// token prompt.
    /// </summary>
    /// <exception cref="EngineException">The request's media or positions do not fit the prompt or the decoder (code <c>invalid_request</c>).</exception>
    private PromptLayout? MediaLayout(GenerationRequest request)
    {
        if (request.PromptMedia.Count == 0 && request.PromptPositions.IsEmpty && request.PromptMediaWeights.IsEmpty && request.PromptLookahead.IsEmpty)
        {
            return null;
        }

        int n = request.PromptTokens.Length;
        string? error = null;
        int end = 0;
        foreach (var m in request.PromptMedia.OrderBy(m => m.Start))
        {
            if (m.Content is null || m.Start < end || m.End > n)
            {
                error = "Prompt media must lie inside the prompt without overlapping.";
                break;
            }

            if (m.Content.Encoder.EmbeddingWidth != _decoder.EmbeddingWidth)
            {
                error = _decoder.EmbeddingWidth == 0
                    ? "This model is served without image or audio input."
                    : $"Media rows of width {m.Content.Encoder.EmbeddingWidth} do not fit the model's embedding rows of width {_decoder.EmbeddingWidth}.";
                break;
            }

            end = m.End;
        }

        if (error is null && request.PromptPositions is { IsEmpty: false } positions && positions.Length != n * _decoder.PositionAxes)
        {
            error = $"The prompt positions hold {positions.Length} values; the model takes {_decoder.PositionAxes} per prompt token ({n * _decoder.PositionAxes}).";
        }

        if (error is null && request.PromptMediaWeights is { IsEmpty: false } weights && weights.Length != n)
        {
            error = $"The prompt media weights hold {weights.Length} flags for {n} prompt tokens.";
        }

        if (error is null && request.PromptLookahead is { IsEmpty: false } lookahead && lookahead.Length != n)
        {
            error = $"The prompt lookahead holds {lookahead.Length} entries for {n} prompt tokens.";
        }

        if (error is not null)
        {
            Metrics.Rejected();
            throw new EngineException(error, "invalid_request");
        }

        var layout = new PromptLayout(request, _decoder.PositionAxes, _decoder.TextPositionAxes);
        if (!request.PromptLookahead.IsEmpty && _decoder.BidirectionalMediaRows && layout.BidirectionalSpans.FirstOrDefault(b => b.End - b.Start > _budget) is { End: > 0 } big)
        {
            // Every row of a block needs the K/V of all its rows in every layer: the whole block goes into one step.
            Metrics.Rejected();
            throw new EngineException(
                $"The prompt's bidirectional block of {big.End - big.Start} rows does not fit a step of {_budget} rows; load the model with a larger MaxBatchTokens.",
                "invalid_request");
        }

        return layout;
    }

    /// <summary>
    /// The span a diffusion request generates: <paramref name="maxTokens"/> (already capped by the context), rounded down to whole blocks.
    /// </summary>
    /// <exception cref="EngineException">The request has an output constraint or its schedule does not fit the span (code <c>invalid_request</c>).</exception>
    private int DiffusionSpan(GenerationRequest request, int maxTokens)
    {
        var d = request.TextDiffusion ?? DefaultDiffusion;
        int span = d.BlockLength > 0 ? maxTokens / d.BlockLength * d.BlockLength : maxTokens;
        string? error = request.Constraint is not null
            ? "Output constraints are not supported for masked-diffusion models."
            : !DiffusionSequence.FitsSchedule(span, d)
                ? $"The diffusion schedule (steps {d.Steps}, block length {d.BlockLength}) does not fit a span of {span} tokens: the span must be a "
                    + "multiple of the block length and the steps a multiple of the block count."
                : null;
        if (error is not null)
        {
            Metrics.Rejected();
            throw new EngineException(error, "invalid_request");
        }

        return span;
    }

    /// <summary>Submits a request and streams its chunks (admission errors are thrown on the first MoveNext).</summary>
    public async IAsyncEnumerable<GenerationChunk> GenerateStreamingAsync(GenerationRequest request, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var h = Submit(request, cancellationToken);
        await foreach (var c in h.ReadAllAsync(cancellationToken).ConfigureAwait(false))
        {
            yield return c;
        }
    }

    /// <summary>
    /// Cancels a request: a waiting one is finished right away; a running one at the end of the step in flight, which frees its
    /// slot for the next admission.
    /// </summary>
    private void RequestCancel(EngineSequence seq)
    {
        seq.CancelRequested = true;
        bool queued;
        lock (_gate)
        {
            queued = _queue.Remove(seq);
            if (!queued)
            {
                Monitor.PulseAll(_gate);
            }
        }

        if (queued)
        {
            Finalize(seq, FinishReason.Cancelled, null, null);
        }
    }

    // ---- shutdown ---------------------------------------------------------------------------------------------------

    /// <summary>
    /// Stops admitting requests and waits until queued and running ones finished. Returns false when <paramref name="timeout"/>
    /// elapsed first (the remaining requests are then cancelled). Call <see cref="Dispose"/> afterwards.
    /// </summary>
    /// <param name="timeout">How long to wait for running requests.</param>
    /// <param name="cancellationToken">Stops waiting; admission stays closed.</param>
    /// <returns>True when every request finished in time.</returns>
    public async Task<bool> DrainAsync(TimeSpan timeout, CancellationToken cancellationToken = default)
    {
        if (_lanes.Length > 1)
        {
            var drained = await Task.WhenAll(_lanes.Select(l => l.DrainLaneAsync(timeout, cancellationToken))).ConfigureAwait(false);
            return drained.All(d => d);
        }

        return await DrainLaneAsync(timeout, cancellationToken).ConfigureAwait(false);
    }

    private async Task<bool> DrainLaneAsync(TimeSpan timeout, CancellationToken cancellationToken)
    {
        lock (_gate)
        {
            _draining = true;
            if (_queue.Count == 0 && _active.Count == 0 && _transit == 0)
            {
                return true;
            }

            Monitor.PulseAll(_gate);
        }
        var done = await Task.WhenAny(_idle.Task, Task.Delay(timeout, cancellationToken)).ConfigureAwait(false) == _idle.Task;
        cancellationToken.ThrowIfCancellationRequested();
        if (!done)
        {
            CancelAll();
        }

        return done;
    }

    private void CancelAll()
    {
        List<EngineSequence> queued;
        lock (_gate)
        {
            queued = [.. _queue.Items];
            _queue.Clear();
            // The running sequences are cancelled by the scheduler thread itself (Reap): _active is its list, and a sequence that Admit
            // is assigning a slot right now is in neither list here, so marking _active from this thread could miss it (#692).
            _cancelAll = true;
            Monitor.PulseAll(_gate);
        }
        foreach (var s in queued)
        {
            Finalize(s, FinishReason.Cancelled, null, null);
        }
    }

    /// <summary>
    /// Cancels all requests, stops the scheduler threads and disposes the decoders (and the speculator). Only the first call does this; later
    /// ones (also concurrent ones) return at once, so the owner must not dispose from two threads when it needs to know the memory is freed.
    /// </summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        lock (_gate)
        {
            _draining = true;
        }

        CancelAll();
        lock (_gate)
        {
            _stop = true;
            Monitor.PulseAll(_gate);
        }
        if (Thread.CurrentThread != _thread)
        {
            _thread.Join();
        }

        _speculator?.Dispose();
        _decoder.Dispose();
        _profiler?.Dispose();
        Images?.Dispose();
        Audio?.Dispose();
        if (_lanes.Length > 1)
        {
            foreach (var lane in _lanes.Skip(1))
            {
                lane.Dispose();
            }
        }
    }

    // ---- scheduler --------------------------------------------------------------------------------------------------

    private void Run()
    {
        while (true)
        {
            lock (_gate)
            {
                while ((_queue.Count == 0 || _admissionPaused) && _active.Count == 0 && !_stop)
                {
                    if (_draining)
                    {
                        _idle.TrySetResult();
                    }

                    Monitor.Wait(_gate);
                }
                if (_stop && _active.Count == 0)
                {
                    break;
                }
            }
            try
            {
                long admitStart = Stopwatch.GetTimestamp();
                Reap();
                if (!Volatile.Read(ref _admissionPaused))
                {
                    Admit();
                }

                if (_profiler is not null)
                {
                    _profiler.AdmitMs += Stopwatch.GetElapsedTime(admitStart).TotalMilliseconds;
                }

                var holds = _active.Count > 0 ? Holds() : HoldState.None;
                if (holds == HoldState.All || (holds == HoldState.Some && Stopwatch.GetTimestamp() < _shareUntil))
                {
                    Hold(holds);
                    continue;
                }

                EndHold();
                if (_active.Count > 0)
                {
                    long stepStart = Stopwatch.GetTimestamp();
                    StepOnce();
                    Share(holds, stepStart);
                }

                if (_resetFailure is { } failure)
                {
                    FailAll(failure);
                }
            }
            catch (Exception ex)
            {
                FailAll(ex);
            }
        }
        lock (_gate)
        {
            _idle.TrySetResult();
        }
    }

    /// <summary>How many running requests hold their generation (<see cref="IHiddenStateSink.HoldsGeneration"/>, #1424, #1495).</summary>
    private enum HoldState
    {
        /// <summary>No running request holds.</summary>
        None,

        /// <summary>Some running requests hold and others do not: the engine steps, then yields the device for a share of the step (<see cref="Share"/>).</summary>
        Some,

        /// <summary>Every running request holds: the engine skips its steps.</summary>
        All,
    }

    /// <summary>How long a held scheduler waits before it asks the requests again (<see cref="IHiddenStateSink.HoldsGeneration"/>).</summary>
    private const int HoldPollMs = 1;

    /// <summary>When the current hold began (a stopwatch timestamp; 0 = no hold).</summary>
    private long _holdStart;

    /// <summary>Until when the engine yields the device after its last step to a request that holds beside others (a stopwatch timestamp, #1495).</summary>
    private long _shareUntil;

    /// <summary>The holding requests' share of the device while others run (<see cref="DiagnosticSwitches.SpokenFirstAudioShare"/>), read once per engine.</summary>
    private readonly double _holdShare = DiagnosticSwitches.SpokenFirstAudioShare;

    /// <summary>Whether no, some or every running request holds its generation (<see cref="IHiddenStateSink.HoldsGeneration"/>, #1424).</summary>
    private HoldState Holds()
    {
        int held = 0;
        int running = 0;
        foreach (var s in _active)
        {
            if (s.Finished != 0)
            {
                continue;
            }

            running++;
            if (s.Request.HiddenStates is not { } sink)
            {
                continue;
            }

            bool holds;
            try
            {
                holds = sink.HoldsGeneration;
            }
            catch
            {
                holds = false;   // observers must not break the scheduler
            }

            if (holds)
            {
                held++;
            }
        }

        // A finished sequence that is still in the list (reaped at the next round) does not hold: as before #1495, the engine steps.
        return held == 0 ? HoldState.None : held == running && running == _active.Count ? HoldState.All : HoldState.Some;
    }

    /// <summary>
    /// After a step while some running requests hold beside others (#1495): the engine yields the device for <c>share / (1 - share)</c> of the step's time
    /// (<see cref="DiagnosticSwitches.SpokenFirstAudioShare"/>), so a voice working on its first audio gets that share of a single-queue GPU (Metal) instead
    /// of waiting behind back-to-back steps. The wait ends early once no request holds anymore.
    /// </summary>
    private void Share(HoldState before, long stepStart)
    {
        if (before == HoldState.None || _holdShare <= 0)
        {
            return;
        }

        long step = Stopwatch.GetTimestamp() - stepStart;
        _shareUntil = Stopwatch.GetTimestamp() + (long)(step * Math.Min(_holdShare / (1 - _holdShare), MaxShareRatio));
    }

    /// <summary>The longest pause after a step, in steps (a share of 0.9).</summary>
    private const double MaxShareRatio = 9;

    /// <summary>Skips a step for the held requests: streams the tokens deferred so far and waits a moment (a submit wakes it at once).</summary>
    private void Hold(HoldState holds)
    {
        if (_holdStart == 0)
        {
            _holdStart = Stopwatch.GetTimestamp();
            _holdAll = holds == HoldState.All;
            FlushEmits();
        }

        lock (_gate)
        {
            if (_queue.Count == 0 && !_stop)
            {
                Monitor.Wait(_gate, HoldPollMs);
            }
        }
    }

    /// <summary>Whether the current hold began with every running request holding (traced by <see cref="EndHold"/>).</summary>
    private bool _holdAll;

    /// <summary>Ends a hold (<see cref="Hold"/>), tracing its length.</summary>
    private void EndHold()
    {
        if (_holdStart == 0)
        {
            return;
        }

        if (DiagnosticSwitches.SchedulerTrace)
        {
            Console.Error.WriteLine(_holdAll
                ? $"[sched] held {Stopwatch.GetElapsedTime(_holdStart).TotalMilliseconds:F1} ms for {_active.Count} request(s) (#1424)"
                : $"[sched] yielded {Stopwatch.GetElapsedTime(_holdStart).TotalMilliseconds:F1} ms after a step for {_active.Count} request(s) (#1495)");
        }

        _holdStart = 0;
    }

    /// <summary>
    /// A step (or an admission) failed: every running request ends with the error, and nothing computed so far is reused. A device may report
    /// the failure of a step only at the next one, after the failed step's blocks were published and one of its sequences finished.
    /// </summary>
    private void FailAll(Exception error)
    {
        var lost = DeviceLostException.Find(error);
        var failure = lost ?? (error is AggregateException ? error.GetBaseException() : error);
        string message = failure.Message;
        if (lost is not null)
        {
            _deviceLost ??= lost;
        }

        for (int i = _active.Count - 1; i >= 0; i--)
        {
            Complete(_active[i], FinishReason.Error, message, null, reset: lost is null, failure: failure);
        }

        if (lost is not null)
        {
            // Nothing runs on the device any more: waiting requests end now instead of failing one step at a time.
            List<EngineSequence> waiting;
            lock (_gate)
            {
                waiting = [.. _queue.Items];
                foreach (var s in waiting)
                {
                    _queue.Remove(s);
                }
            }

            foreach (var s in waiting)
            {
                Finalize(s, FinishReason.Error, message, null, failure);
            }

            _resetFailure = null;
            return;
        }

        DropCachedContexts();
        _resetFailure = null;
    }

    /// <summary>Forgets the contexts of idle slots and the published KV blocks, so that no later request continues from a suspect prefix.</summary>
    private void DropCachedContexts()
    {
        foreach (var slot in _slots)
        {
            if (slot.Active is null && (slot.Tokens.Count > 0 || slot.NeedsReset))
            {
                ResetSlot(slot);
            }
        }

        _decoder.DropPublishedKv();
        _kvBlocksCached = _decoder.KvBlocksCached;
    }

    /// <summary>Empties a slot. When the decoder fails to, the slot is reset again before its next use and the running requests fail.</summary>
    private void ResetSlot(EngineSlot slot)
    {
        slot.Tokens.Clear();
        slot.BlockHashes.Clear();
        try
        {
            _decoder.Reset(slot.Index);
            slot.NeedsReset = false;
        }
        catch (Exception ex)
        {
            slot.NeedsReset = true;
            _resetFailure = ex;
        }
    }

    /// <summary>Handles cancellations and expired deadlines of running and waiting requests.</summary>
    private void Reap()
    {
        long now = Stopwatch.GetTimestamp();
        List<EngineSequence>? expired = null;
        lock (_gate)
        {
            foreach (var s in _queue.Items)
            {
                if (s.CancelRequested || now > s.DeadlineTicks || now > s.QueueDeadlineTicks)
                {
                    (expired ??= []).Add(s);
                }
            }

            if (expired is not null)
            {
                foreach (var s in expired)
                {
                    _queue.Remove(s);
                }
            }
        }

        if (expired is not null)
        {
            foreach (var s in expired)
            {
                Finalize(s, s.CancelRequested ? FinishReason.Cancelled : FinishReason.Timeout, s.CancelRequested ? null : "timed out waiting for a free slot", null);
            }
        }

        if (_cancelAll)
        {
            foreach (var s in _active)
            {
                s.CancelRequested = true;
            }
        }

        for (int i = _active.Count - 1; i >= 0; i--)
        {
            var s = _active[i];
            if (s.CancelRequested)
            {
                Complete(s, FinishReason.Cancelled, null, null);
            }
            else if (now > s.DeadlineTicks)
            {
                Complete(s, FinishReason.Timeout, "request timed out", null);
            }
        }
    }

    private void Admit()
    {
        while (FreeSlotExists())
        {
            EngineSequence? seq;
            lock (_gate)
            {
                seq = _queue.PeekNext();
                if (seq is null || !HasKvRoomFor(seq))
                {
                    return;
                }

                _queue.Remove(seq);
                _transit++;
            }
            try
            {
                if (CreateMatcher(seq))
                {
                    AssignSlot(seq);
                }
            }
            catch (Exception ex)
            {
                // The device failed (FailAll ends the running requests): this one is in no list any more when it has no slot yet.
                Abandon(seq, ex);
                throw;
            }
            finally
            {
                lock (_gate)
                {
                    _transit--;
                }
            }
        }
    }

    /// <summary>Creates the matcher of the request's output constraint; a constraint that fails to ends only its own request (returns false).</summary>
    private bool CreateMatcher(EngineSequence seq)
    {
        try
        {
            seq.Matcher = seq.Request.Constraint?.CreateMatcher();
            return true;
        }
        catch (Exception ex)
        {
            Finalize(seq, FinishReason.Error, "The output constraint could not be started: " + ex.Message, null);
            return false;
        }
    }

    /// <summary>Ends a request whose admission failed before it ran.</summary>
    private void Abandon(EngineSequence seq, Exception error)
    {
        if (_active.Contains(seq))
        {
            return;
        }

        UnregisterComputing(seq);
        seq.Leader?.Followers?.Remove(seq);
        seq.Leader = null;
        if (seq.Slot is { } slot && slot.Active == seq)
        {
            slot.Active = null;
        }

        var failure = DeviceLostException.Find(error) ?? (error is AggregateException ? error.GetBaseException() : error);
        Finalize(seq, FinishReason.Error, failure.Message, null, failure);
    }

    /// <summary>
    /// Paged KV cache: whether the prompt's blocks and some room to grow (up to <see cref="KvGrowthReserve"/> tokens; one token under
    /// <see cref="KvAdmissionPolicy.Preempt"/>) fit next to what the running sequences still need: the rest of their prompts plus the
    /// same growth reserve. Cache blocks of idle slots count as free; preempted sequences are recomputed before anything new is admitted.
    /// With a window pool smaller than every slot's window, the window blocks the running sequences and this one keep must fit it too.
    /// </summary>
    private bool HasKvRoomFor(EngineSequence seq)
    {
        if (!Paged || _active.Count == 0)
        {
            return true;
        }

        long reserve = 0;
        foreach (var a in _active)
        {
            if (a.Replay is not null)
            {
                return false;
            }

            int pending = a.Prefilling && a.Leader is null ? a.Prompt.Length - a.PromptPos : 0;
            reserve += _decoder.KvBlocksNeeded(a.Slot!.Index, pending + Growth(a));
        }

        long available = _decoder.KvBlocksFree;
        foreach (var slot in _slots)
        {
            if (slot.Active is null && slot.Tokens.Count > 0)
            {
                available += _decoder.KvBlocksReleasable(slot.Index);
            }
        }

        long need = (seq.Prompt.Length + Growth(seq) + _decoder.KvBlockSize - 1) / _decoder.KvBlockSize;
        if (FindLeader(seq) is not null)
        {
            // Forked from the same prompt: its blocks are shared; only growth and the copy of the shared last block are new.
            need = (Growth(seq) + _decoder.KvBlockSize - 1) / _decoder.KvBlockSize + 1;
        }
        else if (CachesBlocks && !seq.Request.BypassPrefixCache)
        {
            // Cached blocks other sequences hold are shared, not taken from the free ones (cached free blocks are counted as free).
            _decoder.FindKvBlocks(CollectionsMarshal.AsSpan(PromptHashes(seq)), out int inUse);
            need -= inUse;
        }

        return available - reserve >= need && HasWindowRoom();

        // A window pool smaller than every slot's window (IBatchDecoder.KvWindowBlocksTotal): the running sequences and this one each keep
        // up to a window of blocks (fewer while shorter than a window) next to one step's new rows. A sequence counts by the blocks it holds
        // once it has generated all its MaxTokens, whatever the admission policy: the window bounds that by a slot's share, and counting the
        // next token only admits short prompts that outgrow the pool as they decode and are preempted over and over (#381). Idle slots'
        // window blocks are evicted when needed (EnsureKvBlocksForDecode), so they count as free.
        bool HasWindowRoom()
        {
            int slotBlocks = _decoder.KvWindowSlotBlocks;
            if (slotBlocks <= 0)
            {
                return true;
            }

            int bs = _decoder.KvBlockSize;
            long windowNeed = (_decoder.MaxBatchTokens + bs - 1) / bs;
            foreach (var a in _active)
            {
                int pending = a.Prefilling && a.Leader is null ? a.Prompt.Length - a.PromptPos : 0;
                windowNeed += WindowBlocks((long)_decoder.Length(a.Slot!.Index) + pending + Remaining(a));
            }

            windowNeed += WindowBlocks((long)seq.Prompt.Length + Remaining(seq));
            return windowNeed <= _decoder.KvWindowBlocksTotal;

            static long Remaining(EngineSequence s) => Math.Max(1, (long)s.MaxTokens - s.Generated);

            // Blocks of a sequence of this many tokens and a copy-on-write block, at most a window's.
            long WindowBlocks(long tokens) => Math.Min(slotBlocks, (tokens + bs - 1) / bs + 1);
        }

        int Growth(EngineSequence s)
        {
            if (_kvAdmission == KvAdmissionPolicy.Preempt)
            {
                // The next token only: sequences that outgrow the pool later are preempted (EnsureKvBlocksForDecode).
                return 1;
            }

            long share = (long)_decoder.KvBlocksTotal * _decoder.KvBlockSize / (4 * _slots.Length);
            return (int)Math.Clamp(s.MaxTokens - s.Generated, 1, Math.Max(1, Math.Min(KvGrowthReserve, share)));
        }
    }

    private bool FreeSlotExists()
    {
        foreach (var s in _slots)
        {
            if (s.Active is null)
            {
                return true;
            }
        }

        return false;
    }

    private int ReusableTokens(EngineSlot slot, EngineSequence seq)
    {
        var r = seq.Request;
        if (!_opt.PrefixCache || r.BypassPrefixCache || slot.Tokens.Count == 0 || !_decoder.ReusesPrefixes || slot.Partition != r.CachePartition || slot.Salt != r.CacheSalt)
        {
            return 0;
        }

        var prompt = seq.Prompt;
        int common = 0;
        int max = Math.Min(Math.Min(slot.Tokens.Count, prompt.Length), SameContentUntil(slot.Content, seq.Content));
        while (common < max && slot.Tokens[common] == prompt[common])
        {
            common++;
        }
        // One prompt token must always be (re)computed to obtain the logits of the last prompt position; a batch-invariant decoder
        // recomputes a whole run (WholeRunChunk).
        int last = ComputedPromptRows(prompt.Length);
        if (_decoder.CanTruncate)
        {
            return Math.Min(common, prompt.Length - last);
        }

        return common == slot.Tokens.Count && common <= prompt.Length - last ? common : 0;
    }

    private void AssignSlot(EngineSequence seq)
    {
        EngineSlot? best = null;
        int bestReuse = -1;
        foreach (var s in _slots)
        {
            if (s.Active is not null)
            {
                continue;
            }

            int reuse = ReusableTokens(s, seq);
            // Equal reuse (typically none): take an empty slot first, then evict the least recently used one.
            static long Rank(EngineSlot x) => x.Tokens.Count == 0 ? long.MinValue : x.LastUsed;
            bool better = best is null || reuse > bestReuse || (reuse == bestReuse && Rank(s) < Rank(best));
            if (better)
            {
                best = s;
                bestReuse = reuse;
            }
        }
        var slot = best!;
        if (slot.NeedsReset)
        {
            _decoder.Reset(slot.Index);
            slot.NeedsReset = false;
        }

        if (FindLeader(seq) is { } leader)
        {
            AssignFollower(seq, slot, leader);
            return;
        }

        int keep = Math.Max(0, bestReuse);
        // Recurrent state: the prefix shared with known contexts (including the chosen slot's before it is cut) gets a state snapshot.
        // Window-sized caches: so do that prefix's window blocks (they stay cached longest).
        int sharedBlocks = SnapshotsState || (KeepsWindows && !seq.Request.BypassPrefixCache) ? SharedBlocks(PromptHashes(seq)) : 0;
        TruncateSlot(slot, keep);
        slot.Partition = seq.Request.CachePartition;
        slot.Salt = seq.Request.CacheSalt;
        slot.Content = seq.Content;
        keep = slot.Tokens.Count;
        if (CachesBlocks)
        {
            slot.Seed = KvBlockHash.Seed(seq.Request.CachePartition, seq.Request.CacheSalt);
            var hashes = PromptHashes(seq);
            if (!seq.Request.BypassPrefixCache)
            {
                // Cached blocks reaching further than the slot's own context replace it.
                int attachable = Math.Min(_decoder.FindKvBlocks(CollectionsMarshal.AsSpan(hashes), out _) * _decoder.KvBlockSize,
                    seq.Prompt.Length - ComputedPromptRows(seq.Prompt.Length));
                if (attachable / _decoder.KvBlockSize * _decoder.KvBlockSize > keep)
                {
                    TruncateSlot(slot, 0);
                    keep = 0;
                }

                keep += AttachCached(seq, slot, seq.Prompt, hashes, keep, prompt: true);
            }

            RegisterComputing(seq, keep);
            if (SnapshotsState)
            {
                WantSnapshots(seq, sharedBlocks, keep);
            }

            if (KeepsWindows && !seq.Request.BypassPrefixCache)
            {
                // The windows earlier requests kept firmly rank below this prompt's from now on (its context released them above).
                _decoder.LoosenKeptKvWindows();
                WantWindows(seq, sharedBlocks, keep);
            }
        }

        Activate(seq, slot, keep);
        KeepWindows(slot);
    }

    /// <summary>
    /// Window-sized caches: the window blocks at the end of the prefix the prompt shares with known contexts, at the end of the prefix it
    /// reuses or attached (<paramref name="keep"/> tokens), and at the prompt's end (its last two full blocks: a conversation's next turn
    /// diverges a few tokens before it, see <see cref="WantSnapshots"/>) are kept cached longest once the slot gets there, so later prompts
    /// with those prefixes still attach them after this sequence's context went on beyond its window (#714: one slot, a shared system prompt).
    /// The window blocks of every other block boundary of the prompt are kept too, below those (and the windows earlier requests kept,
    /// <see cref="IBatchDecoder.LoosenKeptKvWindows"/>) but above the reply's: a later prompt that branches inside this one (the same request
    /// without a schema hint, an edited message) attaches the longest prefix whose window survived instead of nothing (#1259).
    /// </summary>
    private void WantWindows(EngineSequence seq, int shared, int keep)
    {
        int bs = _decoder.KvBlockSize;
        var keeps = new List<(int From, int To)>(3);
        if (shared > 0)
        {
            keeps.Add((shared * bs, shared * bs));
        }

        if (keep > 0 && keep != shared * bs)
        {
            keeps.Add((keep - bs + 1, keep));
        }

        int end = seq.Prompt.Length - 1;
        if (end >= bs)
        {
            keeps.Add((end - 2 * bs + 1, end));
        }

        seq.WindowKeeps = keeps.Count > 0 ? keeps : null;
        seq.PromptWindowsKept = 0;
    }

    /// <summary>
    /// Marks the window blocks of the slot's sequence's <see cref="EngineSequence.WindowKeeps"/> that its context has reached, and those of the
    /// prompt's block boundaries it has reached (<see cref="EngineSequence.PromptWindowsKept"/>; every step, before the window leaves them).
    /// </summary>
    private void KeepWindows(EngineSlot slot)
    {
        if (slot.Active is not { } seq || (seq.WindowKeeps is null && seq.PromptWindowsKept < 0))
        {
            return;
        }

        int length = Math.Min(slot.Tokens.Count, _decoder.Length(slot.Index));
        if (seq.PromptWindowsKept >= 0)
        {
            int to = Math.Min(length, seq.Prompt.Length);
            if (to > seq.PromptWindowsKept)
            {
                _decoder.KeepKvWindow(slot.Index, seq.PromptWindowsKept, to, firm: false);
                seq.PromptWindowsKept = to;
            }

            if (to == seq.Prompt.Length)
            {
                seq.PromptWindowsKept = -1;
            }
        }

        if (seq.WindowKeeps is not { } keeps)
        {
            return;
        }

        for (int i = keeps.Count - 1; i >= 0; i--)
        {
            if (keeps[i].To <= length)
            {
                _decoder.KeepKvWindow(slot.Index, keeps[i].From, keeps[i].To, firm: true);
                keeps.RemoveAt(i);
            }
        }

        if (keeps.Count == 0)
        {
            seq.WindowKeeps = null;
        }
    }

    /// <summary>Gives an admitted sequence its slot and per-request state; <paramref name="keep"/> prompt tokens are already in the slot.</summary>
    private void Activate(EngineSequence seq, EngineSlot slot, int keep)
    {
        seq.AdmitTick = ++_tick;
        seq.AdmitTicks = Stopwatch.GetTimestamp();
        seq.Slot = slot;
        slot.Active = seq;
        seq.PromptPos = keep;
        seq.Cached = keep;
        seq.Sampler = new RequestSampler(seq.Request.Sampling, seq.Prompt);
        seq.Decoder = new StreamingDecoder(_tokenizer, seq.Request.SkipSpecialTokens, seq.Request.KeepSpecialTokens);
        seq.Filter = new StopStringFilter(seq.Request.StopStrings);
        seq.StopIds = [.. seq.Request.StopTokenIds];
        _speculator?.SetLayout(slot.Index, seq.Layout);
        _active.Add(seq);
        Metrics.Admitted(seq.Prompt.Length, keep, TimeSpan.FromSeconds((Stopwatch.GetTimestamp() - seq.SubmitTicks) / (double)Stopwatch.Frequency));
    }

    /// <summary>
    /// Another sampling of a prompt that a running sequence is still prefilling (n &gt; 1 choices, or the same prompt sent twice at once):
    /// a sequence in the same cache namespace, with the same tokens and content, that is not itself waiting for another.
    /// </summary>
    private EngineSequence? FindLeader(EngineSequence seq)
    {
        var r = seq.Request;
        if (!Paged || !_opt.PrefixCache || _diffusion is not null || r.BypassPrefixCache)
        {
            return null;
        }

        foreach (var a in _active)
        {
            if (a.Leader is null && a.Prefilling && a.Replay is null && !a.Request.BypassPrefixCache && a.Request.CachePartition == r.CachePartition
                && a.Request.CacheSalt == r.CacheSalt && a.Prompt.AsSpan().SequenceEqual(seq.Prompt) && SameContentUntil(a.Content, seq.Content) == int.MaxValue)
            {
                return a;
            }
        }

        return null;
    }

    /// <summary>Admits a sequence that will fork from <paramref name="leader"/> once the leader's prompt is computed (it computes nothing itself).</summary>
    private void AssignFollower(EngineSequence seq, EngineSlot slot, EngineSequence leader)
    {
        TruncateSlot(slot, 0);
        slot.Partition = seq.Request.CachePartition;
        slot.Salt = seq.Request.CacheSalt;
        slot.Content = seq.Content;
        if (CachesBlocks)
        {
            slot.Seed = KvBlockHash.Seed(seq.Request.CachePartition, seq.Request.CacheSalt);
            PromptHashes(seq);
        }

        seq.Leader = leader;
        (leader.Followers ??= []).Add(seq);
        Activate(seq, slot, 0);
    }

    /// <summary>The followers of <paramref name="leader"/> stop waiting for it (it ended or lost its context) and compute their prompts.</summary>
    private void ReleaseFollowers(EngineSequence leader)
    {
        if (leader.Followers is not { } followers)
        {
            return;
        }

        leader.Followers = null;
        foreach (var f in followers)
        {
            f.Leader = null;
            f.ForkLogits?.Dispose();
            f.ForkLogits = null;
            if (CachesBlocks && f.PromptHashes is not null)
            {
                RegisterComputing(f, f.PromptPos);
            }
        }
    }

    /// <summary>
    /// After the step that computed a leader's last prompt token: every follower takes the leader's context (shared KV blocks, a copy of
    /// recurrent state) and samples its first token from its copy of the leader's logits.
    /// </summary>
    private void ForkFollowers()
    {
        bool suspect = false;
        for (int i = 0; i < _inputs.Count; i++)
        {
            var s = _stepSeqs[i];
            if (s.Followers is not { } followers || s.Prefilling || !_inputs[i].WantLogits || _outcomes[i].Error is not null || s.Slot is not { } source)
            {
                continue;
            }

            s.Followers = null;
            foreach (var f in followers)
            {
                f.Leader = null;
                using var logits = f.ForkLogits;
                f.ForkLogits = null;
                if (f.Finished != 0)
                {
                    continue;
                }

                var slot = f.Slot!;
                if (logits is null || !_decoder.ForkKv(slot.Index, source.Index))
                {
                    if (CachesBlocks && f.PromptHashes is not null)
                    {
                        RegisterComputing(f, f.PromptPos);
                    }

                    continue;
                }

                slot.Tokens.AddRange(source.Tokens);
                slot.BlockHashes.AddRange(source.BlockHashes);
                f.PromptPos = f.Prompt.Length;
                f.Cached = f.Prompt.Length;
                f.SnapshotPos = s.SnapshotPos;
                Metrics.Forked();
                try
                {
                    int tok = SampleToken(f, logits.Span);
                    if (Emit(f, tok, logits.Span, slot.Tokens.Count) is { } e)
                    {
                        Complete(f, e.Reason, null, e.StopSequence, flush: e.Flush);
                    }
                }
                catch (Exception ex)
                {
                    suspect |= ex is InvalidLogitsException;
                    Complete(f, FinishReason.Error, ex.Message, null);
                }
            }
        }

        if (suspect)
        {
            DropCachedContexts();
        }
    }

    /// <summary>Positions before the first content key in which two prompts' non-text content differs (<see cref="int.MaxValue"/>: none differs).</summary>
    private static int SameContentUntil(IReadOnlyList<PromptContentKey> a, IReadOnlyList<PromptContentKey> b)
    {
        int n = Math.Min(a.Count, b.Count);
        for (int i = 0; i < n; i++)
        {
            if (a[i] != b[i])
            {
                return Math.Min(a[i].Start, b[i].Start);
            }
        }

        return a.Count > n ? a[n].Start : b.Count > n ? b[n].Start : int.MaxValue;
    }

    /// <summary>The content hashes of the prompt's full blocks before its last token (which is always computed).</summary>
    private List<UInt128> PromptHashes(EngineSequence seq)
    {
        if (seq.PromptHashes is null)
        {
            var r = seq.Request;
            seq.PromptHashes = new List<UInt128>(seq.Prompt.Length / _decoder.KvBlockSize);
            KvBlockHash.Extend(seq.PromptHashes, KvBlockHash.Seed(r.CachePartition, r.CacheSalt), seq.Prompt, seq.Prompt.Length - 1, _decoder.KvBlockSize, seq.Content);
        }

        return seq.PromptHashes;
    }

    /// <summary>
    /// Attaches the cached blocks that continue a slot holding exactly the first <paramref name="pos"/> tokens of <paramref name="tokens"/>
    /// (a whole number of blocks; <paramref name="hashes"/>: the hashes of the blocks of <paramref name="tokens"/>) and returns the tokens added.
    /// A <paramref name="prompt"/> keeps its last <see cref="ComputedPromptRows"/> rows to compute; a replayed context may attach all its blocks.
    /// Nothing is attached when that would take more than <paramref name="freeBudget"/> free (cached) blocks, or when fewer than one slot's
    /// window blocks (<see cref="IBatchDecoder.KvWindowSlotBlocks"/>, the most the attached window can take) are left of
    /// <paramref name="windowBudget"/>.
    /// </summary>
    private int AttachCached(EngineSequence seq, EngineSlot slot, IReadOnlyList<int> tokens, List<UInt128> hashes, int pos, bool prompt, int freeBudget = int.MaxValue,
        int windowBudget = int.MaxValue, int blockLimit = int.MaxValue)
    {
        int bs = _decoder.KvBlockSize;
        int first = pos / bs;
        if (pos % bs != 0 || first >= hashes.Count || slot.Tokens.Count != pos || _decoder.Length(slot.Index) != pos)
        {
            return 0;
        }

        PublishSlot(slot);
        if (slot.BlockHashes.Count != first)
        {
            return 0;
        }

        // A prompt keeps its last rows to compute (ComputedPromptRows: on a batch-invariant decoder a whole run, WholeRunChunk).
        int blocks = Math.Min(blockLimit, prompt ? Math.Min(hashes.Count, (tokens.Count - ComputedPromptRows(tokens.Count)) / bs) : hashes.Count) - first;
        if (blocks <= 0)
        {
            return 0;
        }

        var attach = CollectionsMarshal.AsSpan(hashes).Slice(first, blocks);
        if (freeBudget != int.MaxValue && _decoder.FindKvBlocks(attach, out int inUse) - inUse > freeBudget)
        {
            return 0;
        }

        if (windowBudget != int.MaxValue && windowBudget < _decoder.KvWindowSlotBlocks)
        {
            return 0;
        }

        int added = _decoder.AttachKvBlocks(slot.Index, attach);
        for (int i = 0; i < added; i++)
        {
            slot.Tokens.Add(tokens[pos + i]);
        }

        for (int j = 0; j < added / bs; j++)
        {
            slot.BlockHashes.Add(hashes[first + j]);
            if (_computing.TryGetValue(hashes[first + j], out var owner) && owner == seq)
            {
                _computing.Remove(hashes[first + j]);
            }
        }

        if (added > 0)
        {
            Metrics.SharedPrefix(added, added / bs);
            var restored = hashes[first + added / bs - 1];
            bool continues = _promptEndKeys.Remove(restored, out int cls);
            if (continues)
            {
                _promptEndRestored[cls]++;
            }

            if (_branchKeys.Remove(restored))
            {
                _branchRestored++;
            }

            seq.SnapshotPos = pos + added;
            seq.Continues |= continues;
        }

        return added;
    }

    /// <summary>Notes the prompt blocks the sequence will compute itself (from <paramref name="pos"/> on) that no earlier sequence computes.</summary>
    private void RegisterComputing(EngineSequence seq, int pos)
    {
        var hashes = seq.PromptHashes!;
        for (int j = (pos + _decoder.KvBlockSize - 1) / _decoder.KvBlockSize; j < hashes.Count; j++)
        {
            _computing.TryAdd(hashes[j], seq);
        }
    }

    /// <summary>Forgets the blocks a sequence was going to compute (it finished, was preempted, or computed or attached them).</summary>
    private void UnregisterComputing(EngineSequence seq)
    {
        if (seq.PromptHashes is not { } hashes || _computing.Count == 0)
        {
            return;
        }

        foreach (var h in hashes)
        {
            if (_computing.TryGetValue(h, out var owner) && owner == seq)
            {
                _computing.Remove(h);
            }
        }
    }

    /// <summary>
    /// Recurrent state: asks for snapshots at the end of the prefix the prompt shares with another context (a running prompt or a slot's
    /// context), so the next prompt with that prefix starts from it, at the prompt's last full block (a later turn of the same chat), and
    /// at a few inner boundaries of a long prompt (<see cref="WantBranches"/>).
    /// </summary>
    private void WantSnapshots(EngineSequence seq, int shared, int pos)
    {
        var hashes = seq.PromptHashes!;
        int bs = _decoder.KvBlockSize;
        if (_wantSnapshot.Count + _wantPromptEnd.Count + _wantBranch.Count > (4 + BranchSnapshots) * _slots.Length + 64)
        {
            _wantSnapshot.Clear();   // boundaries of requests that ended before reaching them
            _wantPromptEnd.Clear();
            _wantBranch.Clear();
            _branchPlanned.Clear();
            _takeSnapshot.Clear();
        }

        if (shared * bs > pos)
        {
            _wantSnapshot.Add(hashes[shared - 1]);
        }

        // The prompt's end, one block before its last full block: a chat template's generation prompt (e.g. "<|im_start|>assistant\n"
        // and an empty thinking block) is rendered differently once the reply is part of the history, so the next turn diverges a few
        // tokens before this prompt's end.
        int end = (seq.Prompt.Length - 1 - bs) / bs;
        if (end > 0 && end * bs > pos && end <= hashes.Count)
        {
            _wantPromptEnd.Add(hashes[end - 1]);
            WantBranches(hashes, Math.Max(shared, pos / bs), end);
        }
    }

    /// <summary>Most branch snapshots asked for per prompt (<see cref="WantBranches"/>).</summary>
    private const int BranchSnapshots = 3;

    /// <summary>
    /// Asks for <em>branch</em> snapshots at inner boundaries of a long prompt, so that the first later prompt that shares only its start
    /// (e.g. the same system prompt without an appended schema hint) restores the state close to where it parts instead of recomputing
    /// everything: geometrically spaced back from the prompt-end boundary <paramref name="end"/> (in blocks), at 1/2, 3/4 and 7/8 of it,
    /// at least two blocks apart from each other and from <paramref name="end"/>, and after <paramref name="from"/> (blocks that are
    /// attached or snapshotted for another reason already). A branch point at fraction f of the prompt then reuses at least
    /// f - (1 - f) of it. They are priced like the others, with the learnt rate at which branch snapshots were restored, and kept as
    /// speculative snapshots: they replace only free rows and other speculative ones, so they never push out a shared-prefix or prompt-end
    /// snapshot.
    /// </summary>
    private void WantBranches(List<UInt128> hashes, int from, int end)
    {
        int previous = from;
        for (int k = 1; k <= BranchSnapshots; k++)
        {
            int b = end - (end >> k);   // 1/2, 3/4, 7/8 of the way to the prompt end
            if (b > end - 2)
            {
                break;
            }

            if (b >= previous + 2)
            {
                _wantBranch.Add(hashes[b - 1]);
                previous = b;
            }
        }
    }

    /// <summary>Leading blocks of <paramref name="hashes"/> that a slot's context or a running prompt has in common with it.</summary>
    private int SharedBlocks(List<UInt128> hashes)
    {
        int shared = 0;
        foreach (var other in _slots)
        {
            shared = Math.Max(shared, CommonBlocks(hashes, other.BlockHashes));
            if (other.Active?.PromptHashes is { } running)
            {
                shared = Math.Max(shared, CommonBlocks(hashes, running));
            }
        }

        return shared;
    }

    /// <summary>
    /// Hashes and publishes the slot's newly full blocks (they stay cached for later prompts), and snapshots recurrent state at a wanted
    /// block boundary.
    /// </summary>
    private void PublishSlot(EngineSlot slot)
    {
        int before = slot.BlockHashes.Count;
        KvBlockHash.Extend(slot.BlockHashes, slot.Seed, slot.Tokens, slot.Tokens.Count, _decoder.KvBlockSize, slot.Content);
        if (slot.BlockHashes.Count == before)
        {
            KeepWindows(slot);
            return;
        }

        _decoder.PublishKvBlocks(slot.Index, before, CollectionsMarshal.AsSpan(slot.BlockHashes)[before..]);
        KeepWindows(slot);
        if (slot.Active is { } owner)
        {
            for (int j = before; j < slot.BlockHashes.Count; j++)
            {
                if (_computing.TryGetValue(slot.BlockHashes[j], out var o) && o == owner)
                {
                    _computing.Remove(slot.BlockHashes[j]);
                }
            }
        }

        var last = slot.BlockHashes[^1];
        int length = slot.Tokens.Count;
        if (SnapshotsState && slot.Active is { InsideSnapshot: > 0 } inside)
        {
            // The state the step kept at a boundary inside its prompt chunk.
            int b = inside.InsideSnapshot;
            int bs = _decoder.KvBlockSize;
            if (b <= slot.BlockHashes.Count * bs)
            {
                inside.InsideSnapshot = 0;
                var hash = slot.BlockHashes[b / bs - 1];
                if (_decoder.SaveKvStateSnapshotAt(slot.Index, b, hash))
                {
                    NoteSnapshot(slot, hash, b);
                }
            }
        }

        if (!SnapshotsState || length != slot.BlockHashes.Count * _decoder.KvBlockSize)
        {
            return;
        }

        bool chosen = _takeSnapshot.Remove(last);
        bool promptEnd = _wantPromptEnd.Contains(last);
        bool branch = _wantBranch.Contains(last);
        // A chunk that ended here anyway (the budget): the state is kept when recomputing the tokens since the previous snapshot would
        // cost more than the copies, and no closer than the configured interval.
        bool chunkEnd = slot.Active is { } s && (s.Prefilling || s.Replay is not null)
            && length - s.SnapshotPos >= Math.Max(1, _opt.StateSnapshotInterval)
            && RecomputeMs(length - s.SnapshotPos) > 2 * _cost.CopyMs;
        if (!(chosen || promptEnd || branch || _wantSnapshot.Contains(last) || chunkEnd))
        {
            return;
        }

        // Branch snapshots are speculative too (no prompt is known to want them): they never push out a wanted one.
        bool wanted = promptEnd || _wantSnapshot.Contains(last) || (chosen && !(slot.Active is { } a && BranchOnly(a, length)));
        long t0 = Stopwatch.GetTimestamp();
        if (!_decoder.SaveKvStateSnapshot(slot.Index, last, speculative: !wanted))
        {
            return;
        }

        _cost.ObserveCopy(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
        NoteSnapshot(slot, last, length);
    }

    /// <summary>
    /// Whether a snapshot of <paramref name="owner"/>'s state at prompt position <paramref name="boundary"/> is wanted only as a branch
    /// snapshot (<see cref="WantBranches"/>): no shared prefix or prompt end ends there and no running prompt waits for it. Such a snapshot
    /// is kept as a speculative one.
    /// </summary>
    private bool BranchOnly(EngineSequence owner, int boundary)
    {
        int bs = _decoder.KvBlockSize;
        if (owner.PromptHashes is not { } hashes || boundary % bs != 0 || boundary / bs - 1 >= hashes.Count || boundary < bs)
        {
            return false;
        }

        var h = hashes[boundary / bs - 1];
        return _wantBranch.Contains(h) && !_wantSnapshot.Contains(h) && !_wantPromptEnd.Contains(h) && WaitingValue(owner, boundary) <= 0;
    }

    /// <summary>Bookkeeping of a snapshot taken of the slot's state after <paramref name="length"/> tokens, the block boundary <paramref name="hash"/>.</summary>
    private void NoteSnapshot(EngineSlot slot, UInt128 hash, int length)
    {
        _wantSnapshot.Remove(hash);
        if (_wantBranch.Remove(hash))
        {
            if (!_branchPlanned.Remove(hash))
            {
                _branchSaved++;
            }

            if (_branchKeys.Count > 4 * _slots.Length + 256)
            {
                _branchKeys.Clear();
            }

            _branchKeys.Add(hash);
        }

        if (_wantPromptEnd.Remove(hash))
        {
            int cls = slot.Active is { Continues: true } ? 1 : 0;
            _promptEndSaved[cls]++;
            if (_promptEndKeys.Count > 4 * _slots.Length + 256)
            {
                _promptEndKeys.Clear();
            }

            _promptEndKeys[hash] = cls;
        }

        if (slot.Active is { } owner && owner.SnapshotPos < length)
        {
            owner.SnapshotPos = length;
        }

        Metrics.StateSnapshot();
    }

    /// <summary>
    /// Prompt rows of a chunk starting at the sequence's prompt position. Blocks another sequence is computing are waited for (and
    /// attached once published) when waiting a pass costs less than computing them here; a recurrent model's chunk stops at a block
    /// boundary whose state snapshot is worth the extra pass it costs this prompt (or costs none); and a chunk that does not end the
    /// prompt ends on a block boundary (so the next chunk can attach cached blocks, and its state can be kept there for free).
    /// All prices come from <see cref="StepCostModel"/>.
    /// </summary>
    private int ClipPrefillChunk(EngineSequence s, int chunk)
    {
        if (!CachesBlocks || s.PromptHashes is not { } hashes)
        {
            return chunk;
        }

        int bs = _decoder.KvBlockSize;
        int pos = s.PromptPos;
        int end = pos + chunk;
        s.InsideSnapshot = 0;
        if (!s.Request.BypassPrefixCache)
        {
            for (int j = (pos + bs - 1) / bs; j < hashes.Count && j * bs < end; j++)
            {
                if (_computing.TryGetValue(hashes[j], out var owner) && owner != s)
                {
                    if (WaitPays(s, owner, CommonBlocks(hashes, owner.PromptHashes!) * bs))
                    {
                        end = j * bs;
                        s.TraceClip += " wait";
                    }
                    else
                    {
                        s.TraceClip += " recompute";
                    }

                    break;
                }
            }
        }

        bool inside = _decoder.SnapshotsInsideSteps;
        if (SnapshotsState && !inside && end - pos > bs)
        {
            int clip = SnapshotClip(s, hashes, pos, end, chunk, inside: false).First;
            if (clip > 0)
            {
                end = clip;
                _takeSnapshot.Add(hashes[clip / bs - 1]);
                s.TraceClip += " snap";
            }
        }

        if (end < s.Prompt.Length && end - pos > bs)
        {
            end = end / bs * bs;
        }

        if (SnapshotsState && inside && end - pos > bs)
        {
            // The step keeps the state at the boundary itself: the chunk goes on.
            var (b, cut) = SnapshotClip(s, hashes, pos, end, chunk, inside: true);
            if (b > 0)
            {
                s.InsideSnapshot = b;
                s.TraceClip += " snap-in";
            }

            if (cut > 0)
            {
                // A second snapshot at the chunk's end (one more pass).
                end = cut;
                _takeSnapshot.Add(hashes[cut / bs - 1]);
                s.TraceClip += " snap";
            }
        }

        return Math.Max(0, end - pos);
    }

    /// <summary>
    /// Rows of the prompt chunk after which the step keeps the state for the snapshot <see cref="ClipPrefillChunk"/> chose inside it (0 for
    /// none). A chunk that was shortened since to end exactly there takes the snapshot after the step instead; one that ends before it drops it.
    /// </summary>
    private int InsideSnapshotRows(EngineSequence s, int chunk)
    {
        int b = s.InsideSnapshot;
        int end = s.PromptPos + chunk;
        if (b <= s.PromptPos || b > end || s.Slot!.Tokens.Count != s.PromptPos)
        {
            s.InsideSnapshot = 0;
            return 0;
        }

        if (b == end)
        {
            _takeSnapshot.Add(s.PromptHashes![b / _decoder.KvBlockSize - 1]);
            s.InsideSnapshot = 0;
            return 0;
        }

        return b - s.PromptPos;
    }

    /// <summary>Running sequences, at least 1: how many requests a longer step delays (each step advances every one of them).</summary>
    private int Concurrency => Math.Max(1, _active.Count);

    /// <summary>Milliseconds that computing <paramref name="rows"/> more prompt rows in some step costs, summed over the requests it delays.</summary>
    private double RecomputeMs(int rows) => _cost.PerRowMs * Math.Max(0, rows) * Concurrency;

    /// <summary>
    /// Milliseconds one more pass costs <paramref name="self"/> when it still has <paramref name="rows"/> rows to compute then: the next
    /// step also carries the decode rows of the running requests and the prompt rows the current step's budget leaves of the others, and
    /// the prompt waits for all of it.
    /// </summary>
    private double PassMs(EngineSequence self, int rows)
    {
        long decode = 0, prompts = 0;
        foreach (var a in _active)
        {
            if (a == self)
            {
                continue;
            }

            if (a.Replay is { } replay)
            {
                prompts += replay.Length - a.ReplayPos;
            }
            else if (a.Prefilling)
            {
                prompts += a.Leader is null ? a.Prompt.Length - a.PromptPos : 0;
            }
            else
            {
                decode += a.InputLength;
            }
        }

        long next = Math.Max(1, rows) + decode + Math.Max(0, prompts + decode - _budget);
        return _cost.StepMs((int)Math.Min(_budget, next));
    }

    /// <summary>
    /// Whether <paramref name="waiter"/> should wait for the blocks <paramref name="owner"/> is computing up to position
    /// <paramref name="until"/> (where their prompts part) instead of computing them itself: waiting delays it by the passes the owner
    /// still needs to get there; computing them makes this step longer for every running request.
    /// </summary>
    private bool WaitPays(EngineSequence waiter, EngineSequence owner, int until)
    {
        int rows = until - waiter.PromptPos;
        if (rows <= 0)
        {
            return false;
        }

        // Waiting delays the prompt only by the passes it would not spend anyway: computing the rows itself also takes a pass per chunk
        // (#535: prompts admitted a step apart from the rest priced the owner's whole run against 2-4 requests' rows, and computed the
        // first shared chunk twice). Waiting: the owner's passes to `until`, then the rest; computing: the prompt's own chunks.
        int step = Math.Max(_decoder.KvBlockSize, _prefillChunk);
        int rest = waiter.Prompt.Length - until;
        int waitPasses = Math.Max(1, (until - owner.PromptPos + step - 1) / step) + Math.Max(1, (rest + step - 1) / step);
        int ownPasses = (waiter.Prompt.Length - waiter.PromptPos + step - 1) / step;
        int passes = Math.Max(0, waitPasses - ownPasses);
        return RecomputeMs(rows) > passes * PassMs(waiter, Math.Min(step, rest));
    }

    /// <summary>
    /// Recurrent state: the block boundaries inside the chunk [<paramref name="pos"/>, <paramref name="end"/>) at which to keep the state,
    /// (0, 0) for none. A snapshot at boundary b saves later prompts recomputing the tokens since the previous snapshot of this prompt:
    /// prompts running now that part from this one at b and wait for it, a prefix this prompt shares with an idle context (expected to come
    /// again), and the prompt's end (the next turn of a conversation, weighted by how often such snapshots were used). It costs this prompt
    /// one more pass, unless the chunk is cut short by the budget anyway and stopping at b adds no pass to the rest of the prompt, or the
    /// step keeps the state at b itself (<paramref name="inside"/>: <see cref="IBatchDecoder.SnapshotsInsideSteps"/>; the chunk is not cut).
    /// The best of these is <c>First</c>. A branch snapshot (<see cref="WantBranches"/>, weighted by how often the branch snapshots chunks
    /// were planned around were used; only while a speculative snapshot would get a row, #1284) comes on top of it, never instead: a step keeps at most one state inside a chunk, so with <paramref name="inside"/> the branch
    /// boundary before the chosen one becomes <c>First</c> (kept inside the step) and the chosen one <c>Second</c> (the chunk is cut there,
    /// a pass unless free); otherwise the chunk is cut at the branch boundary first when the chosen one still pays from there in the next
    /// chunk.
    /// </summary>
    private (int First, int Second) SnapshotClip(EngineSequence s, List<UInt128> hashes, int pos, int end, int chunk, bool inside)
    {
        int bs = _decoder.KvBlockSize;
        int length = s.Prompt.Length;
        int cls = s.Continues ? 1 : 0;
        double promptEndUse = (_promptEndRestored[cls] + 1.0) / (_promptEndSaved[cls] + 2.0);
        int best = 0;
        double bestGain = 0, bestUses = 0, bestWaiting = 0;
        for (int j = pos / bs; j < hashes.Count && (j + 1) * bs < end; j++)
        {
            int b = (j + 1) * bs;
            if (b <= pos)
            {
                continue;
            }

            double uses = (_wantSnapshot.Contains(hashes[j]) ? 1 : 0) + (_wantPromptEnd.Contains(hashes[j]) ? promptEndUse : 0);
            double waiting = WaitingValue(s, b);
            double value = uses * RecomputeMs(b - s.SnapshotPos) + waiting;
            if (value <= 0)
            {
                continue;
            }

            double gain = value - _cost.CopyMs - (inside || Free(b) ? 0 : PassMs(s, end - b));
            if (gain > bestGain)
            {
                best = b;
                bestGain = gain;
                bestUses = uses;
                bestWaiting = waiting;
            }
        }

        if (_wantBranch.Count == 0 || !_decoder.SpeculativeSnapshotRoom)
        {
            // No branch snapshot wanted, or none would get a row (#1284: every row holds a wanted snapshot).
            return (best, 0);
        }

        // A branch snapshot before the chosen boundary (or anywhere in the chunk without one): what it saves the prompts branching
        // there, less the copy and the pass it adds.
        double branchUse = (_branchRestored + 1.0) / (_branchSaved + 2.0);
        int branch = 0;
        double branchGain = 0;
        for (int j = pos / bs; j < hashes.Count && (j + 1) * bs < (best > 0 ? best : end); j++)
        {
            int b = (j + 1) * bs;
            if (b <= pos || !_wantBranch.Contains(hashes[j]))
            {
                continue;
            }

            double pass;
            if (best == 0)
            {
                pass = inside || Free(b) ? 0 : PassMs(s, end - b);
            }
            else if (inside)
            {
                pass = Free(best) ? 0 : PassMs(s, end - best);   // the chosen boundary becomes the chunk's end
            }
            else
            {
                // Cut here first; the chosen boundary must still pay from here (priced again in the next chunk).
                double rest = bestUses * RecomputeMs(best - b) + bestWaiting - _cost.CopyMs - (Free(best) ? 0 : PassMs(s, end - best));
                if (rest <= 0)
                {
                    continue;
                }

                pass = Free(b) ? 0 : PassMs(s, end - b);
            }

            double gain = branchUse * RecomputeMs(b - s.SnapshotPos) - _cost.CopyMs - pass;
            if (gain > branchGain)
            {
                branch = b;
                branchGain = gain;
            }
        }

        if (branch == 0)
        {
            return (best, 0);
        }

        // The prompt pays for it now, whether or not the decoder then finds a row for it (#1284).
        if (_branchPlanned.Add(hashes[branch / bs - 1]))
        {
            _branchSaved++;
        }

        return inside && best > 0 ? (branch, best) : (branch, 0);

        // Free when the chunk ends early anyway (the budget) and the rest of the prompt needs no more passes from b than from end.
        bool Free(int b) => end < length && Passes(length - b, chunk) == Passes(length - end, chunk);

        static int Passes(int rows, int perPass) => (rows + Math.Max(1, perPass) - 1) / Math.Max(1, perPass);
    }

    /// <summary>
    /// What a snapshot of <paramref name="owner"/>'s state at <paramref name="boundary"/> is worth to the prompts running now that part from
    /// it exactly there and wait for its blocks: the rows each of them would otherwise compute.
    /// </summary>
    private double WaitingValue(EngineSequence owner, int boundary)
    {
        double value = 0;
        int bs = _decoder.KvBlockSize;
        foreach (var w in _active)
        {
            if (w == owner || !w.Prefilling || w.Replay is not null || w.Request.BypassPrefixCache || w.PromptHashes is not { } wh || w.PromptPos >= boundary
                || CommonBlocks(wh, owner.PromptHashes!) * bs != boundary || !WaitPays(w, owner, boundary))
            {
                continue;
            }

            value += RecomputeMs(boundary - w.PromptPos);
        }

        return value;
    }

    /// <summary>Leading blocks two hash chains have in common.</summary>
    private static int CommonBlocks(List<UInt128> a, List<UInt128> b)
    {
        int n = Math.Min(a.Count, b.Count);
        int k = 0;
        while (k < n && a[k] == b[k])
        {
            k++;
        }

        return k;
    }

    /// <summary>
    /// Shortens a slot's context (and the decoder's) to <paramref name="keep"/> tokens; a paged decoder may keep fewer (a cut
    /// inside a shared block), so the slot's tokens follow the decoder's length.
    /// </summary>
    private void TruncateSlot(EngineSlot slot, int keep)
    {
        if (slot.Tokens.Count <= keep)
        {
            return;
        }

        if (keep == 0)
        {
            _decoder.Reset(slot.Index);
        }
        else
        {
            _decoder.Truncate(slot.Index, keep);
            keep = _decoder.Length(slot.Index);
        }

        slot.Tokens.RemoveRange(keep, slot.Tokens.Count - keep);
        int blocks = Paged ? keep / _decoder.KvBlockSize : 0;
        if (slot.BlockHashes.Count > blocks)
        {
            slot.BlockHashes.RemoveRange(blocks, slot.BlockHashes.Count - blocks);
        }
    }

    /// <summary>What is left of a step's capacity while its batch is being assembled.</summary>
    private struct StepBudget
    {
        /// <summary>Tokens the batch may still hold.</summary>
        public int Tokens;

        /// <summary>Logits rows the decoder may still return.</summary>
        public int LogitsRows;

        /// <summary>Free KV blocks (only meaningful with a paged cache).</summary>
        public int KvBlocks;

        /// <summary>Free blocks of the window-sized caches' pool (<see cref="int.MaxValue"/> without one).</summary>
        public int WindowBlocks;
    }

    /// <summary>
    /// The token budget of the next step: <see cref="EngineOptions.BatchTokensPerSequence"/> rows per sequence holding a slot,
    /// within <see cref="EngineOptions.MinBatchTokens"/> and the full budget. Few sequences: a wave of prompts is prefilled in
    /// smaller steps and its first prompts stream sooner; many: full steps, whose larger GEMMs prefill more rows per second.
    /// </summary>
    private int StepTokens() => LatencyBound(AdaptiveStepTokens());

    /// <summary>
    /// With <see cref="EngineOptions.MaxInterTokenLatency"/>, while some sequence decodes: the most rows (at most <paramref name="tokens"/>)
    /// whose step the measured prices predict within the target (<see cref="PredictedStepMs"/>), rounded down to whole token tiles, but
    /// never fewer than the decode rows plus <see cref="LatencyFloorPromptRows"/> prompt rows (prompts must progress even where the decode
    /// rows alone take the target), and never fewer than let the waiting prompt rows enter within 1 / <see cref="LatencyPromptPaceDivisor"/>
    /// of a generation (#1685: the target is <see cref="EngineOptions.MaxStepStretch"/> times the decode-only step where no
    /// <see cref="EngineOptions.MaxInterTokenLatency"/> is set). Where the target leaves less, the steps exceed it rather than let prompts fall behind (#1555: the closed loop's
    /// throughput and TTFT collapsed while the ITL kept the target). Steps without a decoding sequence (a wave of prompts on an idle engine) are not bounded: no stream waits
    /// for them. Without measured prices (the first steps of an engine) nothing is bounded either.
    /// </summary>
    private int LatencyBound(int tokens)
    {
        _latencyBound = false;
        double stretch = StepStretch;
        bool absolute = _opt.MaxInterTokenLatency is { } t && t > TimeSpan.Zero;
        if ((!absolute && stretch <= 0) || !_cost.Warm)
        {
            return tokens;
        }

        int decodeRows = 0, prefilling = 0;
        long waiting = 0, maxTokens = 0;
        foreach (var s in _active)
        {
            if (Decodes(s))
            {
                decodeRows++;
            }
            else if (s.Prefilling)
            {
                prefilling++;
                waiting += s.Prompt.Length - s.PromptPos;
                maxTokens += s.MaxTokens;
            }
        }

        if (decodeRows == 0)
        {
            return tokens;
        }

        // The target: MaxInterTokenLatency where set, else MaxStepStretch times the decode-only step of these decode rows (#1685).
        double ms;
        if (absolute)
        {
            ms = _opt.MaxInterTokenLatency!.Value.TotalMilliseconds;
        }
        else if (_rowCost.DecodeOnlyMs(decodeRows) is { } decodeMs)
        {
            ms = stretch * decodeMs;
        }
        else
        {
            return tokens;
        }

        if (PredictedStepMs(decodeRows, tokens) <= ms)
        {
            return tokens;
        }

        // Batch-invariant decoders: two whole runs, so a prompt's last rows fit one chunk (WholeRunChunk). Prompts keep pace (#1555): the
        // waiting prompt rows enter within 1 / LatencyPromptPaceDivisor of a generation (the finished requests' mean tokens, before any
        // finished the waiting requests' token limits), else prefilling streams sit idle while others decode (a target at or below the
        // decode-only step starved Qwen3.8-27B's prompts to 16 rows per step: 0.2-0.37x the default throughput, TTFT up to 83 s).
        double generation = _paceRequests > 0 ? _paceGenerated / _paceRequests : prefilling > 0 ? (double)maxTokens / prefilling : 0;
        int pace = generation > 0 ? (int)Math.Min(int.MaxValue / 2, Math.Ceiling(waiting / Math.Max(1, generation / PaceDivisor))) : 0;
        int granule = Math.Max(1, _opt.BatchTokensGranule);
        int minimum = Math.Max(LatencyFloorPromptRows, 2 * _minPromptRun);
        int floor = decodeRows + Math.Max(minimum, pace);
        if (pace > minimum && floor > (_tileEdges ? granule / 2 : granule))
        {
            // Whole token tiles: the rows of a started tile cost little more than the tile (with tile edges also the first tile above
            // the decode-sized GEMMs' half tile, #1777).
            floor = (int)Math.Min(int.MaxValue / 2, ((long)floor + granule - 1) / granule * granule);
        }

        floor = Math.Min(tokens, floor);
        int lo = floor, hi = tokens;
        while (lo < hi)
        {
            int mid = lo + (hi - lo + 1) / 2;
            if (PredictedStepMs(decodeRows, mid) <= ms)
            {
                lo = mid;
            }
            else
            {
                hi = mid - 1;
            }
        }

        // Whole token tiles where the bound spans one: a prompt-sized GEMM pays for the tile it starts. With tile edges (#1777) a bound
        // inside the first tile stops at half a tile, the most rows the decode-sized GEMMs take (Qwen3.8-27B Q4_K_M on Vulkan: 4 + 60
        // rows 51 ms, 4 + 92 rows 75 ms, 4 + 124 rows 78 ms).
        if (lo >= granule)
        {
            lo = Math.Max(floor, lo / granule * granule);
        }
        else if (_tileEdges && lo > granule / 2 && decodeRows < granule / 2)
        {
            lo = Math.Max(floor, granule / 2);
        }

        _latencyBound = lo < tokens;
        _latencyPredictedMs = PredictedStepMs(decodeRows, lo);
        _latencyTargetMs = ms;
        _latencyFloor = floor;
        return lo;
    }

    /// <summary>
    /// Predicted milliseconds of a step of <paramref name="rows"/> rows, <paramref name="decodeRows"/> of them decode rows, on this engine's
    /// measured prices: the decode-only step of those rows plus what the prompt rows added on the prompt-bearing steps seen
    /// (<see cref="PromptRowCost"/>), else (too few such steps yet) the step cost fit. Not the token-tile fit (#1555): it is fitted on steps of
    /// at least one tile only, so under a tight bound it kept the price of the first large steps and over-predicted the small ones 2.3x.
    /// </summary>
    private double PredictedStepMs(int decodeRows, int rows)
    {
        return _rowCost.StepMs(decodeRows, Math.Max(0, rows - decodeRows)) ?? _cost.StepMs(rows);
    }

    /// <summary>The relative step bound in effect (<see cref="EngineOptions.MaxStepStretch"/> or its process override; 0: off).</summary>
    private double StepStretch => DiagnosticSwitches.StepStretch ?? _opt.MaxStepStretch;

    /// <summary>The prompt-pace divisor in effect (<see cref="LatencyPromptPaceDivisor"/> or its process override).</summary>
    private static int PaceDivisor => DiagnosticSwitches.StepPaceDivisor ?? LatencyPromptPaceDivisor;

    /// <summary>Whether <see cref="LatencyBound"/> may cut steps (an absolute or a relative target), so the step prices are learnt.</summary>
    private bool LatencyBounded => (_opt.MaxInterTokenLatency is { } t && t > TimeSpan.Zero) || StepStretch > 0;

    /// <summary>The adaptive token budget of the next step, before <see cref="LatencyBound"/>.</summary>
    private int AdaptiveStepTokens()
    {
        if (_minBudget >= _budget)
        {
            return _budget;
        }

        // The floor policy (EngineOptions.StepFloor, SHARPLIGHT_STEP_FLOOR_WAVES): while some sequence decodes, no floor (Waves), the
        // whole budget (Full), or the floor as in a wave (Always).
        var policy = DiagnosticSwitches.StepFloor ?? _opt.StepFloor;
        bool decoding = policy != StepFloorPolicy.Always && _active.Exists(Decodes);
        if (decoding && policy == StepFloorPolicy.Full)
        {
            return _budget;
        }

        // The oldest prompt still prefilling may always take a whole step: a lone long prompt keeps the full budget, only prompts
        // that compete with each other are spread over smaller steps.
        long oldest = 0;
        foreach (var s in _active)
        {
            if (s.Replay is { } replay)
            {
                oldest = replay.Length - s.ReplayPos;
                break;
            }

            if (s.Prefilling)
            {
                oldest = s.Prompt.Length - s.PromptPos;
                break;
            }
        }

        // The load is the number of sequences holding a slot, held for a while when it drops (by one per step): a group of streams that
        // finished together is replaced by new requests over the next few steps, which should not see the budget of a light load.
        // (After a pause, e.g. an idle engine, the load starts over.)
        long now = Stopwatch.GetTimestamp();
        _load = Stopwatch.GetElapsedTime(_loadTimestamp, now) > LoadHoldTime ? _active.Count : Math.Max(_active.Count, _load - 1);
        _loadTimestamp = now;
        long rows = Math.Max((long)_load * PromptRowsPerSequence(decoding), _active.Count + oldest);
        // Whole token tiles: a prompt-sized GEMM's time follows its count of token tiles, so a budget inside a tile is rounded up.
        long granule = Math.Max(1, _opt.BatchTokensGranule);
        rows = (rows + granule - 1) / granule * granule;
        return (int)Math.Clamp(rows, decoding ? Math.Min(granule, _budget) : _minBudget, _budget);
    }

    /// <summary>
    /// Rows per sequence holding a slot of the next step's budget: <see cref="EngineOptions.BatchTokensPerSequence"/>, or while some
    /// sequence decodes <see cref="EngineOptions.SmallChunkRowsPerSequence"/> when the measured prices say prompt rows cost less per row
    /// in such smaller chunks (<see cref="TileStepCost.PrefersSmallChunks"/>; <see cref="EngineOptions.PricedPromptChunks"/>).
    /// </summary>
    private int PromptRowsPerSequence(bool decoding)
    {
        int large = Math.Max(1, DiagnosticSwitches.BatchTokensPerSequence ?? _opt.BatchTokensPerSequence);
        _smallChunks = false;
        if (!decoding || _tiles is null || !_opt.PricedPromptChunks)
        {
            return large;
        }

        int small = Math.Max(1, Math.Min(large, _opt.SmallChunkRowsPerSequence));
        _smallChunks = _tiles.PrefersSmallChunks((int)Math.Min((long)_load * small, _budget), (int)Math.Min((long)_load * large, _budget));
        return _smallChunks ? small : large;
    }

    /// <summary>Whether the sequence decodes in the next step: its prompt and replay are done and no wave holds it.</summary>
    private static bool Decodes(EngineSequence s) => !s.Prefilling && s.Replay is null && !s.WaveHeld;

    /// <summary>The wave hold in effect (<see cref="EngineOptions.MaxWaveHold"/> or its process override; null: off).</summary>
    private TimeSpan? WaveHold => (DiagnosticSwitches.WaveHold ?? _opt.MaxWaveHold) is { } t && t > TimeSpan.Zero ? t : null;

    /// <summary>
    /// Wave hold (<see cref="EngineOptions.MaxWaveHold"/>, #1763), before each step: a wave begins when prompts are prefilled and nobody
    /// decodes (an idle engine's burst; prompts admitted while it lasts join it). While it lasts, a sequence whose prompt is done (its first
    /// token is out) is held from decoding. The wave ends, and its held sequences decode together, when no prompt is left, when it has lasted
    /// the hold, or when the prompt rows still waiting would, at the engine's measured step prices (<see cref="StepCostModel"/>), make it last
    /// longer.
    /// </summary>
    private void UpdateWaveHold()
    {
        if (WaveHold is not { } hold)
        {
            if (_waveStart != 0)
            {
                ReleaseWave();
            }

            return;
        }

        bool decoding = false;
        long waiting = 0;
        foreach (var s in _active)
        {
            decoding |= Decodes(s);
            waiting += s.Prefilling && s.Replay is null ? s.Prompt.Length - s.PromptPos : 0;
        }

        long now = Stopwatch.GetTimestamp();
        if (_waveStart == 0)
        {
            if (decoding || waiting == 0)
            {
                return;
            }

            _waveStart = now;
            return;
        }

        // Sequences whose prompt finished in the last step join the hold (counted anew: held sequences may have been cancelled).
        _waveHeld = 0;
        foreach (var s in _active)
        {
            if (!s.Prefilling && s.Replay is null)
            {
                s.WaveHeld = true;
                _waveHeld++;
            }
        }

        // The rest of the wave's prefill at the measured step prices, in whole steps of the full budget (not the wave's own rate so far: its
        // first step may be a few rows of prompts that hit the prefix cache, whose fixed price would predict the rest many times too long).
        double elapsed = Stopwatch.GetElapsedTime(_waveStart, now).TotalMilliseconds;
        double rest = 0;
        if (_cost.Warm && waiting > 0)
        {
            int rows = (int)Math.Min(_budget, waiting);
            rest = Math.Ceiling((double)waiting / rows) * _cost.StepMs(rows);
        }

        if (waiting == 0 || elapsed + rest > hold.TotalMilliseconds)
        {
            ReleaseWave();
        }
    }

    /// <summary>Ends the wave: its held sequences decode from this step on.</summary>
    private void ReleaseWave()
    {
        foreach (var s in _active)
        {
            s.WaveHeld = false;
        }

        _waveHeld = 0;
        _waveStart = 0;
    }

    private void StepOnce()
    {
        if (_diffusion is not null)
        {
            StepDiffusion(_diffusion);
            return;
        }

        long stepStart = Stopwatch.GetTimestamp();
        _inputs.Clear();
        _stepSeqs.Clear();
        _stepBaseLength.Clear();
        _stepReplay.Clear();
        UpdateWaveHold();
        if (_speculator is not null)
        {
            ProposeDrafts();
        }

        int stepTokens = StepTokens();
        EncodeMedia();
        var budget = new StepBudget { Tokens = stepTokens, LogitsRows = _decoder.MaxLogitsRows };
        (budget.KvBlocks, budget.WindowBlocks) = EnsureKvBlocksForDecode();
        ScheduleDecode(ref budget);
        ScheduleReplay(ref budget);
        ScheduleChunkedPrefill(ref budget);

        if (_inputs.Count == 0 && _waveHeld > 0)
        {
            // The wave's prompts cannot progress (e.g. waiting for KV blocks): its held sequences decode instead.
            ReleaseWave();
            return;
        }

        if (_inputs.Count == 0)
        {
            FlushEmits();
            // Paged cache: every running sequence waits for blocks the others hold; the newest gives its blocks back.
            if (Paged && _active.Count > 1)
            {
                PreemptNewest(main: true, window: true);
            }

            return;
        }

        // A draft head reads the target's hidden states, while speculation is on (small batches).
        bool observe = _speculator is { UsesHiddenStates: true } && _active.Count <= _opt.SpeculationMaxBatch;
        bool sinks = StepHasHiddenSinks();
        if (_speculator is { UsesHiddenStates: true } || sinks || _sinkCapture)
        {
            _decoder.CaptureHiddenStates = observe || sinks;
            _sinkCapture = sinks;
        }

        long t0 = Stopwatch.GetTimestamp();
        _stepViews.Advance();
        var results = _stepViews.Guard(PrepareDeviceSampling()
            ? _deviceSampler!.Step(_inputs, _deviceRows, _sampledTokens, _sampledLogprobs)
            : _decoder.Step(_inputs));
        var elapsed = (_decoder as ISimulatedStepTime)?.LastStepTime ?? Stopwatch.GetElapsedTime(t0);
        Metrics.Step(stepTokens - budget.Tokens, _inputs.Count, elapsed);
        if (_tiles is not null)
        {
            // Where step shapes repeat (shape buckets), a new shape's recording is a cost of the shape, not of its rows: the tile prices
            // take it out (as StepShapePrice does) and count the pad rows the step ran (#674). Without buckets most prompt steps are new
            // shapes, so the recording stays in their price (benchmarks.md §113.2). Steps still far slower than the linear estimate (a
            // shared device) would distort the prices.
            var multi = _decoder as MultiSequenceDecoder;
            var timings = multi?.LastStepPhases.Segments ?? default;
            double ms = elapsed.TotalMilliseconds;
            if (multi is { BucketsStepShapes: true } && timings.Recorded)
            {
                ms = Math.Max(ms - timings.RecordMs, 0.05 * ms);
            }

            if (!(_cost.Seen > 16 && ms > 3 * _cost.StepMs(stepTokens - budget.Tokens) + 1))
            {
                var (decodeRows, promptRows, _) = ProfileRows();
                _tiles.Observe(decodeRows, promptRows, ms, multi?.LastPadRows ?? 0);
            }
        }

        if (LatencyBounded)
        {
            // The first run of a bucketed step shape (its recording) is no price of its rows; without buckets most prompt steps are new
            // shapes, so their time counts as it is.
            var multi = _decoder as MultiSequenceDecoder;
            bool recorded = multi is { BucketsStepShapes: true } && multi.LastStepPhases.Segments.Recorded;
            var (decodeRows, promptRows, _) = ProfileRows();
            _rowCost.Observe(decodeRows, promptRows > 0 ? promptRows + (multi?.LastPadRows ?? 0) : 0, elapsed.TotalMilliseconds, recorded);
        }

        _cost.Observe(stepTokens - budget.Tokens, elapsed.TotalMilliseconds);
        if (_shapePrice is not null && _decoder is MultiSequenceDecoder stepped)
        {
            _shapePrice.Observe(stepped.LastRunRows, elapsed.TotalMilliseconds, stepped.LastStepPhases.Segments);
        }

        if (DiagnosticSwitches.SchedulerTrace)
        {
            TraceStep(elapsed, stepTokens - budget.Tokens);
        }

        long processStart = Stopwatch.GetTimestamp();
        var profileRows = _profiler is null ? default : ProfileRows();
        if (sinks)
        {
            // Before the results are processed: a sequence that samples its stop token now still gets the rows it fed.
            DeliverHiddenStates();
        }

        ProcessResults(results);
        if (observe)
        {
            ObserveHiddenStates();
        }

        UpdateKvGauges();
        if (_deferEmits)
        {
            foreach (var s in _stepSeqs)
            {
                if (s.PendingEmits.Count > 0 && (_emitPending.Count == 0 || _emitPending[^1] != s))
                {
                    _emitPending.Add(s);
                }
            }
        }

        if (_profiler is not null)
        {
            _profiler.Write(stepStart, profileRows.Decode, profileRows.Prompt, profileRows.PromptInputs, _active.Count, Stopwatch.GetElapsedTime(stepStart, t0).TotalMilliseconds,
                (_decoder as MultiSequenceDecoder)?.LastStepPhases ?? new StepPhaseTimes(0, 0, elapsed.TotalMilliseconds, 0, default),
                Stopwatch.GetElapsedTime(processStart).TotalMilliseconds, (_decoder as MultiSequenceDecoder)?.LastPadRows ?? 0, _shapePrice);
        }
    }

    /// <summary>The decode rows, prompt rows and prompt inputs of the step being processed (<see cref="StepProfiler"/>).</summary>
    private (int Decode, int Prompt, int PromptInputs) ProfileRows()
    {
        int decode = 0;
        int prompt = 0;
        int promptInputs = 0;
        for (int i = 0; i < _inputs.Count; i++)
        {
            int n = _inputs[i].Tokens.Length;
            if (_stepReplay[i] || _stepSeqs[i].Prefilling)
            {
                prompt += n;
                promptInputs++;
            }
            else
            {
                decode += n;
            }
        }

        return (decode, prompt, promptInputs);
    }

    /// <summary>Writes one line about the step that just ran (<see cref="DiagnosticSwitches.SchedulerTrace"/>).</summary>
    private void TraceStep(TimeSpan elapsed, int rows)
    {
        var sb = new System.Text.StringBuilder();
        int decode = 0;
        for (int i = 0; i < _inputs.Count; i++)
        {
            var s = _stepSeqs[i];
            int n = _inputs[i].Tokens.Length;
            if (_stepReplay[i])
            {
                sb.Append($" R{s.Id}:{n}");
            }
            else if (s.Prefilling)
            {
                sb.Append($" P{s.Id}@{s.PromptPos}+{n}/{s.Prompt.Length}{s.TraceClip}");
            }
            else
            {
                decode += n;
            }
        }

        if (_heldRows > 0 && _tiles is not null)
        {
            sb.Append(System.Globalization.CultureInfo.InvariantCulture, $" held<={_heldRows} (tile {_tiles.TileMs:F2} ms, row {_tiles.RowMs:F4} ms)");
        }

        if (_smallChunks)
        {
            sb.Append(" small");
        }

        if (_waveHeld > 0)
        {
            sb.Append(System.Globalization.CultureInfo.InvariantCulture, $" wave-held {_waveHeld} ({Stopwatch.GetElapsedTime(_waveStart).TotalMilliseconds:F0} ms)");
        }

        if (_latencyBound)
        {
            sb.Append(System.Globalization.CultureInfo.InvariantCulture, $" itl-bound (predicted {_latencyPredictedMs:F2} ms, target {_latencyTargetMs:F2} ms, floor {_latencyFloor}, tile {_rowCost.TileMs:F2} ms)");
        }

        Console.Error.WriteLine($"[sched] {elapsed.TotalMilliseconds,7:F2} ms rows {rows,5} decode {decode,3} active {_active.Count,3}{sb}");
    }

    /// <summary>
    /// Masked diffusion: one denoising pass over every running sequence (their spans start as mask tokens at admission), then the tokens of
    /// newly completed blocks are committed like sampled tokens (stop tokens, stop strings, streaming).
    /// </summary>
    private void StepDiffusion(DiffusionBatchDecoder decoder)
    {
        _stepSeqs.Clear();
        _diffusionBatch.Clear();
        int rows = 0;
        foreach (var s in _active)
        {
            s.Diffusion ??= new DiffusionSequence(s.Prompt, s.MaxTokens, s.Request.TextDiffusion ?? DefaultDiffusion, decoder.MaskToken, decoder.ShiftLogits);
            s.PromptPos = s.Prompt.Length;
            _stepSeqs.Add(s);
            _diffusionBatch.Add(s.Diffusion);
            rows += s.Diffusion.Tokens.Length;
        }

        long t0 = Stopwatch.GetTimestamp();
        var logits = decoder.Denoise(_diffusionBatch);
        Metrics.Step(rows, _diffusionBatch.Count, Stopwatch.GetElapsedTime(t0));
        int vocab = decoder.VocabSize;
        if (_diffusionBatch.Count >= ParallelSamplingThreshold)
        {
            Parallel.For(0, _diffusionBatch.Count, i => _diffusionBatch[i].Apply(logits[i], vocab));
        }
        else
        {
            for (int i = 0; i < _diffusionBatch.Count; i++)
            {
                _diffusionBatch[i].Apply(logits[i], vocab);
            }
        }

        for (int i = 0; i < _stepSeqs.Count; i++)
        {
            var s = _stepSeqs[i];
            var sequence = _diffusionBatch[i];
            _queue.Charge(s.Request.Tenant, sequence.Tokens.Length);
            try
            {
                // Generated counts the committed tokens; each final token is committed as if it had been sampled after the ones before it.
                while (s.Finished == 0 && s.Generated < sequence.Final)
                {
                    if (Commit(s, sequence.Generated.Span[s.Generated], null, s.Prompt.Length + s.Generated) is { } e)
                    {
                        Complete(s, e.Reason, null, e.StopSequence, flush: e.Flush);
                    }
                }
            }
            catch (Exception ex)
            {
                Complete(s, FinishReason.Error, ex.Message, null);
            }
        }
    }

    /// <summary>
    /// Hands the speculator the rows each input kept (all fed rows, or for a verified input the pending token plus the accepted
    /// drafts) with their hidden states and the token that follows each row.
    /// </summary>
    private void ObserveHiddenStates()
    {
        for (int i = 0; i < _inputs.Count; i++)
        {
            var s = _stepSeqs[i];
            if (s.Finished != 0 || s.Slot is not { } slot)
            {
                continue;
            }

            var input = _inputs[i];
            int rows = input.OutputRows;
            int kept = rows > 1 ? 1 + _outcomes[i].Accepted : input.Tokens.Length;
            int start = slot.Tokens.Count - kept;
            if (kept <= 0 || start < 0)
            {
                continue;
            }

            if (_observeTokens.Length < kept)
            {
                _observeTokens = new int[Math.Max(kept, 2 * _observeTokens.Length)];
            }

            for (int j = 0; j < kept; j++)
            {
                int p = start + j + 1;
                _observeTokens[j] = p < slot.Tokens.Count ? slot.Tokens[p] : NextInputToken(s);
            }

            var successors = _observeTokens.AsSpan(0, kept);
            if (!_speculator!.TryObserveOnDevice(slot.Index, start, successors, _decoder, i))
            {
                _speculator.Observe(slot.Index, start, successors, _stepViews.Guard(_decoder.HiddenStates(i, kept)).Span);
            }
        }
    }

    /// <summary>Whether a sequence of this step wants its hidden states (<see cref="GenerationRequest.HiddenStates"/>).</summary>
    private bool StepHasHiddenSinks()
    {
        if (_decoder.HiddenSize == 0)
        {
            return false;
        }

        foreach (var s in _stepSeqs)
        {
            if (s.Request.HiddenStates is not null)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Hands each sequence with a <see cref="GenerationRequest.HiddenStates"/> sink the rows it fed at and after its prompt (or all its rows, prompt included,
    /// <see cref="IHiddenStateSink.IncludesPrompt"/>; all of them: a speculative input's
    /// rejected drafts are overwritten by later rows or cut by <see cref="IHiddenStateSink.Complete"/>).
    /// </summary>
    private void DeliverHiddenStates()
    {
        int width = _decoder.HiddenSize;
        for (int i = 0; i < _inputs.Count; i++)
        {
            var s = _stepSeqs[i];
            if (s.Request.HiddenStates is not { } sink || s.Finished != 0)
            {
                continue;
            }

            var tokens = _inputs[i].Tokens.Span;
            int start = _stepBaseLength[i];
            int skip = sink.IncludesPrompt ? 0 : Math.Max(0, s.Prompt.Length - start);
            if (skip >= tokens.Length)
            {
                continue;
            }

            var hidden = _stepViews.Guard(_decoder.HiddenStates(i, tokens.Length)).Span;
            try
            {
                sink.Rows(start + skip - (sink.IncludesPrompt ? 0 : s.Prompt.Length), tokens[skip..], hidden[(skip * width)..]);
            }
            catch
            {
                // Observers must not break the scheduler.
            }
        }
    }

    /// <summary>The token a sequence feeds next: replay, prompt, or the pending sampled token.</summary>
    private static int NextInputToken(EngineSequence s)
        => s.Replay is { } replay ? replay[s.ReplayPos] : s.Prefilling ? s.Prompt[s.PromptPos] : s.Pending;

    /// <summary>
    /// Decode first: the pending token (plus drafts) of every running sequence, rotating the start when the budget cannot cover
    /// all of them.
    /// </summary>
    private void ScheduleDecode(ref StepBudget budget)
    {
        int count = _active.Count;
        _rr = (_rr + 1) % Math.Max(1, count);
        for (int k = 0; k < count && budget.Tokens > 0 && budget.LogitsRows > 0; k++)
        {
            var s = _active[(k + _rr) % count];
            if (!Decodes(s))
            {
                continue;
            }

            int n = Math.Min(Math.Min(s.InputLength, budget.Tokens), budget.LogitsRows);
            int blocks = _decoder.KvBlocksNeeded(s.Slot!.Index, n);
            int windowBlocks = _decoder.KvWindowBlocksNeeded(s.Slot!.Index, n);
            if (blocks > budget.KvBlocks || windowBlocks > budget.WindowBlocks)
            {
                continue;
            }

            budget.KvBlocks -= blocks;
            budget.WindowBlocks -= windowBlocks;
            AddInput(s, new SequenceInput(s.Slot!.Index, s.Input.AsMemory(0, n), true, n, Speculative: n > 1));
            budget.Tokens -= n;
            budget.LogitsRows -= n;
        }
    }

    /// <summary>Preempted sequences recompute their context (no logits) before new prompts.</summary>
    private void ScheduleReplay(ref StepBudget budget)
    {
        foreach (var s in _active)
        {
            if (s.Replay is not { } replay || budget.Tokens <= 0)
            {
                continue;
            }

            if (CachesBlocks && s.ReplayHashes is { } rh)
            {
                // Blocks of the preempted context that are still cached come back without recomputation (taking cached free blocks).
                int free = _decoder.KvBlocksFree, windowFree = _decoder.KvWindowBlocksFree;
                s.ReplayPos += AttachCached(s, s.Slot!, replay, rh, s.ReplayPos, prompt: false, budget.KvBlocks, budget.WindowBlocks,
                    ReplayBlockLimit(s, replay.Length, rh));
                budget.KvBlocks -= free - _decoder.KvBlocksFree;
                budget.WindowBlocks -= windowFree - _decoder.KvWindowBlocksFree;
                if (s.ReplayPos == replay.Length)
                {
                    s.Replay = null;
                    s.ReplayHashes = null;
                    continue;
                }
            }

            int replayRoom = Math.Min(budget.Tokens, KvRoom(s.Slot!, budget));
            int chunk = Math.Min(Math.Min(_prefillChunk, replay.Length - s.ReplayPos), replayRoom);
            chunk = ClipToWholeMedia(s, s.ReplayPos, ReplayRunChunk(s, replay.Length, ClipToEncodedMedia(s, s.ReplayPos, chunk)), replayRoom);
            if (chunk <= 0)
            {
                continue;
            }

            budget.KvBlocks -= _decoder.KvBlocksNeeded(s.Slot!.Index, chunk);
            budget.WindowBlocks -= _decoder.KvWindowBlocksNeeded(s.Slot!.Index, chunk);
            AddInput(s, new SequenceInput(s.Slot!.Index, replay.AsMemory(s.ReplayPos, chunk), false), replay: true);
            budget.Tokens -= chunk;
        }
    }

    /// <summary>Chunked prefill of admitted prompts, oldest admission first, with what is left of the token budget.</summary>
    private void ScheduleChunkedPrefill(ref StepBudget budget)
    {
        int held = HoldRowsPastTile(ref budget);
        _heldRows = held;
        for (int i = 0; i < _active.Count; i++)
        {
            var s = _active[i];
            if (!s.Prefilling || s.Replay is not null || s.Leader is not null || budget.Tokens <= 0)
            {
                continue;
            }

            s.TraceClip = "";

            if (CachesBlocks && !s.Request.BypassPrefixCache && s.PromptHashes is { } hashes)
            {
                // Blocks published since admission (another prompt computed them meanwhile) are attached mid-prompt.
                int free = _decoder.KvBlocksFree, windowFree = _decoder.KvWindowBlocksFree;
                int added = AttachCached(s, s.Slot!, s.Prompt, hashes, s.PromptPos, prompt: true, budget.KvBlocks, budget.WindowBlocks);
                budget.KvBlocks -= free - _decoder.KvBlocksFree;
                budget.WindowBlocks -= windowFree - _decoder.KvWindowBlocksFree;
                if (added > 0)
                {
                    s.TraceClip = $" attach{added}";
                    Metrics.CachedLater(added, s.Cached == 0);
                    s.PromptPos += added;
                    s.Cached += added;
                }
            }

            int rest = s.Prompt.Length - s.PromptPos;
            int room = KvRoom(s.Slot!, budget);
            int chunk = Math.Min(Math.Min(Math.Min(_prefillChunk, rest), budget.Tokens), room);
            bool budgetCut = chunk == budget.Tokens && chunk < rest && rest <= Math.Min(_prefillChunk, room);
            chunk = ClipPrefillChunk(s, chunk);
            // A latency-bounded step (#1685) also takes a short rest (at most half the chunk): its own prompt step would cost the running
            // streams another prompt-bearing gap and the prompt another step without decoding, for little prompt work.
            if (held == 0 && budgetCut && chunk < rest && (TakesWholeRest(i, chunk, rest) || (_latencyBound && rest - chunk <= chunk / 2 && RestRidesThisStep(chunk, rest))))
            {
                chunk = rest;
                s.TraceClip += " whole";
            }

            chunk = WholeRunChunk(s, ClipToEncodedMedia(s, s.PromptPos, chunk), budget.LogitsRows > 0);
            chunk = ClipToWholeMedia(s, s.PromptPos, chunk, Math.Min(budget.Tokens, room));
            if (chunk <= 0)
            {
                continue;
            }

            bool last = s.PromptPos + chunk == s.Prompt.Length;
            if (last && budget.LogitsRows <= 0)
            {
                // The final chunk needs a logits row; stop one token short and finish next step.
                chunk--;
                last = false;
                if (chunk == 0)
                {
                    continue;
                }
            }

            budget.KvBlocks -= _decoder.KvBlocksNeeded(s.Slot!.Index, chunk);
            budget.WindowBlocks -= _decoder.KvWindowBlocksNeeded(s.Slot!.Index, chunk);
            int insideRows = InsideSnapshotRows(s, chunk);
            AddInput(s, new SequenceInput(s.Slot!.Index, s.Prompt.AsMemory(s.PromptPos, chunk), last)
            {
                StateSnapshotRows = insideRows, SpeculativeSnapshot = insideRows > 0 && BranchOnly(s, s.PromptPos + insideRows),
            });
            budget.Tokens -= chunk;
            budget.LogitsRows -= last ? 1 : 0;
        }

        // The rows held back stay unused (the step's row count is the budget it spent).
        budget.Tokens += held;
    }

    /// <summary>
    /// Batch-invariant decoders (<see cref="IBatchDecoder.MinPromptRunRows"/>, #1473): a prompt chunk of <paramref name="chunk"/> rows becomes
    /// one of at least <see cref="_minPromptRun"/> rows that also leaves at least that many (or none) for later steps, or 0 (the prompt waits
    /// for a step with room) — unless the rest of the prompt is shorter, which runs on the short-run attention form however it is cut. A
    /// final chunk without a logits row (<paramref name="logitsRow"/> false) stops a whole run short instead of one token. So each prompt row
    /// takes the attention form it takes when the prompt is computed alone in one run, whatever other requests fill the step's budget.
    /// </summary>
    private int WholeRunChunk(EngineSequence s, int chunk, bool logitsRow)
    {
        int rest = s.Prompt.Length - s.PromptPos;
        if (_minPromptRun == 0 || chunk <= 0 || rest < _minPromptRun || (chunk >= rest && logitsRow))
        {
            return chunk;
        }

        int whole = Math.Min(chunk, rest - _minPromptRun);
        if (whole < _minPromptRun)
        {
            s.TraceClip += " run-wait";
            return 0;
        }

        if (whole < chunk)
        {
            s.TraceClip += " run";
        }

        return whole;
    }

    /// <summary>
    /// Batch-invariant decoders (<see cref="WholeRunChunk"/>, #1530): a replay chunk of <paramref name="chunk"/> rows of a preempted context of
    /// <paramref name="length"/> tokens (prompt, then generated tokens) that computes each row in the attention form it had before the
    /// preemption. The rows of a prompt of at least <see cref="_minPromptRun"/> tokens took flash attention in runs of at least that many
    /// rows: the replay keeps that rule up to the prompt's end (or the context's, for a sequence preempted while prefilling) and never runs
    /// across it. A shorter prompt's rows and the generated tokens (decode rows) took split-K decoding, whose result does not depend on how
    /// the rows are cut into runs: the replay feeds them in runs of fewer than <see cref="_minPromptRun"/> rows. Returns 0 when this step
    /// has no room for a whole run (the replay waits).
    /// </summary>
    private int ReplayRunChunk(EngineSequence s, int length, int chunk)
    {
        if (_minPromptRun == 0 || chunk <= 0)
        {
            return chunk;
        }

        int promptRows = Math.Min(s.Prompt.Length, length);
        if (s.Prompt.Length < _minPromptRun || s.ReplayPos >= promptRows)
        {
            return Math.Min(chunk, _minPromptRun - 1);
        }

        int rest = promptRows - s.ReplayPos;
        if (chunk >= rest)
        {
            // A rest shorter than a run only follows cached blocks that did not leave a whole run (ReplayBlockLimit), so it is unavoidable.
            return rest;
        }

        int whole = Math.Min(chunk, rest - _minPromptRun);
        return whole < _minPromptRun ? 0 : whole;
    }

    /// <summary>
    /// Blocks (counted from the context's start) a preempted context of <paramref name="length"/> tokens may attach from the cache before
    /// it recomputes the rest: on a batch-invariant decoder (<see cref="ReplayRunChunk"/>) not so many that fewer than
    /// <see cref="_minPromptRun"/> flash-attention prompt rows are left to compute, which no run could recompute in their form.
    /// </summary>
    private int ReplayBlockLimit(EngineSequence s, int length, List<UInt128> hashes)
    {
        int promptRows = Math.Min(s.Prompt.Length, length);
        int bs = _decoder.KvBlockSize;
        if (_minPromptRun == 0 || promptRows < _minPromptRun || bs <= 0 || s.ReplayPos >= promptRows || s.ReplayPos % bs != 0)
        {
            return int.MaxValue;
        }

        int first = s.ReplayPos / bs;
        if (first >= hashes.Count)
        {
            return int.MaxValue;
        }

        int end = (first + _decoder.FindKvBlocks(CollectionsMarshal.AsSpan(hashes)[first..], out _)) * bs;
        return end > promptRows - _minPromptRun && end < promptRows ? Math.Max(first, (promptRows - _minPromptRun) / bs) : int.MaxValue;
    }

    /// <summary>Hash of the <see cref="WithAttentionForm"/> key: the rows it covers were computed on split-K decoding.</summary>
    private static readonly UInt128 SplitKRowsKey = new(0x5348_4C49_5452_4F57, 0x5350_4C49_544B_0473);

    /// <summary>
    /// Batch-invariant decoders (<see cref="WholeRunChunk"/>): a context row's KV depends on the attention form that computed it (flash
    /// attention for the rows of a prompt of at least <see cref="_minPromptRun"/> tokens, split-K decoding for a shorter prompt's rows and
    /// every decode row), so a cached or reused row may only serve a prompt that computes it in the same form alone. A prefix-cache key
    /// over the split-K rows (from the prompt's end on, or from row 0 for a short prompt) keeps them apart: in the block hashes
    /// (<see cref="KvBlockHash"/>) and in a slot's reusable context (<see cref="SameContentUntil"/>). Without the rule the content is unchanged.
    /// </summary>
    private IReadOnlyList<PromptContentKey> WithAttentionForm(IReadOnlyList<PromptContentKey> content, int promptLength)
    {
        if (_minPromptRun == 0)
        {
            return content;
        }

        int start = promptLength >= _minPromptRun ? promptLength : 0;
        return [.. content, new PromptContentKey(start, (1 << 30) - start, SplitKRowsKey)];
    }

    /// <summary>
    /// Rows at the end of a prompt of <paramref name="length"/> tokens that are computed even when a slot's context or cached blocks hold
    /// them: the last row (its logits), and on a batch-invariant decoder a whole run (<see cref="WholeRunChunk"/>).
    /// </summary>
    private int ComputedPromptRows(int length) => _minPromptRun > 0 && length >= _minPromptRun ? _minPromptRun : 1;

    /// <summary>Rows of the inputs scheduled so far in this step, and whether one of them is a decode row.</summary>
    private (int Rows, bool Decodes) ScheduledRows()
    {
        int rows = 0;
        bool decodes = false;
        for (int i = 0; i < _inputs.Count; i++)
        {
            rows += _inputs[i].Tokens.Length;
            decodes |= !_stepReplay[i] && !_stepSeqs[i].Prefilling;
        }

        return (rows, decodes);
    }

    /// <summary>
    /// Holds back the prompt rows that would make the step start another token tile (<see cref="EngineOptions.BatchTokensGranule"/>) when
    /// every waiting prompt row fits the step, at most <see cref="TileStepCost.HeldMaxRows"/> rows end past the tile, the step decodes
    /// (the held rows join a later step's decode rows) and the measured prices say the tile costs more than those rows will in a later
    /// step (<see cref="TileStepCost"/>). Returns the rows taken from the budget.
    /// </summary>
    private int HoldRowsPastTile(ref StepBudget budget)
    {
        if (_tiles is null || budget.Tokens <= 0 || SnapshotsState)
        {
            return 0;
        }

        long prompt = 0;
        foreach (var s in _active)
        {
            if (s.Prefilling && s.Replay is null && s.Leader is null)
            {
                prompt += Math.Min(_prefillChunk, s.Prompt.Length - s.PromptPos);
            }
        }

        var (scheduled, decodes) = ScheduledRows();
        if (prompt == 0 || prompt >= budget.Tokens || !decodes)
        {
            return 0;
        }

        int rows = scheduled + (int)prompt;
        int over = rows % _tiles.TileRows;
        if (rows < _tiles.TileRows || over == 0 || over > _tiles.HeldMaxRows || over >= prompt
            || !_tiles.Moves(rows, over))
        {
            return 0;
        }

        int held = budget.Tokens - ((int)prompt - over);
        budget.Tokens -= held;
        return held;
    }

    /// <summary>
    /// Latency-bounded steps with tile edges (<see cref="EngineOptions.TileEdgeSteps"/>, #1777): whether a prompt's short rest, cut off this
    /// step's chunk of <paramref name="chunk"/> of its <paramref name="rest"/> rows, costs no more in this step (with the token tiles it
    /// starts) than in a later step beside the same decode rows (with that step's fixed price for prompt rows; <see cref="PromptRowCost"/>).
    /// Without tile edges, or before the prices are fitted, true (#1685's rule: the rest rides along).
    /// </summary>
    private bool RestRidesThisStep(int chunk, int rest)
    {
        if (!_tileEdges)
        {
            return true;
        }

        int decodeRows = 0, rows = 0;
        for (int i = 0; i < _inputs.Count; i++)
        {
            rows += _inputs[i].Tokens.Length;
            decodeRows += !_stepReplay[i] && !_stepSeqs[i].Prefilling ? _inputs[i].Tokens.Length : 0;
        }

        int left = rest - chunk;
        rows += chunk;
        if (_rowCost.StepMs(decodeRows, rows - decodeRows) is not { } now || _rowCost.StepMs(decodeRows, rows + left - decodeRows) is not { } whole
            || _rowCost.StepMs(decodeRows, left) is not { } later || _rowCost.DecodeOnlyMs(Math.Max(1, decodeRows)) is not { } plain)
        {
            return true;
        }

        // Prices within a thousandth of the step decide nothing: the rest rides along (#1685).
        return whole - now <= later - plain + 1e-3 * now;
    }

    /// <summary>
    /// Whether the prompt chunk of the sequence at <paramref name="index"/> in <see cref="_active"/>, cut by the step's budget to
    /// <paramref name="chunk"/> of its <paramref name="rest"/> rows, takes the whole rest instead: when at most
    /// <see cref="TileStepCost.HeldMaxRows"/> rows would be left, no other prompt waits (they would ride with it), the step decodes, the
    /// decoder takes the rows, and the measured prices say those rows cost less here (with the token tile they may start) than in a
    /// later step of decode rows.
    /// </summary>
    private bool TakesWholeRest(int index, int chunk, int rest)
    {
        int left = rest - chunk;
        if (_tiles is null || left <= 0 || left > _tiles.HeldMaxRows || SnapshotsState)
        {
            return false;
        }

        for (int j = index + 1; j < _active.Count; j++)
        {
            if (_active[j].Prefilling || _active[j].Replay is not null)
            {
                return false;
            }
        }

        var (scheduled, decodes) = ScheduledRows();
        int rows = scheduled + rest;
        return decodes && rows <= _budget && _tiles.Takes(rows, left);
    }

    /// <summary>
    /// Records the fed tokens, samples every sequence that got logits (in parallel when several are sampled on the CPU: sampling,
    /// detokenizing and streaming are per-sequence work), then applies rollbacks and completions on the scheduler thread.
    /// </summary>
    private void ProcessResults(IReadOnlyList<Memory<float>> results)
    {
        int count = _inputs.Count;
        if (_outcomes.Length < count)
        {
            _outcomes = new Outcome[Math.Max(count, _slots.Length)];
        }

        RecordFedTokens();
        if (HostSampledInputs() >= ParallelSamplingThreshold)
        {
            Parallel.For(0, count, i => SampleStep(i, results[i]));
        }
        else
        {
            for (int i = 0; i < count; i++)
            {
                SampleStep(i, results[i]);
            }
        }

        ForkFollowers();
        ApplyOutcomes();
        if (CachesBlocks)
        {
            foreach (var s in _stepSeqs)
            {
                if (s.Slot is { } slot && slot.Tokens.Count > 0)
                {
                    PublishSlot(slot);
                }
            }
        }
    }

    /// <summary>The inputs of this step whose logits are sampled on the CPU (not by <see cref="_deviceSampler"/>).</summary>
    private int HostSampledInputs()
    {
        int count = 0;
        for (int i = 0; i < _inputs.Count; i++)
        {
            if (_inputs[i].WantLogits && _stepSeqs[i].Finished == 0 && (_deviceSampler is null || _deviceRows[i] is null))
            {
                count++;
            }
        }

        return count;
    }

    /// <summary>Appends the fed tokens to their slots and advances replay and prefill positions.</summary>
    private void RecordFedTokens()
    {
        for (int i = 0; i < _inputs.Count; i++)
        {
            var s = _stepSeqs[i];
            _outcomes[i] = default;
            if (s.Finished != 0)
            {
                continue;
            }

            var input = _inputs[i];
            var toks = input.Tokens.Span;
            foreach (int t in toks)
            {
                s.Slot!.Tokens.Add(t);
            }

            if (_stepReplay[i])
            {
                s.ReplayPos += toks.Length;
                if (s.ReplayPos == s.Replay!.Length)
                {
                    s.Replay = null;
                }

                continue;
            }

            _queue.Charge(s.Request.Tenant, toks.Length);
            if (s.Prefilling)
            {
                s.PromptPos += toks.Length;
                // The first token follows the whole prompt: it has no drafts, and its context is everything fed so far.
                _stepBaseLength[i] = s.Slot!.Tokens.Count - 1;
            }
        }
    }

    /// <summary>Applies sampling errors, speculation rollbacks and completions on the scheduler thread.</summary>
    private void ApplyOutcomes()
    {
        bool suspect = false;
        for (int i = 0; i < _inputs.Count; i++)
        {
            var s = _stepSeqs[i];
            var input = _inputs[i];
            if (s.Finished != 0 || !input.WantLogits)
            {
                continue;
            }

            ref var outcome = ref _outcomes[i];
            if (outcome.Error is not null)
            {
                suspect |= outcome.Suspect;
                Complete(s, FinishReason.Error, outcome.Error, null, reset: true);
                continue;
            }

            int rows = input.OutputRows;
            if (rows > 1)
            {
                Metrics.Speculation(rows - 1, outcome.Accepted);
                s.DraftTokens += rows - 1;
                s.AcceptedDraftTokens += outcome.Accepted;
                TruncateSlot(s.Slot!, _stepBaseLength[i] + 1 + outcome.Accepted);
            }

            s.InputLength = 1;
            if (outcome.Ending is { } e)
            {
                Complete(s, e.Reason, null, e.StopSequence, flush: e.Flush);
            }
        }

        if (suspect)
        {
            // The blocks behind unusable logits (a shared system prompt, say) must not feed the next request.
            DropCachedContexts();
        }
    }

    /// <summary>
    /// Fills <see cref="_deviceRows"/> for this step's inputs (null for inputs sampled on the CPU) and returns whether any input is
    /// sampled on the device. The device takes inputs whose request needs no masks (output constraint, minimum length) and no
    /// CPU-only sampling feature (see <see cref="RequestSampler.DeviceRow"/>), including speculative ones: every verification row is
    /// sampled there (row j with the random-stream counter advanced by j, exactly as decoding without drafts would), and only the
    /// tokens come back; the accepted prefix is then the drafts that equal them.
    /// </summary>
    private bool PrepareDeviceSampling()
    {
        if (_deviceSampler is null)
        {
            return false;
        }

        int count = _inputs.Count;
        if (_deviceRows.Length < count)
        {
            int n = Math.Max(count, _slots.Length);
            _deviceRows = new SamplingRow?[n];
            _deviceRowOffset = new int[n];
        }

        if (_sampledTokens.Length < _decoder.MaxLogitsRows)
        {
            _sampledTokens = new int[_decoder.MaxLogitsRows];
            _sampledLogprobs = new float[_decoder.MaxLogitsRows];
        }

        bool any = false;
        for (int i = 0, row = 0; i < count; i++)
        {
            var s = _stepSeqs[i];
            _deviceRowOffset[i] = row;
            row += _inputs[i].OutputRows;
            _deviceRows[i] = _inputs[i].OutputRows >= 1 && s.Finished == 0 && s.Matcher is null && s.Generated >= s.Request.MinTokens && s.Followers is null
                ? s.Sampler.DeviceRow(s.Generated, s.Request.Logprobs, s.Request.TopLogprobs)
                : null;
            any |= _deviceRows[i] is not null;
        }

        return any;
    }

    /// <summary>
    /// Samples the logits rows of input <paramref name="i"/>: position by position, keeping drafts while they match what the
    /// model samples. Touches only the sequence's own state, so inputs can be processed in parallel.
    /// </summary>
    private void SampleStep(int i, Memory<float> logits)
    {
        var s = _stepSeqs[i];
        var input = _inputs[i];
        if (s.Finished != 0 || !input.WantLogits)
        {
            return;
        }

        int rows = input.OutputRows;
        int vocab = _decoder.VocabSize;
        int baseLength = _stepBaseLength[i];
        ref var outcome = ref _outcomes[i];
        try
        {
            if (_deviceSampler is not null && _deviceRows[i] is not null)
            {
                // Chosen on the device: only the tokens (and their log-probabilities, without alternatives) came back, one per row;
                // drafts are kept while they equal the row before them.
                int first = _deviceRowOffset[i];
                for (int j = 0; j < rows; j++)
                {
                    int sampled = _sampledTokens[first + j];
                    if (sampled < 0)
                    {
                        throw new InvalidLogitsException();
                    }

                    var lps = s.Request.Logprobs ? new List<TokenLogprob> { new(sampled, TokenText(sampled), _sampledLogprobs[first + j], []) } : null;
                    bool matchesDraft = j + 1 < rows && s.Input[j + 1] == sampled;
                    outcome.Ending = Commit(s, sampled, lps, baseLength + j + 1);
                    if (outcome.Ending is not null || !matchesDraft)
                    {
                        return;
                    }

                    outcome.Accepted++;
                }

                return;
            }

            if (s.Followers is { } followers && !s.Prefilling && rows == 1)
            {
                // The leader's first token: its followers sample theirs from the same row (before this sequence masks it).
                foreach (var f in followers)
                {
                    // The step's logits are borrowed (valid until the next step); the copy is rented and returned at the fork.
                    f.ForkLogits?.Dispose();
                    f.ForkLogits = BufferPool.Shared.RentCopy<float>(logits.Span[..vocab]);
                }
            }

            for (int j = 0; j < rows; j++)
            {
                var row = logits.Span.Slice(j * vocab, vocab);
                int tok = SampleToken(s, row);
                bool matchesDraft = j + 1 < rows && s.Input[j + 1] == tok;
                // Context once this token is the next input: everything fed up to row j, plus the token itself.
                outcome.Ending = Emit(s, tok, row, baseLength + j + 1);
                if (outcome.Ending is not null || !matchesDraft)
                {
                    return;
                }

                outcome.Accepted++;
            }
        }
        catch (Exception ex)
        {
            outcome.Error = ex.Message;
            outcome.Suspect = ex is InvalidLogitsException;
        }
    }

    /// <summary>
    /// The encoder stage before a step: the media that the next prompt (or recomputation) chunk of every sequence may reach and that have no
    /// rows yet take them from the cache of encoder outputs, or are encoded, up to <see cref="EngineOptions.MediaEncodeRowsPerStep"/> rows, in
    /// one call per encoder (batched across requests). Media inside KV blocks a prompt attached from the prefix cache are never reached.
    /// </summary>
    private void EncodeMedia()
    {
        _mediaPending.Clear();
        int rows = 0;
        int limit = _opt.MediaEncodeRowsPerStep > 0 ? _opt.MediaEncodeRowsPerStep : _budget;
        foreach (var s in _active)
        {
            if (s.Layout is not { } layout || layout.Media.Count == 0 || s.Leader is not null)
            {
                continue;
            }

            int pos = s.Replay is not null ? s.ReplayPos : s.Prefilling ? s.PromptPos : -1;
            if (pos < 0)
            {
                continue;
            }

            for (int i = 0; i < layout.Media.Count; i++)
            {
                var m = layout.Media[i];
                if (m.End <= pos || m.Start >= pos + _prefillChunk || layout.Rows(i) is not null)
                {
                    continue;
                }

                if (_mediaCache.Get(m.Content.Hash) is { } cached)
                {
                    layout.SetRows(i, cached);
                    Metrics.MediaCacheHit();
                    continue;
                }

                if (_mediaPending.Count > 0 && rows + m.Content.Rows > limit)
                {
                    continue;
                }

                _mediaPending.Add((s, i));
                rows += m.Content.Rows;
            }
        }

        if (_mediaPending.Count == 0)
        {
            return;
        }

        long t0 = Stopwatch.GetTimestamp();
        int encodedCount = 0;
        foreach (var group in _mediaPending.GroupBy(p => ContentOf(p).Encoder).ToList())
        {
            try
            {
                encodedCount += EncodeGroup(group.Key, [.. group]);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                // A content the encoder cannot take (or a failing encoder) ends the requests that need it, not the engine.
                foreach (var (seq, _) in group)
                {
                    Complete(seq, FinishReason.Error, "Encoding the prompt's media failed: " + e.Message, null);
                }
            }
        }

        Metrics.MediaEncoded(encodedCount, Stopwatch.GetElapsedTime(t0));
    }

    private static MediaContent ContentOf((EngineSequence Sequence, int Index) pending) => pending.Sequence.Layout!.Media[pending.Index].Content;

    /// <summary>Encodes the contents of one encoder (each distinct content once), caches the rows and hands them to the layouts; returns the contents encoded.</summary>
    private int EncodeGroup(IMediaEncoder encoder, List<(EngineSequence Sequence, int Index)> group)
    {
        var distinct = group.Select(ContentOf).DistinctBy(c => c.Hash).ToList();
        var encoded = encoder.Encode(distinct);
        var byHash = new Dictionary<UInt128, float[]>();
        for (int k = 0; k < distinct.Count; k++)
        {
            if (k >= encoded.Count || encoded[k].Length != (long)distinct[k].Rows * _decoder.EmbeddingWidth)
            {
                throw new InvalidOperationException($"The media encoder did not return {distinct[k].Rows} rows of width {_decoder.EmbeddingWidth}.");
            }

            byHash[distinct[k].Hash] = encoded[k];
        }

        foreach (var (hash, rows) in byHash)
        {
            _mediaCache.Add(hash, rows);
        }

        foreach (var pending in group)
        {
            pending.Sequence.Layout!.SetRows(pending.Index, byHash[ContentOf(pending).Hash]);
        }

        return distinct.Count;
    }

    /// <summary>A prompt or recomputation chunk from context row <paramref name="pos"/> cut before the first media whose rows are not encoded yet.</summary>
    private int ClipToEncodedMedia(EngineSequence s, int pos, int chunk)
    {
        if (chunk <= 0 || s.Layout is not { } layout || layout.FirstMissing(pos, chunk) is not (>= 0 and var missing))
        {
            return chunk;
        }

        // A chunk that does not end the prompt ends on a block boundary where it can.
        int start = layout.Media[missing].Start;
        int bs = _decoder.KvBlockSize;
        int aligned = bs > 0 ? start / bs * bs - pos : 0;
        return Math.Max(0, aligned > 0 ? aligned : start - pos);
    }

    /// <summary>
    /// A decoder whose media rows attend to each other (<see cref="IBatchDecoder.BidirectionalMediaRows"/>): a chunk that would end inside a
    /// media (or a bidirectional block of <see cref="GenerationRequest.PromptLookahead"/>) starting after the chunk's first row ends before it (on a
    /// block boundary where it can), so its rows go into one later step together. One that starts at the chunk's first row (or before it, its
    /// first rows attached from the prefix cache) and reaches past the chunk takes the rest of its rows in this step, beyond the prefill chunk if
    /// need be, when <paramref name="limit"/> (the rows this step can still take) allows; else the sequence waits for a step with room for it
    /// (0). Only a media span longer than any step is split (each part then sees within itself); blocks of an explicit lookahead that long are
    /// refused at submission (<see cref="MediaLayout"/>).
    /// </summary>
    private int ClipToWholeMedia(EngineSequence s, int pos, int chunk, int limit)
    {
        if (chunk <= 0 || !_decoder.BidirectionalMediaRows || s.Layout is not { } layout)
        {
            return chunk;
        }

        int end = pos + chunk;
        foreach (var m in layout.BidirectionalSpans)
        {
            if (m.Start >= end || m.End <= end)
            {
                continue;
            }

            if (m.Start > pos)
            {
                int bs = _decoder.KvBlockSize;
                int aligned = bs > 0 ? m.Start / bs * bs - pos : 0;
                return aligned > 0 ? aligned : m.Start - pos;
            }

            int whole = m.End - pos;
            if (layout.FirstMissing(pos, whole) >= 0)
            {
                return whole <= _budget ? 0 : chunk;   // the block's media are not all encoded yet
            }

            if (whole <= limit)
            {
                s.TraceClip += " block";
                return whole;
            }

            return whole <= _budget ? 0 : chunk;
        }

        return chunk;
    }

    private void AddInput(EngineSequence s, SequenceInput input, bool replay = false)
    {
        if (s.SteeringScale is { } steering)
        {
            input = input with { SteeringScale = steering };
        }

        if (s.Layout is { } layout)
        {
            input = layout.Apply(input, s.Slot!.Tokens.Count);
        }

        _inputs.Add(input);
        _stepSeqs.Add(s);
        _stepBaseLength.Add(s.Slot!.Tokens.Count);
        _stepReplay.Add(replay);
    }

    /// <summary>Tokens a slot can still append within the step's free blocks, main and window ones (unbounded without a paged cache).</summary>
    private int KvRoom(EngineSlot slot, in StepBudget budget) => KvRoom(slot, Math.Min(budget.KvBlocks, budget.WindowBlocks));

    /// <summary>Tokens a slot can still append with <paramref name="freeBlocks"/> more blocks (unbounded without a paged cache).</summary>
    private int KvRoom(EngineSlot slot, int freeBlocks)
    {
        if (!Paged)
        {
            return int.MaxValue;
        }

        int bs = _decoder.KvBlockSize;
        int length = _decoder.Length(slot.Index);
        long room = (long)(length + bs - 1) / bs * bs - length + (long)freeBlocks * bs;
        return (int)Math.Min(int.MaxValue, room);
    }

    /// <summary>
    /// Paged KV cache: frees blocks until every decoding sequence can append its next tokens, first from idle slots' cached
    /// contexts (least recently used first), then by preempting the newest running sequences (their context is recomputed when
    /// blocks are free again). Idle contexts also give way to the next chunks of prompts and recomputations. The same holds for the
    /// blocks of the window-sized caches when their pool is smaller than every slot's window (<see cref="IBatchDecoder.KvWindowBlocksFree"/>).
    /// Returns the free blocks and free window blocks (<see cref="int.MaxValue"/> without a paged cache, or without a window pool).
    /// </summary>
    private (int Main, int Window) EnsureKvBlocksForDecode()
    {
        if (!Paged)
        {
            return (int.MaxValue, int.MaxValue);
        }

        while (true)
        {
            int decode = 0, chunks = 0, windowDecode = 0, windowChunks = 0;
            foreach (var s in _active)
            {
                int slot = s.Slot!.Index;
                int tokens = s.Replay is { } replay ? Math.Min(_prefillChunk, replay.Length - s.ReplayPos)
                    : s.Prefilling ? (s.Leader is null ? Math.Min(_prefillChunk, s.Prompt.Length - s.PromptPos) : 0)
                    : s.InputLength;
                if (s.Replay is not null || s.Prefilling)
                {
                    chunks += _decoder.KvBlocksNeeded(slot, tokens);
                    windowChunks += _decoder.KvWindowBlocksNeeded(slot, tokens);
                }
                else
                {
                    decode += _decoder.KvBlocksNeeded(slot, tokens);
                    windowDecode += _decoder.KvWindowBlocksNeeded(slot, tokens);
                }
            }

            int free = _decoder.KvBlocksFree;
            int windowFree = _decoder.KvWindowBlocksFree;
            bool mainShort = decode > free, windowShort = windowDecode > windowFree;
            if (mainShort || windowShort)
            {
                if (!EvictIdleSlot(mainShort, windowShort) && !PreemptNewest(mainShort, windowShort))
                {
                    return (free, windowFree);
                }
            }
            else
            {
                bool mainChunks = decode + chunks > free, windowChunksShort = windowDecode + windowChunks > windowFree;
                if ((!mainChunks && !windowChunksShort) || !EvictIdleSlot(mainChunks, windowChunksShort))
                {
                    return (free, windowFree);
                }
            }
        }
    }

    /// <summary>
    /// Drops the cached context of the least recently used idle slot that holds unshared blocks of the pools that are short:
    /// <paramref name="main"/> blocks and / or <paramref name="window"/> blocks.
    /// </summary>
    private bool EvictIdleSlot(bool main = true, bool window = false)
    {
        EngineSlot? victim = null;
        foreach (var slot in _slots)
        {
            if (slot.Active is null && slot.Tokens.Count > 0 && Releases(slot.Index, main, window) && (victim is null || slot.LastUsed < victim.LastUsed))
            {
                victim = slot;
            }
        }

        if (victim is null)
        {
            return false;
        }

        TruncateSlot(victim, 0);
        return true;
    }

    /// <summary>Whether resetting the slot frees blocks of a pool that is short (<paramref name="main"/> and / or <paramref name="window"/> blocks).</summary>
    private bool Releases(int slot, bool main, bool window)
        => (main && _decoder.KvBlocksReleasable(slot) > 0) || (window && _decoder.KvWindowBlocksReleasable(slot) > 0);

    /// <summary>
    /// Takes the KV blocks of the most recently admitted running sequence that holds unshared blocks of a pool that is short
    /// (<paramref name="main"/> and / or <paramref name="window"/> blocks; never the only running one); it keeps its slot and recomputes its
    /// context later.
    /// </summary>
    private bool PreemptNewest(bool main, bool window)
    {
        EngineSequence? victim = null;
        int candidates = 0;
        foreach (var s in _active)
        {
            if (!Releases(s.Slot!.Index, main, window))
            {
                continue;
            }

            candidates++;
            if (victim is null || s.AdmitTick > victim.AdmitTick)
            {
                victim = s;
            }
        }

        if (victim is null || (candidates == 1 && _active.Count == 1))
        {
            return false;
        }

        var slot = victim.Slot!;
        // A sequence preempted again while recomputing restarts the same replay (its slot holds only a prefix of it).
        if (victim.Replay is null)
        {
            victim.Replay = slot.Tokens.Count > 0 ? [.. slot.Tokens] : null;
            victim.ReplayHashes = CachesBlocks && slot.BlockHashes.Count > 0 ? [.. slot.BlockHashes] : null;
        }

        victim.ReplayPos = 0;
        UnregisterComputing(victim);
        ReleaseFollowers(victim);
        slot.BlockHashes.Clear();
        victim.InputLength = 1;
        _speculator?.Release(slot.Index);
        _decoder.Reset(slot.Index);
        slot.Tokens.Clear();
        Metrics.Preempted();
        return true;
    }

    /// <summary>Asks the speculator for drafts of the decoding sequences (when the batch is small enough to profit).</summary>
    private void ProposeDrafts()
    {
        _specBatch.Clear();
        int decoding = 0;
        foreach (var s in _active)
        {
            s.InputLength = 1;
            decoding += s.Prefilling || s.WaveHeld ? 0 : 1;
        }

        if (decoding == 0 || decoding > _opt.SpeculationMaxBatch)
        {
            return;
        }

        int perSequence = Math.Min(Math.Min(_speculator!.MaxDraftTokens, (_decoder.MaxLogitsRows / decoding) - 1), _decoder.MaxSpeculativeRows - 1);
        perSequence = Math.Min(perSequence, Math.Max(1, _opt.SpeculationMaxDraftRows / decoding));
        foreach (var s in _active)
        {
            var slot = s.Slot!;
            int room = Math.Min(Math.Min(perSequence, _decoder.ContextLength - slot.Tokens.Count - 1), s.MaxTokens - s.Generated - 1);
            if (s.Prefilling || s.WaveHeld || room <= 0 || s.Matcher is not null)
            {
                continue;
            }

            var view = _specViews[slot.Index];
            view.Set(slot.Tokens, s.Pending);
            var r = _specRequests[slot.Index];
            r.Context = view;
            r.MaxTokens = room;
            r.Count = 0;
            _specBatch.Add(r);
        }

        if (_specBatch.Count == 0)
        {
            return;
        }

        _speculator.Propose(_specBatch);
        foreach (var r in _specBatch)
        {
            var s = _slots[r.Slot].Active!;
            int n = Math.Clamp(r.Count, 0, r.MaxTokens);
            s.EnsureInput(1 + n);
            r.Draft.AsSpan(0, n).CopyTo(s.Input.AsSpan(1));
            s.InputLength = 1 + n;
        }
    }

    /// <summary>Applies the request's masks (minimum length, constraint) to <paramref name="logits"/> in place and samples.</summary>
    private int SampleToken(EngineSequence s, Span<float> logits)
    {
        if (s.Request.Logprobs)
        {
            // Log-probabilities are reported from the model's distribution, before masks and penalties.
            s.RawLogits ??= new float[logits.Length];
            logits.CopyTo(s.RawLogits);
        }

        if (s.Generated < s.Request.MinTokens)
        {
            MaskStopTokens(s, logits);
        }

        if (s.Matcher is { } matcher)
        {
            var mask = s.Mask ??= new TokenMask(_decoder.VocabSize);
            matcher.FillAllowed(mask);
            if (s.Request.StopAtEog)
            {
                foreach (int id in _eog)
                {
                    if (matcher.IsComplete)
                    {
                        mask.Allow(id);
                    }
                    else
                    {
                        mask.Disallow(id);
                    }
                }
            }

            if (mask.Count() == 0)
            {
                throw new InvalidOperationException("The output constraint allows no token here (the grammar cannot be continued with this vocabulary).");
            }

            mask.Apply(logits);
            int constrained = s.Sampler.Sample(logits);
            // Before the stop check of Commit: a token the constraint forbids (an end token above all) must fail, never end the answer.
            return mask.IsAllowed(constrained)
                ? constrained
                : throw new InvalidLogitsException($"Sampling chose token {constrained}, which the output constraint does not allow here: the step's logits are unusable.");
        }

        return s.Sampler.Sample(logits);
    }

    /// <summary>
    /// Commits a sampled token: stop checks, streaming, length limits. Returns how the sequence ends, or null when it continues
    /// with <paramref name="tok"/> as its pending input.
    /// </summary>
    /// <param name="s">The sequence.</param>
    /// <param name="tok">The sampled token.</param>
    /// <param name="logits">The (masked) logits row it was sampled from.</param>
    /// <param name="contextAfter">Context length once <paramref name="tok"/> becomes the next input, minus that input.</param>
    private Ending? Emit(EngineSequence s, int tok, ReadOnlySpan<float> logits, int contextAfter)
    {
        List<TokenLogprob>? lps = null;
        if (s.Request.Logprobs)
        {
            var raw = s.RawLogits.AsSpan(0, logits.Length);
            var (lp, top) = RequestSampler.Logprobs(raw, tok, s.Request.TopLogprobs);
            lps = [new TokenLogprob(tok, TokenText(tok), lp, [.. top.Select(t => new TokenAlternative(t.Id, TokenText(t.Id), t.Logprob))])];
        }

        return Commit(s, tok, lps, contextAfter);
    }

    /// <summary>The part of <see cref="Emit"/> after the log-probabilities, shared with tokens sampled on the device.</summary>
    /// <param name="s">The sequence.</param>
    /// <param name="tok">The sampled token.</param>
    /// <param name="lps">The token's log-probability entry when the request reports them.</param>
    /// <param name="contextAfter">Context length once <paramref name="tok"/> becomes the next input, minus that input.</param>
    private Ending? Commit(EngineSequence s, int tok, List<TokenLogprob>? lps, int contextAfter)
    {
        long now = Stopwatch.GetTimestamp();
        s.Sampler.Accept(tok);
        s.Generated++;
        if (s.Generated == 1)
        {
            s.FirstTokenTicks = now;
            Metrics.FirstToken(Stopwatch.GetElapsedTime(s.SubmitTicks, now));
        }

        if (s.StopIds.Contains(tok) || (s.Request.StopAtEog && _eog.Contains(tok)))
        {
            s.Generated--;   // the stop token itself is not part of the completion
            s.StoppedByToken = true;
            return new Ending(FinishReason.Stop, null, true);
        }

        if (s.Matcher is { } matcher && !matcher.Accept(tok))
        {
            throw new InvalidOperationException($"Token {tok} violates the output constraint.");
        }

        Metrics.Token(s.Generated == 1 ? null : Stopwatch.GetElapsedTime(s.LastTokenTicks, now));
        s.LastTokenTicks = now;
        if (_deferEmits && lps is null && !s.Filter.CanStop)
        {
            // Nothing in the text can end the sequence: it is decoded and streamed while the next step runs (FlushEmits).
            s.PendingEmits.Add(tok);
        }
        else
        {
            string text = s.Filter.Push(s.Decoder.Push(tok));
            if (text.Length > 0 || lps is not null)
            {
                s.Writer.TryWrite(new GenerationChunk(text, lps));
            }
        }

        if (s.Filter.Stopped)
        {
            return new Ending(FinishReason.Stop, s.Filter.Matched, false);
        }

        if (s.Matcher is { IsTerminated: true })
        {
            return new Ending(FinishReason.Stop, null, true);
        }

        if (s.Generated >= s.MaxTokens || contextAfter + 1 > OwnContextLength)
        {
            return new Ending(FinishReason.Length, null, true);
        }

        s.Pending = tok;
        return null;
    }

    /// <summary>
    /// Decodes and streams the tokens deferred by <see cref="Commit"/> (called while the next step runs on the device, before a sequence
    /// completes, and when no step follows), in commit order per sequence.
    /// </summary>
    private void FlushEmits()
    {
        foreach (var s in _emitPending)
        {
            FlushEmits(s);
        }

        _emitPending.Clear();
    }

    /// <summary>Decodes and streams one sequence's deferred tokens.</summary>
    private static void FlushEmits(EngineSequence s)
    {
        if (s.PendingEmits.Count == 0)
        {
            return;
        }

        var text = new System.Text.StringBuilder();
        foreach (int tok in s.PendingEmits)
        {
            text.Append(s.Filter.Push(s.Decoder.Push(tok)));
        }

        s.PendingEmits.Clear();
        if (text.Length > 0)
        {
            s.Writer.TryWrite(new GenerationChunk(text.ToString(), null));
        }
    }

    /// <summary>Makes the tokens that would end <paramref name="s"/> unselectable (<see cref="GenerationRequestBase.MinTokens"/>).</summary>
    private void MaskStopTokens(EngineSequence s, Span<float> logits)
    {
        foreach (int id in s.StopIds)
        {
            if ((uint)id < (uint)logits.Length)
            {
                logits[id] = float.NegativeInfinity;
            }
        }

        if (!s.Request.StopAtEog)
        {
            return;
        }

        foreach (int id in _eog)
        {
            if ((uint)id < (uint)logits.Length)
            {
                logits[id] = float.NegativeInfinity;
            }
        }
    }

    /// <summary>
    /// A token's own text as it continues the stream (" Paris"), not <c>Decode([id])</c>, which drops a ▁ token's space as the text's
    /// dummy prefix (#524). Bytes of an incomplete UTF-8 character render as U+FFFD.
    /// </summary>
    private string TokenText(int id) => System.Text.Encoding.UTF8.GetString(_tokenizer.TokenBytes(id));

    private void UpdateKvGauges()
    {
        int total = 0;
        int active = 0;
        foreach (var slot in _slots)
        {
            total += slot.Tokens.Count;
            active += slot.Active is null ? 0 : slot.Tokens.Count;
        }

        _kvTokens = total;
        _kvActiveTokens = active;
        _kvBlocksCached = _decoder.KvBlocksCached;
        Interlocked.Exchange(ref _kvBlocksEvicted, _decoder.KvBlocksEvicted);
    }

    /// <summary>Ends a running sequence: emits held-back text (when <paramref name="flush"/>), the final chunk, frees the slot.</summary>
    private void Complete(EngineSequence s, FinishReason reason, string? error, string? stopSeq, bool flush = false, bool reset = false, Exception? failure = null)
    {
        if (s.Finished != 0)
        {
            return;
        }

        FlushEmits(s);
        if (flush)
        {
            string tail = s.Filter.Push(s.Decoder.Flush());
            if (!s.Filter.Stopped)
            {
                tail += s.Filter.Flush();
            }
            else
            {
                stopSeq = s.Filter.Matched;
            }

            if (tail.Length > 0)
            {
                s.Writer.TryWrite(new GenerationChunk(tail));
            }
        }
        if (s.Generated > 0 && reason != FinishReason.Error)
        {
            _paceGenerated = PaceDecay * _paceGenerated + s.Generated;
            _paceRequests = PaceDecay * _paceRequests + 1;
        }

        var slot = s.Slot!;
        UnregisterComputing(s);
        ReleaseFollowers(s);
        s.Leader?.Followers?.Remove(s);
        s.Leader = null;
        _active.Remove(s);
        slot.Active = null;
        slot.LastUsed = ++_tick;
        _speculator?.Release(slot.Index);
        if (failure is DeviceLostException)
        {
            // The device is gone: its state cannot be reset, and nothing will run on the slot again.
            slot.Tokens.Clear();
            slot.BlockHashes.Clear();
        }
        else if (reset || reason == FinishReason.Error)
        {
            ResetSlot(slot);
        }
        Finalize(s, reason, error, stopSeq, failure);
    }

    private void Finalize(EngineSequence s, FinishReason reason, string? error, string? stopSeq, Exception? failure = null)
    {
        if (Interlocked.Exchange(ref s.Finished, 1) != 0)
        {
            return;
        }

        var usage = new GenerationUsage(s.Prompt.Length, s.Generated, s.Cached);
        var timings = Timings(s, Stopwatch.GetTimestamp());
        failure ??= error is null ? null : reason == FinishReason.Timeout ? new TimeoutException(error) : new EngineException(error, "engine_error");
        // The sink hears the end before the request's reader sees the finish (a consumer may rely on the sink being complete then).
        if (s.Request.HiddenStates is { } sink)
        {
            try
            {
                // The last committed token was fed unless it is the one sampled at the end (length, stop string); a stop token is not counted.
                sink.Complete(reason, s.StoppedByToken ? s.Generated : Math.Max(0, s.Generated - 1), failure);
            }
            catch
            {
                // Observers must not break the scheduler.
            }
        }

        s.Writer.TryWrite(new GenerationChunk("", null, reason, usage, failure, stopSeq, timings));
        s.Writer.TryComplete();
        s.Registration.Dispose();
        Metrics.Finished(reason, timings.Total);
        if (_opt.RequestFinished is { } finished)
        {
            try
            {
                finished(new FinishedRequest(s.Id, s.Request.Tenant, reason, usage, timings, error));
            }
            catch
            {
                // Observers must not break the scheduler.
            }
        }
    }

    /// <summary>The timings of a request finishing at <paramref name="now"/>; phases it never reached are zero.</summary>
    private static GenerationTimings Timings(EngineSequence s, long now)
    {
        long admitted = s.AdmitTicks != 0 ? s.AdmitTicks : now;
        long first = s.FirstTokenTicks != 0 ? s.FirstTokenTicks : now;
        return new GenerationTimings(
            Stopwatch.GetElapsedTime(s.SubmitTicks, admitted),
            Stopwatch.GetElapsedTime(admitted, first),
            s.FirstTokenTicks != 0 ? Stopwatch.GetElapsedTime(first, now) : TimeSpan.Zero,
            Stopwatch.GetElapsedTime(s.SubmitTicks, now),
            s.DraftTokens,
            s.AcceptedDraftTokens);
    }
}
