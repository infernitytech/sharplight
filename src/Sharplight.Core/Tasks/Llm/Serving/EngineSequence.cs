using System.Threading.Channels;
using Sharplight.Llm.Structured;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Serving;

/// <summary>
/// State of one submitted request inside a generation engine: queue bookkeeping, prompt progress, the per-request
/// sampler / detokenizer / stop filter and the optional constraint matcher. Owned by the scheduler thread once admitted;
/// only <see cref="CancelRequested"/> and <see cref="Finished"/> are touched by other threads.
/// </summary>
/// <remarks>An engine building block shared by the open sequential engine and Sharplight Server's batching engine (an
/// <see cref="IGenerationEngine"/> implementation detail); applications use <see cref="IGenerationEngine"/> instead.</remarks>
public sealed class EngineSequence
{
    /// <summary>Creates the state of a submitted request.</summary>
    /// <param name="id">The engine's id of the request.</param>
    /// <param name="request">The request.</param>
    /// <param name="writer">The channel its chunks are written to.</param>
    /// <param name="maxTokens">Most tokens to generate.</param>
    /// <param name="submitTicks">When it was submitted (<see cref="System.Diagnostics.Stopwatch"/> ticks).</param>
    /// <param name="layout">Its media rows and positions, or null for a plain token prompt.</param>
    public EngineSequence(long id, GenerationRequest request, ChannelWriter<GenerationChunk> writer, int maxTokens, long submitTicks, PromptLayout? layout = null)
    {
        Id = id;
        Request = request;
        Writer = writer;
        Prompt = request.PromptTokens.AsArray();
        MaxTokens = maxTokens;
        SubmitTicks = submitTicks;
        Layout = layout;
        Content = layout?.Content ?? request.PromptContent;
    }

    /// <summary>Image or audio rows, M-RoPE positions or media weights of the request (null for a plain token prompt).</summary>
    public PromptLayout? Layout { get; }
    /// <summary>
    /// The prefix-cache keys of the prompt's non-text content (<see cref="GenerationRequest.PromptContent"/> plus the media's), and on a
    /// batch-invariant decoder the key of the rows computed on split-K decoding (<c>InferenceEngine.WithAttentionForm</c>).
    /// </summary>
    public IReadOnlyList<PromptContentKey> Content { get; set; }

    /// <summary>The engine's id of the request.</summary>
    public long Id { get; }
    /// <summary>The submitted request.</summary>
    public GenerationRequest Request { get; }
    /// <summary>The channel the request's chunks are written to.</summary>
    public ChannelWriter<GenerationChunk> Writer { get; }
    /// <summary>The prompt tokens (borrowed view of the request's tokens; not copied).</summary>
    public int[] Prompt { get; }
    /// <summary>Most tokens to generate.</summary>
    public int MaxTokens { get; }
    /// <summary>When the request was submitted (<see cref="System.Diagnostics.Stopwatch"/> ticks).</summary>
    public long SubmitTicks { get; }
    /// <summary>When the request times out (<see cref="System.Diagnostics.Stopwatch"/> ticks; <see cref="long.MaxValue"/> for never).</summary>
    public long DeadlineTicks { get; set; } = long.MaxValue;
    /// <summary>When the request times out while still queued (<see cref="System.Diagnostics.Stopwatch"/> ticks; <see cref="long.MaxValue"/> for never).</summary>
    public long QueueDeadlineTicks { get; set; } = long.MaxValue;
    /// <summary>The registration of the request's cancellation token, disposed when it finishes.</summary>
    public CancellationTokenRegistration Registration { get; set; }
    /// <summary>The steering factor of the request's reasoning effort (<see cref="SequenceInput.SteeringScale"/>); null = the decoder's default.</summary>
    public float? SteeringScale { get; set; }

    /// <summary>Set from any thread; the scheduler finishes the request at its next step boundary.</summary>
    public volatile bool CancelRequested;
    /// <summary>1 once the final chunk was written (set with <see cref="Interlocked.Exchange(ref int, int)"/>).</summary>
    public int Finished;
    /// <summary>Whether the sequence ended on a stop token (not counted in <see cref="Generated"/>), so every counted token was fed.</summary>
    public bool StoppedByToken;

    /// <summary>The decoder slot holding the request's context (null while queued).</summary>
    public EngineSlot? Slot { get; set; }
    /// <summary>Prompt tokens already in the slot's context.</summary>
    public int PromptPos { get; set; }
    /// <summary>Prompt tokens reused from the prefix cache.</summary>
    public int Cached { get; set; }
    /// <summary>Tokens generated so far.</summary>
    public int Generated { get; set; }
    /// <summary>Generated tokens already accounted to streamed chunks (<see cref="GenerationChunk.TokenCount"/> = <see cref="Generated"/> minus this).</summary>
    public int Streamed { get; set; }
    /// <summary>When the last token was generated (<see cref="System.Diagnostics.Stopwatch"/> ticks).</summary>
    public long LastTokenTicks { get; set; }
    /// <summary>When the request got a slot (0 while queued).</summary>
    public long AdmitTicks { get; set; }
    /// <summary>When the first token was generated (0 before).</summary>
    public long FirstTokenTicks { get; set; }
    /// <summary>Draft tokens verified for this request.</summary>
    public int DraftTokens { get; set; }
    /// <summary>Draft tokens accepted for this request.</summary>
    public int AcceptedDraftTokens { get; set; }

    /// <summary>The token sampled last and not yet fed to the model, followed by its draft tokens; reused as the step input.</summary>
    public int[] Input { get; private set; } = new int[1];
    /// <summary>Tokens of <see cref="Input"/> in use: 1 (the pending token) plus the draft length.</summary>
    public int InputLength { get; set; } = 1;
    /// <summary>The token sampled last and not yet fed to the model (<c>Input[0]</c>).</summary>
    public int Pending
    {
        get => Input[0];
        set => Input[0] = value;
    }

    /// <summary>The request's sampler (set at admission).</summary>
    public RequestSampler Sampler { get; set; } = null!;
    /// <summary>The request's detokenizer (set at admission).</summary>
    public StreamingDecoder Decoder { get; set; } = null!;
    /// <summary>The request's stop-string filter (set at admission).</summary>
    public StopStringFilter Filter { get; set; } = null!;
    /// <summary>Tokens committed but not yet decoded and streamed (deferred to overlap the next step, see InferenceEngine.FlushEmits).</summary>
    public List<int> PendingEmits { get; } = [];
    /// <summary>Token ids that end the request (set at admission).</summary>
    public HashSet<int> StopIds { get; set; } = null!;
    /// <summary>The output constraint's matcher, or null for unconstrained output.</summary>
    public IConstraintMatcher? Matcher { get; set; }
    /// <summary>Scratch for the constraint's allowed tokens (allocated on first use).</summary>
    public TokenMask? Mask { get; set; }
    /// <summary>Copy of the unmasked logits row for log-probabilities (allocated on first use).</summary>
    public float[]? RawLogits { get; set; }

    /// <summary>Whether prompt tokens are still to be fed.</summary>
    public bool Prefilling => PromptPos < Prompt.Length;
    /// <summary>
    /// Wave hold (<c>EngineOptions.MaxWaveHold</c>): the prompt is done and the first token out, but the sequence does not decode
    /// until the rest of its wave is prefilled.
    /// </summary>
    public bool WaveHeld { get; set; }
    /// <summary>
    /// Recurrent state with prefix caching: the prompt position of the last state snapshot a later prompt sharing this one could restore
    /// (what a new snapshot saves is the recomputation from there).
    /// </summary>
    public int SnapshotPos { get; set; }
    /// <summary>
    /// Recurrent state with in-step snapshots (<see cref="IBatchDecoder.SnapshotsInsideSteps"/>): the block boundary inside the current prompt
    /// chunk (a prompt position) whose state the step keeps for a snapshot, 0 for none.
    /// </summary>
    public int InsideSnapshot { get; set; }
    /// <summary>
    /// A second block boundary inside the current prompt chunk, after <see cref="InsideSnapshot"/>, whose state the step keeps too
    /// (<see cref="IBatchDecoder.SnapshotsInsideStep"/> = 2), 0 for none.
    /// </summary>
    public int InsideSnapshot2 { get; set; }
    /// <summary>
    /// Window-sized caches: ranges of block boundaries (prompt positions) whose window blocks are to stay cached longest once the slot's context
    /// reaches them (<see cref="IBatchDecoder.KeepKvWindow"/>, firmly): the prefix shared with other contexts and the prompt's end. Null for none.
    /// </summary>
    public List<(int From, int To)>? WindowKeeps { get; set; }
    /// <summary>
    /// Window-sized caches: the prompt position up to which the window blocks of every block boundary of the prompt are marked to stay cached
    /// (<see cref="IBatchDecoder.KeepKvWindow"/>, plainly; #1259: a later prompt branching inside this one), or -1 when they are not marked.
    /// </summary>
    public int PromptWindowsKept { get; set; } = -1;
    /// <summary>
    /// Another sampling of the same prompt (n &gt; 1): the running sequence whose prompt this one waits for instead of computing it; at
    /// the leader's first token this one forks its context (shared blocks, copy-on-write) and samples from the same logits. Null otherwise.
    /// </summary>
    public EngineSequence? Leader { get; set; }
    /// <summary>The sequences waiting to fork from this one (null when none).</summary>
    public List<EngineSequence>? Followers { get; set; }
    /// <summary>A follower's copy of the leader's last prompt logits row (rented from <see cref="BufferPool.Shared"/>), sampled and disposed at the fork.</summary>
    public PooledBuffer<float>? ForkLogits { get; set; }
    /// <summary>Whether this prompt continues an earlier one (it restored the snapshot another prompt left at its end).</summary>
    public bool Continues { get; set; }
    /// <summary>Scheduler trace: why the last prompt chunk ended where it did (empty: the budget or the prompt's end).</summary>
    public string TraceClip { get; set; } = "";

    /// <summary>
    /// Preempted (paged KV cache): the context tokens to compute again before the sequence continues, or null. Fed like a prompt
    /// without logits; <see cref="ReplayPos"/> of them are back in the cache.
    /// </summary>
    public int[]? Replay { get; set; }
    /// <summary>Tokens of <see cref="Replay"/> already back in the cache.</summary>
    public int ReplayPos { get; set; }
    /// <summary>Paged cache with prefix caching: content hashes of the prompt's full blocks before its last token (computed at admission).</summary>
    public List<UInt128>? PromptHashes { get; set; }
    /// <summary>Content hashes of the blocks of <see cref="Replay"/>, attached again where they are still cached.</summary>
    public List<UInt128>? ReplayHashes { get; set; }
    /// <summary>Masked diffusion: the sequence being denoised (created at its first step), or null.</summary>
    public DiffusionSequence? Diffusion { get; set; }
    /// <summary>Logical admission time (the newest running sequence is preempted first).</summary>
    public long AdmitTick { get; set; }

    /// <summary>Makes room for <paramref name="length"/> input tokens (pending plus drafts).</summary>
    public void EnsureInput(int length)
    {
        if (Input.Length < length)
        {
            var grown = new int[Math.Max(length, Input.Length * 2)];
            Input.CopyTo(grown, 0);
            Input = grown;
        }
    }
}
