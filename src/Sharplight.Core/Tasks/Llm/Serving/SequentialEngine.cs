using System.Diagnostics;
using System.Threading.Channels;
using Sharplight.Graph;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Speculative;
using Sharplight.Runtime;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Serving;

/// <summary>
/// The open generation engine (<see cref="SequentialEngineFactory"/>): every session (a single-sequence decoder, usually an
/// <see cref="InferenceSession"/>) runs one request at a time on its own worker thread, from the prompt to the last token, with the request's
/// own sampling. Requests wait in one bounded FIFO queue for the next free session; past <see cref="ChatModelOptions.MaxQueue"/> they are
/// refused (<see cref="QueueFullException"/>). Several sessions run side by side but never merge their sequences into one step.
/// <para>
/// Inside a session a request keeps: the session's own prefix (a later prompt that extends the context, or on a decoder that truncates shares
/// its start, skips the shared part: multi-turn KV reuse), single-sequence speculative decoding (draft head or n-gram drafts, verified in one
/// pass on a decoder that rolls back rejected drafts), output constraints, stop strings and tokens, minimum lengths, log-probabilities, image /
/// audio rows, reasoning-effort steering, hidden-state sinks (a spoken answer in the model's own voice) and masked diffusion.
/// </para>
/// Thread safety: all members may be called from any thread. The engine owns the decoders, speculators and <see cref="Media"/>.
/// </summary>
internal sealed class SequentialEngine : IGenerationEngine
{
    /// <summary>How a sequence ends after a token was emitted (null = it continues).</summary>
    private readonly record struct Ending(FinishReason Reason, string? StopSequence, bool Flush);

    /// <summary>Bytes of encoder outputs kept for media that come again (a conversation's image in every turn).</summary>
    private const long MediaCacheBytes = 256L << 20;

    /// <summary>How often a busy worker looks for queued requests whose queue time ran out.</summary>
    private static readonly long ReapInterval = Stopwatch.Frequency / 20;

    private static readonly TextDiffusionOptions DefaultDiffusion = new();

    private readonly SequentialSession[] _sessions;
    private readonly ITokenizer _tokenizer;
    private readonly HashSet<int> _eog;
    private readonly LinkedList<EngineSequence> _queue = new();
    private readonly object _gate = new();
    private readonly int _maxQueue;
    private readonly TimeSpan? _defaultTimeout;
    private readonly TimeSpan? _defaultQueueTimeout;
    private readonly Action<FinishedRequest>? _finished;
    private readonly MediaEmbeddingCache _mediaCache = new(MediaCacheBytes);
    private readonly object _mediaGate = new();
    private readonly TaskCompletionSource _idle = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly int _contextLength;
    private int _running;
    private long _nextId;
    private long _lastReap;
    private bool _stop;
    private bool _draining;
    private volatile bool _cancelAll;
    private int _disposed;
    private volatile DeviceLostException? _deviceLost;

    /// <summary>Starts one worker thread per decoder. The engine takes ownership of the decoders and speculators.</summary>
    /// <param name="decoders">One single-sequence decoder per session (slot 0 is used), of the same model.</param>
    /// <param name="speculators">Per session its speculator or null (as many as decoders).</param>
    /// <param name="tokenizer">Tokenizer of the model.</param>
    /// <param name="options">Queue length, timeouts and the finish callback.</param>
    internal SequentialEngine(IReadOnlyList<IBatchDecoder> decoders, IReadOnlyList<ISpeculator?> speculators, ITokenizer tokenizer, ChatModelOptions options)
    {
        if (decoders.Count == 0 || speculators.Count != decoders.Count)
        {
            throw new ArgumentException("The engine needs one decoder and one speculator entry per session.", nameof(decoders));
        }

        _tokenizer = tokenizer;
        _eog = [.. tokenizer.EndOfGenerationIds];
        _maxQueue = options.MaxQueue;
        _defaultTimeout = options.DefaultTimeout;
        _defaultQueueTimeout = options.DefaultQueueTimeout;
        _finished = options.RequestFinished;
        _sessions = new SequentialSession[decoders.Count];
        for (int i = 0; i < decoders.Count; i++)
        {
            // A speculator needs a decoder that rolls back rejected drafts and returns a logits row per draft; a draft head its hidden states.
            var spec = speculators[i];
            var d = decoders[i];
            if (spec is not null && !(d.MaxSpeculativeRows > 1 && d.MaxLogitsRows > 1 && (!spec.UsesHiddenStates || d.HiddenSize > 0)))
            {
                spec.Dispose();
                spec = null;
            }

            _sessions[i] = new SequentialSession(i, d, spec);
        }

        _contextLength = _sessions.Min(s => ContextOf(s.Decoder));
        VocabSize = decoders[0].VocabSize;
        foreach (var session in _sessions)
        {
            session.Thread = new Thread(() => Work(session)) { Name = $"sharplight-session-{session.Index}", IsBackground = true };
            session.Thread.Start();
        }
    }

    /// <summary>The live counters; callers outside the engine read <see cref="GetMetrics"/>.</summary>
    internal EngineMetrics Metrics { get; } = new();

    /// <inheritdoc/>
    public ITokenizer Tokenizer => _tokenizer;

    /// <inheritdoc/>
    public int ContextLength => _contextLength;

    /// <inheritdoc/>
    public int VocabSize { get; }

    /// <inheritdoc/>
    public int MaxConcurrentRequests => _sessions.Length;

    /// <inheritdoc/>
    public bool Speculates => _sessions.Any(s => s.Speculator is not null);

    /// <inheritdoc/>
    public bool IsDraining => Volatile.Read(ref _draining);

    /// <inheritdoc/>
    public DeviceLostException? DeviceLost => _deviceLost;

    /// <inheritdoc/>
    public long DeviceMemoryBytes => _sessions.Sum(s => s.Decoder.DeviceMemoryBytes + (s.Speculator?.DeviceMemoryBytes ?? 0)) + (Media?.DeviceMemoryBytes ?? 0);

    /// <inheritdoc/>
    public string? ChatTemplate { get; init; }

    /// <inheritdoc/>
    public SamplingDefaults? RecommendedSampling { get; init; }

    /// <inheritdoc/>
    public GenerationEngineMedia? Media { get; init; }

    /// <summary>The context one request may fill on <paramref name="decoder"/> (a paged one-slot decoder: at most its pool).</summary>
    private static int ContextOf(IBatchDecoder decoder)
        => decoder.KvBlockSize > 0 ? (int)Math.Min(decoder.ContextLength, (long)decoder.KvBlocksTotal * decoder.KvBlockSize) : decoder.ContextLength;

    /// <inheritdoc/>
    public EngineMetricsSnapshot GetMetrics()
    {
        int queued, running;
        lock (_gate)
        {
            queued = _queue.Count;
            running = _running;
        }

        long tokens = 0, active = 0;
        foreach (var s in _sessions)
        {
            int n = s.Tokens;
            tokens += n;
            active += s.Active is null ? 0 : n;
        }

        return Metrics.Snapshot(queued, running, _sessions.Length) with
        {
            KvCapacityTokens = (long)_contextLength * _sessions.Length, KvTokens = tokens, KvActiveTokens = active,
        };
    }

    // ---- submission -------------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public GenerationHandle Submit(GenerationRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var decoder = _sessions[0].Decoder;
        bool diffusion = decoder is DiffusionBatchDecoder;
        PromptLayout? layout;
        float? steering;
        int maxTokens;
        try
        {
            RequestAdmission.CheckPrompt(request, decoder, _contextLength, diffusion);
            steering = RequestAdmission.SteeringScale(request, decoder);
            if (steering is { } scale && BitConverter.SingleToInt32Bits(scale) != BitConverter.SingleToInt32Bits(decoder.ReasoningEfforts!.DefaultScale))
            {
                // The KV of steered layers depends on the factor: only requests with the same factor continue a context.
                request = request with { CacheSalt = $"{request.CacheSalt}\0steering:{BitConverter.SingleToInt32Bits(scale):x8}" };
            }

            layout = RequestAdmission.MediaLayout(request, decoder, _sessions.Min(s => s.Decoder.MaxBatchTokens));
            int room = _contextLength - request.PromptTokens.Length;
            maxTokens = request.MaxTokens > 0 ? Math.Min(request.MaxTokens, room) : room;
            if (diffusion)
            {
                maxTokens = RequestAdmission.DiffusionSpan(request, maxTokens);
            }
        }
        catch (EngineException)
        {
            Metrics.Rejected();
            throw;
        }

        var channel = Channel.CreateUnbounded<GenerationChunk>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = false });
        long now = Stopwatch.GetTimestamp();
        EngineSequence? seq = null;
        var handle = new GenerationHandle(Interlocked.Increment(ref _nextId), channel, () => RequestCancel(seq!));
        seq = new EngineSequence(handle.Id, request, channel.Writer, maxTokens, now, layout) { SteeringScale = steering };
        if ((request.Timeout ?? _defaultTimeout) is { } timeout)
        {
            seq.DeadlineTicks = now + (long)(timeout.TotalSeconds * Stopwatch.Frequency);
        }

        if ((request.QueueTimeout ?? _defaultQueueTimeout) is { } queueTimeout)
        {
            seq.QueueDeadlineTicks = now + (long)(queueTimeout.TotalSeconds * Stopwatch.Frequency);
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

            // Waiting requests: an idle session takes the request at once, so only requests beyond the idle sessions wait.
            if (_queue.Count - IdleSessions() >= _maxQueue)
            {
                Metrics.Rejected();
                throw new QueueFullException(_maxQueue);
            }

            _queue.AddLast(seq);
            Metrics.Submitted();
            Monitor.PulseAll(_gate);
        }

        if (cancellationToken.CanBeCanceled)
        {
            seq.Registration = cancellationToken.Register(() => RequestCancel(seq));
        }

        return handle;
    }

    /// <summary>Sessions without a request (under <see cref="_gate"/>).</summary>
    private int IdleSessions() => Math.Max(0, _sessions.Length - _running);

    /// <summary>Cancels a request: a waiting one is finished right away, a running one by its worker at the end of the step in flight.</summary>
    private void RequestCancel(EngineSequence seq)
    {
        seq.CancelRequested = true;
        bool queued;
        lock (_gate)
        {
            queued = _queue.Remove(seq);
        }

        if (queued)
        {
            Finalize(seq, FinishReason.Cancelled, null, null);
        }
    }

    // ---- shutdown ---------------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public async Task<bool> DrainAsync(TimeSpan timeout, CancellationToken cancellationToken = default)
    {
        lock (_gate)
        {
            _draining = true;
            if (_queue.Count == 0 && _running == 0)
            {
                return true;
            }

            Monitor.PulseAll(_gate);
        }

        bool done = await Task.WhenAny(_idle.Task, Task.Delay(timeout, cancellationToken)).ConfigureAwait(false) == _idle.Task;
        cancellationToken.ThrowIfCancellationRequested();
        if (!done)
        {
            CancelAll();
        }

        return done;
    }

    /// <summary>Ends the waiting requests and has the workers cancel the running ones at their next step.</summary>
    private void CancelAll()
    {
        List<EngineSequence> queued;
        lock (_gate)
        {
            queued = [.. _queue];
            _queue.Clear();
            _cancelAll = true;
            Monitor.PulseAll(_gate);
        }

        foreach (var s in queued)
        {
            Finalize(s, FinishReason.Cancelled, null, null);
        }
    }

    /// <summary>
    /// Cancels all requests, stops the worker threads and disposes the decoders, speculators and media towers. Only the first call does this.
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

        foreach (var session in _sessions)
        {
            if (session.Thread is { } thread && thread != Thread.CurrentThread)
            {
                thread.Join();
            }
        }

        foreach (var session in _sessions)
        {
            session.Speculator?.Dispose();
            session.Decoder.Dispose();
        }

        Media?.Dispose();
    }

    // ---- workers ----------------------------------------------------------------------------------------------------

    /// <summary>A session's worker: takes the oldest waiting request, runs it to its end, and so on until the engine stops.</summary>
    private void Work(SequentialSession session)
    {
        while (true)
        {
            EngineSequence? next = null;
            List<EngineSequence>? expired = null;
            lock (_gate)
            {
                while (!_stop)
                {
                    next = TakeNext(ref expired);
                    if (next is not null)
                    {
                        _running++;
                        session.Active = next;
                        break;
                    }

                    if (_draining && _running == 0 && _queue.Count == 0)
                    {
                        _idle.TrySetResult();
                    }

                    if (expired is not null)
                    {
                        break;
                    }

                    Monitor.Wait(_gate);
                }
            }

            FinishExpired(expired);
            if (next is null)
            {
                if (Volatile.Read(ref _stop))
                {
                    break;
                }

                continue;
            }

            try
            {
                Run(session, next);
            }
            catch (Exception ex)
            {
                Fail(session, next, ex);
            }
            finally
            {
                lock (_gate)
                {
                    session.Active = null;
                    _running--;
                    if (_draining && _running == 0 && _queue.Count == 0)
                    {
                        _idle.TrySetResult();
                    }

                    Monitor.PulseAll(_gate);
                }
            }
        }

        lock (_gate)
        {
            if (_running == 0)
            {
                _idle.TrySetResult();
            }
        }
    }

    /// <summary>The oldest waiting request that is still wanted (under <see cref="_gate"/>); cancelled or expired ones go to <paramref name="expired"/>.</summary>
    private EngineSequence? TakeNext(ref List<EngineSequence>? expired)
    {
        long now = Stopwatch.GetTimestamp();
        while (_queue.First is { } first)
        {
            var s = first.Value;
            _queue.RemoveFirst();
            if (s.CancelRequested || _cancelAll || now > s.DeadlineTicks || now > s.QueueDeadlineTicks)
            {
                (expired ??= []).Add(s);
                continue;
            }

            return s;
        }

        return null;
    }

    /// <summary>Ends requests taken from the queue because they were cancelled or waited too long.</summary>
    private void FinishExpired(List<EngineSequence>? expired)
    {
        if (expired is null)
        {
            return;
        }

        foreach (var s in expired)
        {
            bool cancelled = s.CancelRequested || _cancelAll;
            Finalize(s, cancelled ? FinishReason.Cancelled : FinishReason.Timeout, cancelled ? null : "timed out waiting for a free session", null);
        }
    }

    /// <summary>Ends the waiting requests whose queue time ran out (from a busy worker, at most every <see cref="ReapInterval"/>).</summary>
    private void ReapQueue()
    {
        long now = Stopwatch.GetTimestamp();
        if (now - Interlocked.Read(ref _lastReap) < ReapInterval)
        {
            return;
        }

        Interlocked.Exchange(ref _lastReap, now);
        List<EngineSequence>? expired = null;
        lock (_gate)
        {
            var node = _queue.First;
            while (node is not null)
            {
                var following = node.Next;
                var s = node.Value;
                if (s.CancelRequested || now > s.DeadlineTicks || now > s.QueueDeadlineTicks)
                {
                    _queue.Remove(node);
                    (expired ??= []).Add(s);
                }

                node = following;
            }
        }

        FinishExpired(expired);
    }

    // ---- one request ------------------------------------------------------------------------------------------------

    /// <summary>Runs <paramref name="s"/> on <paramref name="session"/> from its prompt to its last token.</summary>
    private void Run(SequentialSession session, EngineSequence s)
    {
        try
        {
            s.Matcher = s.Request.Constraint?.CreateMatcher();
        }
        catch (Exception ex)
        {
            Finalize(s, FinishReason.Error, "The output constraint could not be started: " + ex.Message, null);
            return;
        }

        var decoder = session.Decoder;
        var context = session.Context;
        if (context.NeedsReset)
        {
            Reset(session);
            if (context.NeedsReset)
            {
                throw new InvalidOperationException("The session's decoder could not be reset.");
            }
        }

        int keep = Reusable(session, s);
        if (keep < context.Tokens.Count)
        {
            if (keep == 0)
            {
                Reset(session);
            }
            else
            {
                decoder.Truncate(0, keep);
                context.Tokens.RemoveRange(keep, context.Tokens.Count - keep);
            }
        }

        context.Partition = s.Request.CachePartition;
        context.Salt = s.Request.CacheSalt;
        context.Content = s.Content;
        session.Steering = s.SteeringScale;
        s.Slot = context;
        s.AdmitTicks = Stopwatch.GetTimestamp();
        s.PromptPos = keep;
        s.Cached = keep;
        s.Sampler = new RequestSampler(s.Request.Sampling, s.Prompt);
        s.Decoder = new StreamingDecoder(_tokenizer, s.Request.SkipSpecialTokens, s.Request.KeepSpecialTokens);
        s.Filter = new StopStringFilter(s.Request.StopStrings);
        s.StopIds = [.. s.Request.StopTokenIds];
        session.Speculator?.SetLayout(0, s.Layout);
        Metrics.Admitted(s.Prompt.Length, keep, Stopwatch.GetElapsedTime(s.SubmitTicks, s.AdmitTicks));
        if (decoder is DiffusionBatchDecoder diffusion)
        {
            RunDiffusion(session, diffusion, s);
            return;
        }

        if (!EncodeMedia(session, s, keep) || !Prefill(session, s))
        {
            return;
        }

        Decode(session, s);
    }

    /// <summary>
    /// Prompt tokens of <paramref name="s"/> the session's context already holds (same cache namespace, steering and media content): on a
    /// decoder that truncates the shared start, else the whole context when the prompt extends it. One prompt token is always computed (for
    /// the logits of the prompt's last position).
    /// </summary>
    private static int Reusable(SequentialSession session, EngineSequence s)
    {
        var context = session.Context;
        var r = s.Request;
        var decoder = session.Decoder;
        if (r.BypassPrefixCache || context.Tokens.Count == 0 || !decoder.ReusesPrefixes || context.Partition != r.CachePartition || context.Salt != r.CacheSalt
            || session.Steering != s.SteeringScale)
        {
            return 0;
        }

        var prompt = s.Prompt;
        int common = 0;
        int max = Math.Min(Math.Min(context.Tokens.Count, prompt.Length - 1), PromptContentKey.SameUntil(context.Content, s.Content));
        while (common < max && context.Tokens[common] == prompt[common])
        {
            common++;
        }

        if (decoder.CanTruncate)
        {
            return common;
        }

        return common == context.Tokens.Count ? common : 0;
    }

    /// <summary>Empties the session's context; a failed reset leaves it to be reset before the next request.</summary>
    private static void Reset(SequentialSession session)
    {
        session.Context.Tokens.Clear();
        session.Tokens = 0;
        try
        {
            session.Decoder.Reset(0);
            session.Context.NeedsReset = false;
        }
        catch (Exception)
        {
            session.Context.NeedsReset = true;
        }
    }

    /// <summary>
    /// Encodes the media of the prompt after <paramref name="from"/> that have no rows yet (from the encoder-output cache where it has them).
    /// Returns false when encoding failed (the request then ended).
    /// </summary>
    private bool EncodeMedia(SequentialSession session, EngineSequence s, int from)
    {
        if (s.Layout is not { } layout || layout.Media.Count == 0)
        {
            return true;
        }

        long t0 = Stopwatch.GetTimestamp();
        int encodedCount = 0;
        try
        {
            // The encoders and the cache are shared by the sessions.
            lock (_mediaGate)
            {
                var pending = new List<int>();
                for (int i = 0; i < layout.Media.Count; i++)
                {
                    var m = layout.Media[i];
                    if (m.End <= from || layout.Rows(i) is not null)
                    {
                        continue;
                    }

                    if (_mediaCache.Get(m.Content.Hash) is { } cached)
                    {
                        layout.SetRows(i, cached);
                        Metrics.MediaCacheHit();
                        continue;
                    }

                    pending.Add(i);
                }

                foreach (var group in pending.GroupBy(i => layout.Media[i].Content.Encoder))
                {
                    var distinct = group.Select(i => layout.Media[i].Content).DistinctBy(c => c.Hash).ToList();
                    var encoded = group.Key.Encode(distinct);
                    var byHash = new Dictionary<UInt128, float[]>();
                    for (int k = 0; k < distinct.Count; k++)
                    {
                        if (k >= encoded.Count || encoded[k].Length != (long)distinct[k].Rows * session.Decoder.EmbeddingWidth)
                        {
                            throw new InvalidOperationException($"The media encoder did not return {distinct[k].Rows} rows of width {session.Decoder.EmbeddingWidth}.");
                        }

                        byHash[distinct[k].Hash] = encoded[k];
                        _mediaCache.Add(distinct[k].Hash, encoded[k]);
                    }

                    foreach (int i in group)
                    {
                        layout.SetRows(i, byHash[layout.Media[i].Content.Hash]);
                    }

                    encodedCount += distinct.Count;
                }
            }
        }
        catch (Exception e) when (e is not OutOfMemoryException && DeviceLostException.Find(e) is null)
        {
            // A content the encoder cannot take (or a failing encoder) ends the request that needs it, not the session.
            Complete(session, s, FinishReason.Error, "Encoding the prompt's media failed: " + e.Message, null);
            return false;
        }

        if (encodedCount > 0)
        {
            Metrics.MediaEncoded(encodedCount, Stopwatch.GetElapsedTime(t0));
        }

        return true;
    }

    /// <summary>
    /// Feeds the rest of the prompt in chunks of the decoder's step rows and commits the first token sampled from the last chunk's logits.
    /// Returns false when the request ended (cancelled, timed out, or its first token ended it).
    /// </summary>
    private bool Prefill(SequentialSession session, EngineSequence s)
    {
        var decoder = session.Decoder;
        int n = s.Prompt.Length;
        int budget = Math.Max(1, decoder.MaxBatchTokens);
        while (s.PromptPos < n)
        {
            if (Interrupted(session, s))
            {
                return false;
            }

            int pos = s.PromptPos;
            int chunk = ClipToWholeMedia(decoder, s, pos, Math.Min(budget, n - pos));
            bool last = pos + chunk == n;
            var input = Input(s, new SequenceInput(0, s.Prompt.AsMemory(pos, chunk), last));
            // The first token follows the whole prompt: its context is everything fed so far.
            var (logits, sampled) = Step(session, s, input, last);
            s.PromptPos = pos + chunk;
            Ending? ending = last ? Sample(session, s, input, logits, sampled, s.Slot!.Tokens.Count - 1, out _) : null;
            if (ending is { } e)
            {
                Complete(session, s, e.Reason, null, e.StopSequence, flush: e.Flush);
                return false;
            }

            if (session.Speculator is { UsesHiddenStates: true })
            {
                // The draft head sees every prompt row with the token that follows it (after the last one: the first sampled token).
                Observe(session, s, chunk);
            }
        }

        return true;
    }

    /// <summary>
    /// A decoder whose media rows attend to each other (<see cref="IBatchDecoder.BidirectionalMediaRows"/>): a chunk that would end inside a media
    /// (or a bidirectional block of <see cref="GenerationRequest.PromptLookahead"/>) starting after the chunk's first row ends before it, so the
    /// block's rows go into one step together. A block longer than a step is split (each part then sees within itself).
    /// </summary>
    private static int ClipToWholeMedia(IBatchDecoder decoder, EngineSequence s, int pos, int chunk)
    {
        if (!decoder.BidirectionalMediaRows || s.Layout is not { } layout)
        {
            return chunk;
        }

        int end = pos + chunk;
        foreach (var m in layout.BidirectionalSpans)
        {
            if (m.Start < end && m.End > end && m.Start > pos)
            {
                return m.Start - pos;
            }
        }

        return chunk;
    }

    /// <summary>Decodes token after token (with drafts when the session speculates) until the request ends.</summary>
    private void Decode(SequentialSession session, EngineSequence s)
    {
        var context = s.Slot!;
        while (true)
        {
            if (Interrupted(session, s) || Held(session, s))
            {
                return;
            }

            int drafts = Propose(session, s);
            int rows = 1 + drafts;
            var input = Input(s, new SequenceInput(0, s.Input.AsMemory(0, rows), true, rows, Speculative: drafts > 0));
            int baseLength = context.Tokens.Count;
            var (logits, sampled) = Step(session, s, input, true);
            var ending = Sample(session, s, input, logits, sampled, baseLength, out int accepted);
            if (rows > 1)
            {
                Metrics.Speculation(rows - 1, accepted);
                s.DraftTokens += rows - 1;
                s.AcceptedDraftTokens += accepted;
                int keep = baseLength + 1 + accepted;
                if (keep < context.Tokens.Count)
                {
                    session.Decoder.Truncate(0, keep);
                    context.Tokens.RemoveRange(keep, context.Tokens.Count - keep);
                    session.Tokens = keep;
                }
            }

            s.InputLength = 1;
            if (session.Speculator is { UsesHiddenStates: true } && s.Finished == 0 && ending is null)
            {
                Observe(session, s, rows > 1 ? 1 + accepted : rows);
            }

            if (ending is { } e)
            {
                Complete(session, s, e.Reason, null, e.StopSequence, flush: e.Flush);
                return;
            }
        }
    }

    /// <summary>The request's steering factor and media layout applied to <paramref name="input"/> at the context's current end.</summary>
    private static SequenceInput Input(EngineSequence s, SequenceInput input)
    {
        if (s.SteeringScale is { } steering)
        {
            input = input with { SteeringScale = steering };
        }

        return s.Layout is { } layout ? layout.Apply(input, s.Slot!.Tokens.Count) : input;
    }

    /// <summary>
    /// Runs one step of the session's decoder over <paramref name="input"/>, appends the fed tokens to the context and hands a hidden-state sink
    /// its rows. With <paramref name="wantSample"/> and a request the device can sample, the device chooses the tokens (one per logits row).
    /// </summary>
    private (Memory<float> Logits, (int[] Tokens, float[] Logprobs)? Sampled) Step(SequentialSession session, EngineSequence s, SequenceInput input, bool wantSample)
    {
        var decoder = session.Decoder;
        bool capture = s.Request.HiddenStates is not null || session.Speculator is { UsesHiddenStates: true };
        if (decoder.HiddenSize > 0 && capture != session.Capturing)
        {
            decoder.CaptureHiddenStates = capture;
            session.Capturing = capture;
        }

        SamplingRow? row = wantSample && decoder is IDeviceSamplingDecoder { SamplesOnDevice: true } && s.Matcher is null && s.Generated >= s.Request.MinTokens
            ? s.Sampler.DeviceRow(s.Generated, s.Request.Logprobs, s.Request.TopLogprobs)
            : null;
        int baseLength = s.Slot!.Tokens.Count;
        long t0 = Stopwatch.GetTimestamp();
        Memory<float> logits = default;
        (int[], float[])? sampled = null;
        if (row is not null)
        {
            var tokens = new int[input.OutputRows];
            var logprobs = new float[input.OutputRows];
            ((IDeviceSamplingDecoder)decoder).Step([input], [row], tokens, logprobs);
            sampled = (tokens, logprobs);
        }
        else
        {
            var results = decoder.Step([input]);
            logits = results.Count > 0 ? results[0] : default;
        }

        Metrics.Step(input.Tokens.Length, 1, (decoder as ISimulatedStepTime)?.LastStepTime ?? Stopwatch.GetElapsedTime(t0));
        foreach (int t in input.Tokens.Span)
        {
            s.Slot.Tokens.Add(t);
        }

        session.Tokens = s.Slot.Tokens.Count;
        if (s.Request.HiddenStates is { } sink && decoder.HiddenSize > 0)
        {
            DeliverHiddenStates(session, s, sink, input, baseLength);
        }

        ReapQueue();
        return (logits, sampled);
    }

    /// <summary>
    /// Samples the logits rows of a step (or takes the device's tokens): position by position, keeping drafts while they match what the model
    /// samples. Returns how the sequence ends, or null when it continues; <paramref name="accepted"/> counts the kept drafts.
    /// </summary>
    private Ending? Sample(SequentialSession session, EngineSequence s, SequenceInput input, Memory<float> logits, (int[] Tokens, float[] Logprobs)? sampled,
        int baseLength, out int accepted)
    {
        accepted = 0;
        int rows = input.OutputRows;
        int vocab = session.Decoder.VocabSize;
        for (int j = 0; j < rows; j++)
        {
            int tok;
            List<TokenLogprob>? lps = null;
            if (sampled is { } device)
            {
                tok = device.Tokens[j];
                if (tok < 0)
                {
                    throw new InvalidLogitsException();
                }

                if (s.Request.Logprobs)
                {
                    lps = [new TokenLogprob(tok, SequenceSampling.TokenText(_tokenizer, tok), device.Logprobs[j], [])];
                }
            }
            else
            {
                var row = logits.Span.Slice(j * vocab, vocab);
                tok = SequenceSampling.Sample(s, row, vocab, _eog);
                if (s.Request.Logprobs)
                {
                    // Reported from the model's distribution, before masks and penalties.
                    var (lp, top) = RequestSampler.Logprobs(s.RawLogits.AsSpan(0, vocab), tok, s.Request.TopLogprobs);
                    lps = [new TokenLogprob(tok, SequenceSampling.TokenText(_tokenizer, tok), lp,
                        [.. top.Select(t => new TokenAlternative(t.Id, SequenceSampling.TokenText(_tokenizer, t.Id), t.Logprob))])];
                }
            }

            bool matchesDraft = j + 1 < rows && s.Input[j + 1] == tok;
            // Context once this token is the next input: everything fed up to row j, plus the token itself.
            if (Commit(s, tok, lps, baseLength + j + 1) is { } ending)
            {
                return ending;
            }

            if (!matchesDraft)
            {
                return null;
            }

            accepted++;
        }

        return null;
    }

    /// <summary>
    /// Commits a sampled token: stop checks, streaming, length limits. Returns how the sequence ends, or null when it continues with
    /// <paramref name="tok"/> as its pending input.
    /// </summary>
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
        string text = s.Filter.Push(s.Decoder.Push(tok));
        if (text.Length > 0 || lps is not null)
        {
            s.Writer.TryWrite(new GenerationChunk(text, lps));
        }

        if (s.Filter.Stopped)
        {
            return new Ending(FinishReason.Stop, s.Filter.Matched, false);
        }

        if (s.Matcher is { IsTerminated: true })
        {
            return new Ending(FinishReason.Stop, null, true);
        }

        if (s.Generated >= s.MaxTokens || contextAfter + 1 > _contextLength)
        {
            return new Ending(FinishReason.Length, null, true);
        }

        s.Pending = tok;
        return null;
    }

    /// <summary>Drafts for the next step (0 without a speculator, under an output constraint, or without room).</summary>
    private int Propose(SequentialSession session, EngineSequence s)
    {
        s.InputLength = 1;
        if (session.Speculator is not { } speculator || session.Draft is not { } request || s.Matcher is not null)
        {
            return 0;
        }

        var decoder = session.Decoder;
        var context = s.Slot!;
        int room = Math.Min(Math.Min(speculator.MaxDraftTokens, decoder.MaxLogitsRows - 1), decoder.MaxSpeculativeRows - 1);
        room = Math.Min(room, Math.Min(_contextLength - context.Tokens.Count - 1, s.MaxTokens - s.Generated - 1));
        if (room <= 0)
        {
            return 0;
        }

        session.View.Set(context.Tokens, s.Pending);
        request.Context = session.View;
        request.MaxTokens = room;
        request.Count = 0;
        speculator.Propose([request]);
        int n = Math.Clamp(request.Count, 0, room);
        s.EnsureInput(1 + n);
        request.Draft.AsSpan(0, n).CopyTo(s.Input.AsSpan(1));
        s.InputLength = 1 + n;
        return n;
    }

    /// <summary>
    /// Hands the session's draft head the last <paramref name="kept"/> rows of the context with their hidden states (of the step just run) and
    /// the token that follows each.
    /// </summary>
    private static void Observe(SequentialSession session, EngineSequence s, int kept)
    {
        var tokens = s.Slot!.Tokens;
        int start = tokens.Count - kept;
        if (kept <= 0 || start < 0)
        {
            return;
        }

        var successors = new int[kept];
        for (int j = 0; j < kept; j++)
        {
            int p = start + j + 1;
            successors[j] = p < tokens.Count ? tokens[p] : s.Prefilling ? s.Prompt[s.PromptPos] : s.Pending;
        }

        var speculator = session.Speculator!;
        if (!speculator.TryObserveOnDevice(0, start, successors, session.Decoder, 0))
        {
            speculator.Observe(0, start, successors, session.Decoder.HiddenStates(0, kept).Span);
        }
    }

    /// <summary>
    /// Hands a <see cref="GenerationRequest.HiddenStates"/> sink the rows the step fed at and after the prompt (or all of them,
    /// <see cref="IHiddenStateSink.IncludesPrompt"/>).
    /// </summary>
    private static void DeliverHiddenStates(SequentialSession session, EngineSequence s, IHiddenStateSink sink, SequenceInput input, int start)
    {
        var tokens = input.Tokens.Span;
        int skip = sink.IncludesPrompt ? 0 : Math.Max(0, s.Prompt.Length - start);
        if (skip >= tokens.Length)
        {
            return;
        }

        int width = session.Decoder.HiddenSize;
        var hidden = session.Decoder.HiddenStates(0, tokens.Length).Span;
        try
        {
            sink.Rows(start + skip - (sink.IncludesPrompt ? 0 : s.Prompt.Length), tokens[skip..], hidden[(skip * width)..]);
        }
        catch
        {
            // Observers must not break the engine.
        }
    }

    /// <summary>Masked diffusion: denoises the request's span until its blocks are final, committing tokens as they become final.</summary>
    private void RunDiffusion(SequentialSession session, DiffusionBatchDecoder decoder, EngineSequence s)
    {
        var sequence = new DiffusionSequence(s.Prompt, s.MaxTokens, s.Request.TextDiffusion ?? DefaultDiffusion, decoder.MaskToken, decoder.ShiftLogits);
        s.Diffusion = sequence;
        s.PromptPos = s.Prompt.Length;
        var batch = new List<DiffusionSequence> { sequence };
        while (s.Finished == 0)
        {
            if (Interrupted(session, s))
            {
                return;
            }

            long t0 = Stopwatch.GetTimestamp();
            var logits = decoder.Denoise(batch);
            Metrics.Step(sequence.Tokens.Length, 1, Stopwatch.GetElapsedTime(t0));
            sequence.Apply(logits[0], decoder.VocabSize);
            ReapQueue();
            // Generated counts the committed tokens; each final token is committed as if it had been sampled after the ones before it.
            while (s.Finished == 0 && s.Generated < sequence.Final)
            {
                if (Commit(s, sequence.Generated.Span[s.Generated], null, s.Prompt.Length + s.Generated) is { } e)
                {
                    Complete(session, s, e.Reason, null, e.StopSequence, flush: e.Flush);
                }
            }

            if (s.Finished == 0 && sequence.Done)
            {
                Complete(session, s, FinishReason.Length, null, null, flush: true);
            }
        }
    }

    /// <summary>Ends a running request that was cancelled or ran out of time; returns whether it ended.</summary>
    private bool Interrupted(SequentialSession session, EngineSequence s)
    {
        if (s.CancelRequested || _cancelAll)
        {
            Complete(session, s, FinishReason.Cancelled, null, null);
            return true;
        }

        if (Stopwatch.GetTimestamp() > s.DeadlineTicks)
        {
            Complete(session, s, FinishReason.Timeout, "request timed out", null);
            return true;
        }

        return false;
    }

    /// <summary>
    /// Waits while the request's hidden-state sink holds the generation (<see cref="IHiddenStateSink.HoldsGeneration"/>: a voice working on its first
    /// audio gets the device); returns whether the request ended meanwhile.
    /// </summary>
    private bool Held(SequentialSession session, EngineSequence s)
    {
        if (s.Request.HiddenStates is not { } sink)
        {
            return false;
        }

        while (true)
        {
            bool holds;
            try
            {
                holds = sink.HoldsGeneration;
            }
            catch
            {
                holds = false;   // observers must not break the engine
            }

            if (!holds)
            {
                return false;
            }

            if (Interrupted(session, s))
            {
                return true;
            }

            Thread.Sleep(1);
        }
    }

    /// <summary>A step or the sampling of <paramref name="s"/> failed: a lost device ends everything, any other failure ends the request.</summary>
    private void Fail(SequentialSession session, EngineSequence s, Exception error)
    {
        var lost = DeviceLostException.Find(error);
        var failure = lost ?? (error is AggregateException ? error.GetBaseException() : error);
        if (lost is null)
        {
            Complete(session, s, FinishReason.Error, failure.Message, null, reset: true, failure: failure);
            return;
        }

        _deviceLost ??= lost;
        Complete(session, s, FinishReason.Error, failure.Message, null, failure: failure);
        // Nothing runs on the device any more: waiting requests end now; the other sessions end theirs at their next step.
        List<EngineSequence> waiting;
        lock (_gate)
        {
            waiting = [.. _queue];
            _queue.Clear();
            _cancelAll = true;
        }

        foreach (var w in waiting)
        {
            Finalize(w, FinishReason.Error, failure.Message, null, failure);
        }
    }

    /// <summary>Ends a running request: emits held-back text (when <paramref name="flush"/>) and the final chunk.</summary>
    private void Complete(SequentialSession session, EngineSequence s, FinishReason reason, string? error, string? stopSeq, bool flush = false,
        bool reset = false, Exception? failure = null)
    {
        if (s.Finished != 0)
        {
            return;
        }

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

        session.Speculator?.Release(0);
        if (failure is DeviceLostException)
        {
            // The device is gone: its state cannot be reset, and nothing will run on the session again.
            session.Context.Tokens.Clear();
            session.Tokens = 0;
        }
        else if (reset || reason == FinishReason.Error)
        {
            Reset(session);
        }

        if (_deviceLost is { } lost && failure is null && reason == FinishReason.Cancelled)
        {
            // Cancelled because another session lost the device: the request failed with it.
            Finalize(s, FinishReason.Error, lost.Message, null, lost);
            return;
        }

        Finalize(s, reason, error, stopSeq, failure);
    }

    /// <summary>Writes the final chunk of a request (once) and reports it to the hidden-state sink and the finish callback.</summary>
    private void Finalize(EngineSequence s, FinishReason reason, string? error, string? stopSeq, Exception? failure = null)
    {
        if (Interlocked.Exchange(ref s.Finished, 1) != 0)
        {
            return;
        }

        var usage = new GenerationUsage(s.Prompt.Length, s.Generated, s.Cached);
        var timings = SequenceSampling.Timings(s, Stopwatch.GetTimestamp());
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
                // Observers must not break the engine.
            }
        }

        s.Writer.TryWrite(new GenerationChunk("", null, reason, usage, failure, stopSeq, timings));
        s.Writer.TryComplete();
        s.Registration.Dispose();
        Metrics.Finished(reason, timings.Total);
        if (_finished is { } finished)
        {
            try
            {
                finished(new FinishedRequest(s.Id, s.Request.Tenant, reason, usage, timings, error));
            }
            catch
            {
                // Observers must not break the engine.
            }
        }
    }
}
