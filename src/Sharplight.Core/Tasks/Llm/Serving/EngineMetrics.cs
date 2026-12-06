using System.Diagnostics;

namespace Sharplight.Llm.Serving;

/// <summary>Counters and histograms the engine updates; read them as an <see cref="EngineMetricsSnapshot"/>.</summary>
/// <remarks>The recording methods are for <see cref="IGenerationEngine"/> implementations (thread-safe).</remarks>
public sealed class EngineMetrics
{
    private long _submitted, _rejected, _promptTokens, _cachedTokens, _completionTokens, _lookups, _hits, _steps, _drafted, _accepted, _preemptions, _sharedPrefixTokens, _sharedPrefixBlocks, _stateSnapshots, _forks, _mediaEncoded, _mediaCacheHits, _mediaEncodeTicks;
    private readonly long[] _finished = new long[Enum.GetValues<FinishReason>().Length];
    private readonly Histogram _ttft = new(Histogram.LatencyBuckets), _itl = new(Histogram.FineLatencyBuckets), _wait = new(Histogram.LatencyBuckets),
        _duration = new(Histogram.LatencyBuckets), _stepTime = new(Histogram.FineLatencyBuckets), _rows = new(Histogram.CountBuckets),
        _sequences = new(Histogram.CountBuckets);
    // Ring of per-second completion token counts for the recent rate.
    private readonly long[] _ring = new long[11];
    private long _ringSecond = -1;
    private readonly Lock _ringLock = new();

    /// <summary>A request was submitted.</summary>
    public void Submitted() => Interlocked.Increment(ref _submitted);
    /// <summary>A request was rejected (queue full, prompt too long, invalid).</summary>
    public void Rejected() => Interlocked.Increment(ref _rejected);
    /// <summary>A request got a slot.</summary>
    /// <param name="promptTokens">Its prompt tokens.</param>
    /// <param name="cached">Prompt tokens reused from a cache.</param>
    /// <param name="wait">Time it waited in the queue.</param>
    public void Admitted(int promptTokens, int cached, TimeSpan wait)
    {
        Interlocked.Add(ref _promptTokens, promptTokens);
        Interlocked.Add(ref _cachedTokens, cached);
        Interlocked.Increment(ref _lookups);
        if (cached > 0)
        {
            Interlocked.Increment(ref _hits);
        }

        _wait.Observe(wait.TotalSeconds);
    }
    /// <summary>A request generated its first token.</summary>
    /// <param name="sinceSubmit">Time since it was submitted.</param>
    public void FirstToken(TimeSpan sinceSubmit) => _ttft.Observe(sinceSubmit.TotalSeconds);
    /// <summary>A request generated a token.</summary>
    /// <param name="sincePrevious">Time since its previous token, or null for its first.</param>
    public void Token(TimeSpan? sincePrevious)
    {
        Interlocked.Increment(ref _completionTokens);
        if (sincePrevious is { } d)
        {
            _itl.Observe(d.TotalSeconds);
        }

        long sec = Stopwatch.GetTimestamp() / Stopwatch.Frequency;
        lock (_ringLock)
        {
            if (_ringSecond < 0)
            {
                _ringSecond = sec;
            }

            while (_ringSecond < sec)
            {
                _ringSecond++;
                _ring[_ringSecond % _ring.Length] = 0;
            }
            _ring[sec % _ring.Length]++;
        }
    }
    /// <summary>A request finished.</summary>
    /// <param name="r">Why it finished.</param>
    /// <param name="duration">Time from submission to its end.</param>
    public void Finished(FinishReason r, TimeSpan duration)
    {
        Interlocked.Increment(ref _finished[(int)r]);
        _duration.Observe(duration.TotalSeconds);
    }
    /// <summary>The engine ran a forward step.</summary>
    /// <param name="rows">Token rows of the step.</param>
    /// <param name="sequences">Sequences in the step.</param>
    /// <param name="time">Wall time of the step.</param>
    public void Step(int rows, int sequences, TimeSpan time)
    {
        Interlocked.Increment(ref _steps);
        _rows.Observe(rows);
        _sequences.Observe(sequences);
        _stepTime.Observe(time.TotalSeconds);
    }
    /// <summary>A running request was preempted (its KV cache released, computed again later).</summary>
    public void Preempted() => Interlocked.Increment(ref _preemptions);
    /// <summary>A request shared a prefix of KV blocks with a running one.</summary>
    /// <param name="tokens">Tokens shared.</param>
    /// <param name="blocks">KV blocks shared.</param>
    public void SharedPrefix(int tokens, int blocks)
    {
        Interlocked.Add(ref _sharedPrefixTokens, tokens);
        Interlocked.Add(ref _sharedPrefixBlocks, blocks);
    }
    /// <summary>Prompt tokens attached from the cache after admission (mid-prompt); <paramref name="firstHit"/> when the request had none before.</summary>
    public void CachedLater(int tokens, bool firstHit)
    {
        Interlocked.Add(ref _cachedTokens, tokens);
        if (firstHit)
        {
            Interlocked.Increment(ref _hits);
        }
    }
    /// <summary>A recurrent-state snapshot was saved for prefix caching.</summary>
    public void StateSnapshot() => Interlocked.Increment(ref _stateSnapshots);

    /// <summary>A sequence took another's computed prompt instead of computing it (several samples of one prompt).</summary>
    public void Forked() => Interlocked.Increment(ref _forks);
    /// <summary>Media contents encoded in one stage (<paramref name="count"/>) and how long the stage took.</summary>
    public void MediaEncoded(int count, TimeSpan time)
    {
        Interlocked.Add(ref _mediaEncoded, count);
        Interlocked.Add(ref _mediaEncodeTicks, time.Ticks);
    }

    /// <summary>A media content's rows came from the encoder-output cache.</summary>
    public void MediaCacheHit() => Interlocked.Increment(ref _mediaCacheHits);

    /// <summary>Draft tokens of a speculative step were verified.</summary>
    /// <param name="drafted">Draft tokens verified.</param>
    /// <param name="accepted">Draft tokens accepted.</param>
    public void Speculation(int drafted, int accepted)
    {
        Interlocked.Add(ref _drafted, drafted);
        Interlocked.Add(ref _accepted, accepted);
    }

    private double RecentRate()
    {
        long sec = Stopwatch.GetTimestamp() / Stopwatch.Frequency;
        lock (_ringLock)
        {
            if (_ringSecond < 0)
            {
                return 0;
            }

            long total = 0;
            for (long s = sec - 9; s <= sec; s++)
            {
                if (s <= _ringSecond && s > _ringSecond - _ring.Length)
                {
                    total += _ring[s % _ring.Length];
                }
            }

            return total / 10.0;
        }
    }

    /// <summary>Reads all counters and histograms; the gauges are supplied by the caller (the engine).</summary>
    public EngineMetricsSnapshot Snapshot(int queueDepth, int active, int slots) => new()
    {
        QueueDepth = queueDepth, ActiveSequences = active, SlotCount = slots,
        RequestsSubmitted = Interlocked.Read(ref _submitted), RequestsRejected = Interlocked.Read(ref _rejected),
        RequestsFinished = Enum.GetValues<FinishReason>().ToDictionary(r => r, r => Interlocked.Read(ref _finished[(int)r])),
        PromptTokens = Interlocked.Read(ref _promptTokens), CachedPromptTokens = Interlocked.Read(ref _cachedTokens),
        CompletionTokens = Interlocked.Read(ref _completionTokens),
        PrefixCacheLookups = Interlocked.Read(ref _lookups), PrefixCacheHits = Interlocked.Read(ref _hits),
        Steps = Interlocked.Read(ref _steps), RecentTokensPerSecond = RecentRate(),
        DraftTokens = Interlocked.Read(ref _drafted), AcceptedDraftTokens = Interlocked.Read(ref _accepted),
        Preemptions = Interlocked.Read(ref _preemptions), SharedPrefixTokens = Interlocked.Read(ref _sharedPrefixTokens),
        SharedPrefixBlocks = Interlocked.Read(ref _sharedPrefixBlocks), StateSnapshots = Interlocked.Read(ref _stateSnapshots),
        ForkedSequences = Interlocked.Read(ref _forks),
        MediaEncoded = Interlocked.Read(ref _mediaEncoded), MediaCacheHits = Interlocked.Read(ref _mediaCacheHits),
        MediaEncodeTime = TimeSpan.FromTicks(Interlocked.Read(ref _mediaEncodeTicks)),
        TimeToFirstToken = _ttft.Snapshot(), InterTokenLatency = _itl.Snapshot(), QueueWait = _wait.Snapshot(),
        RequestDuration = _duration.Snapshot(), StepDuration = _stepTime.Snapshot(), StepRows = _rows.Snapshot(),
        StepSequences = _sequences.Snapshot(),
    };
}
