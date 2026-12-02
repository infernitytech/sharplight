namespace Sharplight.Runtime.Experts;

/// <summary>Counters of an <see cref="ExpertStore"/> since it was created or <see cref="ExpertStore.ResetStatistics"/> was called.</summary>
/// <param name="Hits">Experts a pass found in the cache from an earlier use (no read).</param>
/// <param name="ReadAhead">Experts a pass found read (or being read) ahead for it by a prefetch: a read, overlapped with earlier work.</param>
/// <param name="Misses">Experts a pass had to read when it needed them.</param>
/// <param name="Prefetched">Experts read ahead of the pass that needs them (the layer's later products, the next chunk of a large pass).</param>
/// <param name="Evictions">Cached experts dropped for others.</param>
/// <param name="BytesRead">Bytes read from disk.</param>
/// <param name="ReadWait">Time passes waited for reads.</param>
/// <param name="CacheBytes">Bytes of the cache slots.</param>
/// <param name="CacheSlots">Cache slots.</param>
/// <param name="Predictions">Next-layer expert predictions (<c>ExpertPrefetch</c> passes): one per layer and pass that predicted.</param>
/// <param name="PredictedReads">Experts the predictions read ahead (part of <paramref name="Prefetched"/>).</param>
/// <param name="PredictedUsed">Experts read by a prediction that the predicted pass then used (part of <paramref name="ReadAhead"/>).</param>
/// <param name="ChunkPredictions">
/// Predictions of a chunked pass's first chunk (part of <paramref name="Predictions"/>): the predicted pass selects more experts than a chunk of
/// the cache.
/// </param>
/// <param name="GatedPasses">Decode-sized passes that asked whether to predict (<see cref="ExpertStore.PredictsPass"/>).</param>
/// <param name="SkippedPredictionPasses">Of those, the passes that skipped their predictions (the cache held what decode selected).</param>
public readonly record struct ExpertCacheStatistics(long Hits, long ReadAhead, long Misses, long Prefetched, long Evictions, long BytesRead, TimeSpan ReadWait, long CacheBytes, int CacheSlots,
    long Predictions = 0, long PredictedReads = 0, long PredictedUsed = 0, long ChunkPredictions = 0,
    long GatedPasses = 0, long SkippedPredictionPasses = 0)
{
    /// <summary>Share of the requested experts that the cache served without a read, 0 to 1 (0 before the first request).</summary>
    public double HitRate => Hits + ReadAhead + Misses == 0 ? 0 : (double)Hits / (Hits + ReadAhead + Misses);

    /// <inheritdoc/>
    public override string ToString()
        => $"hit rate {HitRate:P1} ({Hits} hits, {ReadAhead} read ahead, {Misses} misses, {Prefetched} prefetched, {Evictions} evictions), read {BytesRead / 1e9:F2} GB, "
           + $"waited {ReadWait.TotalSeconds:F2} s, cache {CacheBytes / (double)(1L << 30):F1} GiB in {CacheSlots} slots"
           + (Predictions > 0 ? $"; predicted {PredictedReads} reads, {PredictedUsed} used" : "")
           + (ChunkPredictions > 0 ? $" ({ChunkPredictions} of {Predictions} predictions for a first chunk)" : "")
           + (GatedPasses > 0 ? $"; predictions skipped in {SkippedPredictionPasses} of {GatedPasses} decode passes" : "");
}
