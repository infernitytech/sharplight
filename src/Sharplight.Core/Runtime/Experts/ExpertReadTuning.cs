namespace Sharplight.Runtime.Experts;

/// <summary>
/// The automatic read depth and read-ahead ranks of an <see cref="ExpertStore"/> (docs/benchmarks.md section 156): at its first layout the store
/// times single reads one at a time (the drive's time per read, latency included) and batches of reads at the reader's depth, doubling the
/// depth while the throughput still grows with it (a drive whose reads wait on a latency: a network volume); then, where one read takes many
/// times its share of the drive's bandwidth, the prediction reads every rank ahead instead of the best 5 of 8 (section 151: with 5 ms per
/// read, 32 reads in flight and all 8 ranks give 2.9 → 5.3 tok/s; where the reads are bandwidth-bound every extra byte costs time).
/// </summary>
/// <remarks>
/// <c>SHARPLIGHT_EXPERT_READ_AUTO=0</c> turns it off; a depth asked for (<see cref="Tasks.ExpertOptions.ReadDepth"/>, or
/// <c>SHARPLIGHT_EXPERT_READ_DEPTH</c>) keeps the depth, an explicit
/// <c>SHARPLIGHT_EXPERT_PREDICT_RANKS</c> / <c>SHARPLIGHT_EXPERT_PREDICT_MASS</c> the ranks. Only a store that owns its reader tunes it.
/// </remarks>
internal static class ExpertReadTuning
{
    /// <summary>The environment variable that turns the tuning off (<c>0</c>, <c>off</c>, <c>false</c>).</summary>
    public const string Variable = "SHARPLIGHT_EXPERT_READ_AUTO";

    /// <summary>Reads in flight the tuning widens a reader to at most.</summary>
    public const int MaxDepth = 64;

    /// <summary>
    /// The reads in flight it takes to keep the drive at its bandwidth (time per read × bandwidth / bytes per read) from which the prediction
    /// reads every rank. A local NVMe needs 1-4 (a read at queue depth 1 runs at a good part of the bandwidth); 2 ms per read on a 4 GB/s
    /// drive needs ~15.
    /// </summary>
    public const double AllRanksReadsInFlight = 8;

    /// <summary>Throughput a doubled depth must gain over the previous one for the tuning to double again.</summary>
    public const double MinGain = 1.25;

    /// <summary>Whether the tuning is on (<see cref="Variable"/> is not <c>0</c> / <c>off</c> / <c>false</c>).</summary>
    public static bool IsEnabled => FeatureToggles.Read(Variable) is not ("0" or "off" or "false");

    /// <summary>Whether the depth is the tuning's to choose (<c>SHARPLIGHT_EXPERT_READ_DEPTH</c> is unset).</summary>
    public static bool ChoosesDepth => IsEnabled && ExpertReaders.DepthOverride is null;

    /// <summary>Whether the depth is the tuning's to choose for a store that asked for <paramref name="requestedDepth"/> (null: none).</summary>
    /// <param name="requestedDepth">The store's <see cref="ExpertStore.ReadDepth"/>.</param>
    public static bool ChoosesDepthFor(int? requestedDepth) => ChoosesDepth && requestedDepth is null;

    /// <summary>
    /// Whether the ranks are the tuning's to choose: neither <c>SHARPLIGHT_EXPERT_PREDICT_RANKS</c> nor <c>SHARPLIGHT_EXPERT_PREDICT_MASS</c>
    /// holds a positive number (what <see cref="ExpertPrediction.AdmissionAt"/> would use).
    /// </summary>
    public static bool ChoosesRanks
        => IsEnabled && FeatureToggles.ReadInt("SHARPLIGHT_EXPERT_PREDICT_RANKS") is not > 0
            && FeatureToggles.ReadDouble("SHARPLIGHT_EXPERT_PREDICT_MASS") is not > 0;

    /// <summary>
    /// Whether a doubled depth may still pay: the throughput at <paramref name="depth"/> is at least half of what <paramref name="depth"/>
    /// reads of <paramref name="readSeconds"/> each would deliver side by side (the drive did not saturate), and the last doubling gained
    /// <see cref="MinGain"/>.
    /// </summary>
    /// <param name="depth">The depth just measured.</param>
    /// <param name="bytesPerSecond">Throughput measured at it.</param>
    /// <param name="previousBytesPerSecond">Throughput at half the depth, or 0 for the first measurement.</param>
    /// <param name="readSeconds">Time of one read alone.</param>
    /// <param name="readBytes">Bytes of one read.</param>
    public static bool ShouldWiden(int depth, double bytesPerSecond, double previousBytesPerSecond, double readSeconds, double readBytes)
        => depth < MaxDepth && readSeconds > 0 && readBytes > 0
            && bytesPerSecond >= 0.5 * depth * readBytes / readSeconds
            && (previousBytesPerSecond <= 0 || bytesPerSecond >= MinGain * previousBytesPerSecond);

    /// <summary>The reads in flight that keep the drive at <paramref name="bytesPerSecond"/>: time per read × bandwidth / bytes per read.</summary>
    /// <param name="readSeconds">Time of one read alone.</param>
    /// <param name="readBytes">Bytes of one read.</param>
    /// <param name="bytesPerSecond">The drive's throughput with many reads in flight.</param>
    public static double ReadsInFlight(double readSeconds, double readBytes, double bytesPerSecond)
        => readBytes > 0 ? readSeconds * bytesPerSecond / readBytes : 0;

    /// <summary>Whether the prediction should read every rank: <see cref="ReadsInFlight"/> reaches <see cref="AllRanksReadsInFlight"/>.</summary>
    /// <param name="readSeconds">Time of one read alone.</param>
    /// <param name="readBytes">Bytes of one read.</param>
    /// <param name="bytesPerSecond">The drive's throughput with many reads in flight.</param>
    public static bool ShouldReadAllRanks(double readSeconds, double readBytes, double bytesPerSecond)
        => ReadsInFlight(readSeconds, readBytes, bytesPerSecond) >= AllRanksReadsInFlight;
}
