namespace Sharplight.Runtime;

/// <summary>
/// A compiled segment that can time its GPU work (the Vulkan, CUDA and Metal segments): the provider-neutral view benchmarks and
/// profilers use (<c>CompiledModel.Segments.OfType&lt;IProfiledSegment&gt;()</c>). Diagnostics only: the numbers and the report format
/// are not stable across versions.
/// </summary>
public interface IProfiledSegment : ICompiledSegment
{
    /// <summary>
    /// Per-launch GPU timing. When on, every execution records timestamps around each launch and accumulates <see cref="ProfileData"/>
    /// (slower, and execution becomes synchronous). Defaults to on when the provider's profile switch is set (<c>SHARPLIGHT_VK_PROFILE</c>).
    /// </summary>
    public bool Profile { get; set; }

    /// <summary>GPU time of the most recent non-profiled execution, in milliseconds (waits for it to finish).</summary>
    public double LastGpuMs { get; }

    /// <summary>
    /// Accumulated GPU time per launch kind while <see cref="Profile"/> is on: total and shortest time in milliseconds, launch count.
    /// A key can take several launches per execution (launches of one kind merge, and a launch split by a submission budget counts
    /// each piece), so the shortest time is per launch, not per execution: <c>MinMs * Count / executions</c> is no execution time.
    /// </summary>
    public IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)> ProfileData { get; }

    /// <summary>Clears <see cref="ProfileData"/>.</summary>
    public void ResetProfile();

    /// <summary>Formats <see cref="ProfileData"/> as a table, heaviest first.</summary>
    /// <param name="top">Most entries to list.</param>
    public string ProfileReport(int top = 30);

    /// <summary>Launches and barriers (or stream synchronizations) per execution at the given token count.</summary>
    /// <param name="tokens">The value of every symbolic dimension.</param>
    public (int Dispatches, int Barriers) Stats(long tokens);

    /// <summary>The launch order with the barriers an execution places, for diagnostics; empty when the provider does not report it.</summary>
    /// <param name="tokens">The value of every symbolic dimension.</param>
    public IReadOnlyList<(string Name, bool BarrierBefore)> Schedule(long tokens = 1) => [];
}
