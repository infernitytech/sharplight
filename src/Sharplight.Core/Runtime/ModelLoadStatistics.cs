namespace Sharplight.Runtime;

/// <summary>
/// How a model was loaded and compiled so far (<c>LlmModel.LoadStatistics</c>, <c>TaskModel.LoadStatistics</c>): time per load stage,
/// and per device the kernels compiled or taken from caches and the pipelines created or taken from stored device code. A snapshot;
/// later compilations of the model (new sessions, batch decoders, encoders) add to the model's next snapshot.
/// </summary>
/// <param name="StageTimes">Wall time in which each stage had unfinished work (<see cref="LoadStage"/>; stages run concurrently, e.g.
/// <see cref="LoadStage.Uploading"/> while kernels compile, so the times can add up to more than the load took). Stages that did not run
/// are absent.</param>
/// <param name="Devices">Per device the model compiled on, in the order first used. Counted on the device while the model's segments
/// compiled; another model compiling on the same device at the same time can add to them.</param>
/// <param name="ModelArtifactEntries">Entries taken from the artifact sets stored with the model (a package's code and binary tiers).</param>
public sealed record ModelLoadStatistics(IReadOnlyDictionary<LoadStage, TimeSpan> StageTimes, IReadOnlyList<DeviceLoadStatistics> Devices,
    int ModelArtifactEntries)
{
    /// <summary>Statistics of a model that compiled nothing yet.</summary>
    public static ModelLoadStatistics Empty { get; } = new(new Dictionary<LoadStage, TimeSpan>(), [], 0);

    /// <summary>The sum over <see cref="Devices"/>.</summary>
    public DeviceCodeStatistics Code => Devices.Aggregate(default(DeviceCodeStatistics), (sum, d) => sum + d.Code);

    /// <summary>The time of <paramref name="stage"/>, zero when it did not run.</summary>
    /// <param name="stage">The stage.</param>
    public TimeSpan TimeOf(LoadStage stage) => StageTimes.TryGetValue(stage, out var time) ? time : TimeSpan.Zero;

    /// <inheritdoc/>
    public override string ToString()
        => string.Join(", ", StageTimes.OrderBy(s => s.Key).Select(s => $"{s.Key} {s.Value.TotalMilliseconds:F0} ms"))
            + $"; {Code}; {ModelArtifactEntries} entries from the model's artifact sets";
}
