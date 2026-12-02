using System.Diagnostics;

namespace Sharplight.Runtime;

/// <summary>
/// Records a model's <see cref="ModelLoadStatistics"/>: the progress receiver of every load and compilation of the model, forwarding each
/// report to the caller's receiver. A stage is busy from a report with unfinished work until the next report of that stage; device code
/// counts are added by <see cref="CompiledModel"/> around each segment compilation (found through <see cref="Of"/>). Thread-safe.
/// </summary>
/// <param name="inner">The caller's progress receiver, or <see langword="null"/>.</param>
internal sealed class LoadStatisticsRecorder(IProgress<LoadProgress>? inner) : IProgress<LoadProgress>
{
    private readonly Lock _gate = new();
    private readonly Dictionary<LoadStage, (bool Open, long Since, long Busy)> _stages = [];
    private readonly List<(IComputeDevice Device, DeviceCodeStatistics Code)> _devices = [];

    /// <summary>The caller's progress receiver.</summary>
    public IProgress<LoadProgress>? Inner => inner;

    /// <summary>The recorder behind <paramref name="progress"/> (a compilation's <see cref="CompileOptions.Progress"/>), or null.</summary>
    /// <param name="progress">A progress receiver.</param>
    public static LoadStatisticsRecorder? Of(IProgress<LoadProgress>? progress) => progress switch
    {
        LoadStatisticsRecorder recorder => recorder,
        SegmentProgress segments => Of(segments.Target),
        _ => null,
    };

    /// <inheritdoc/>
    public void Report(LoadProgress value)
    {
        long now = Stopwatch.GetTimestamp();
        lock (_gate)
        {
            var (open, since, busy) = _stages.TryGetValue(value.Stage, out var s) ? s : (false, now, 0L);
            if (open)
            {
                busy += now - since;
            }

            _stages[value.Stage] = (!value.IsComplete, now, busy);
        }

        inner?.Report(value);
    }

    /// <summary>
    /// Runs <paramref name="compile"/> on <paramref name="device"/> and, when <paramref name="progress"/> leads to a recorder, adds what the
    /// device's counters did meanwhile.
    /// </summary>
    /// <typeparam name="T">The compilation's result.</typeparam>
    /// <param name="progress">The compilation's progress receiver.</param>
    /// <param name="device">The device compiled on.</param>
    /// <param name="compile">The compilation.</param>
    public static T Count<T>(IProgress<LoadProgress>? progress, IComputeDevice device, Func<T> compile)
    {
        var recorder = Of(progress);
        if (recorder is null)
        {
            return compile();
        }

        var before = device.CodeStatistics;
        try
        {
            return compile();
        }
        finally
        {
            recorder.Add(device, device.CodeStatistics - before);
        }
    }

    /// <summary>Adds device code counts of a compilation on <paramref name="device"/>.</summary>
    /// <param name="device">The device.</param>
    /// <param name="code">What the compilation did there.</param>
    public void Add(IComputeDevice device, DeviceCodeStatistics code)
    {
        lock (_gate)
        {
            int index = _devices.FindIndex(d => ReferenceEquals(d.Device, device));
            if (index < 0)
            {
                _devices.Add((device, code));
            }
            else
            {
                _devices[index] = (device, _devices[index].Code + code);
            }
        }
    }

    /// <summary>The statistics so far.</summary>
    /// <param name="artifacts">The model's artifact routing, for the entries taken from its stored sets.</param>
    public ModelLoadStatistics Snapshot(CompilationArtifacts? artifacts)
    {
        lock (_gate)
        {
            var stages = _stages.ToDictionary(s => s.Key, s => TimeSpan.FromSeconds((double)s.Value.Busy / Stopwatch.Frequency));
            var devices = _devices.Select(d => new DeviceLoadStatistics(d.Device.Info.Name, d.Device.Info.Provider, d.Code)).ToList();
            return new ModelLoadStatistics(stages, devices, artifacts?.Recorded.Sum(s => s.FallbackHits) ?? 0);
        }
    }
}
