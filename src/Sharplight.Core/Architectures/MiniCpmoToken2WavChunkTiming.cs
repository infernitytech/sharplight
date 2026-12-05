using System.Diagnostics;
using System.Globalization;
using System.Text;
using Sharplight.Runtime;

namespace Sharplight.Architectures;

/// <summary>
/// Where a token2wav chunk's time goes (<c>SHARPLIGHT_T2W_TIMING=1</c>, #1566): per graph (encoder, the flow's estimator passes, HiFT's F0 graph and
/// vocoder) the runs, their wall time from the first input to the last output, the device time the segments report
/// (<see cref="CompiledModel.LastRunTimings"/>: <see cref="SegmentRunTimings.GpuMs"/> from the first launch's start to the last one's end) and the host
/// time spent waiting for the device (<see cref="SegmentRunTimings.WaitMs"/>); the rest of the chunk is host work between the runs. A run's
/// wait well above its device time means its command buffers sat behind other work on the queue (e.g. a language model's decode step).
/// One line per chunk on standard error, stamped with the process uptime so it lines up with <c>SHARPLIGHT_SCHED_TRACE</c> and <c>vm_stat</c>.
/// Diagnostics only; the format is not stable.
/// </summary>
internal sealed class MiniCpmoToken2WavChunkTiming
{
    /// <summary>The graphs of a chunk.</summary>
    internal enum Part
    {
        /// <summary>The conformer encoder (one run per chunk).</summary>
        Encoder,
        /// <summary>The flow's estimator (a conditional and an unconditional pass per Euler step).</summary>
        Estimator,
        /// <summary>The whole flow as one run over device-resident caches (#1575, <see cref="MiniCpmoToken2WavFlowGraph"/>).</summary>
        Flow,
        /// <summary>HiFT's F0 graph.</summary>
        F0,
        /// <summary>HiFT's vocoder.</summary>
        Vocoder,
        /// <summary>Host: reading the estimator blocks' key / value caches before a pass (the voice's prompt cache on a stream's first chunk).</summary>
        CacheRead,
        /// <summary>Host: setting the estimator's inputs (the block caches are copied into the graph's input buffers).</summary>
        CacheInput,
        /// <summary>Host: reading the chunk's keys / values back and putting them in front of each block's cache.</summary>
        CacheAppend,
    }

    private static readonly long s_start = Process.GetCurrentProcess().StartTime.ToUniversalTime().Ticks;
    private readonly (long Ticks, int Runs, double GpuMs, double WaitMs, double MaxQueuedMs, int Queued)[] _parts = new (long, int, double, double, double, int)[8];
    private readonly int[] _segments = new int[8];
    private readonly long _started = Stopwatch.GetTimestamp();
    private readonly double _uptimeMs = (DateTime.UtcNow.Ticks - s_start) / (double)System.TimeSpan.TicksPerMillisecond;

    /// <summary>A timer when <c>SHARPLIGHT_T2W_TIMING=1</c>, else null.</summary>
    public static MiniCpmoToken2WavChunkTiming? CreateIfEnabled() => Enabled ? new MiniCpmoToken2WavChunkTiming() : null;

    /// <summary>Whether <c>SHARPLIGHT_T2W_TIMING=1</c>.</summary>
    internal static bool Enabled { get; } = FeatureToggles.ReadBool("SHARPLIGHT_T2W_TIMING") == true;

    /// <summary>Adds one run of a graph, from <paramref name="started"/> (before its inputs) to now (after its outputs).</summary>
    /// <param name="part">The graph.</param>
    /// <param name="started">The <see cref="Stopwatch.GetTimestamp"/> before the run's inputs were set.</param>
    /// <param name="model">The compiled graph.</param>
    public void Add(Part part, long started, CompiledModel? model)
    {
        var timings = model?.LastRunTimings ?? default;
        double queued = Math.Max(0, timings.WaitMs - timings.GpuMs);
        _segments[(int)part] = model?.Segments.Count ?? 0;
        ref var entry = ref _parts[(int)part];
        entry = (entry.Ticks + Stopwatch.GetTimestamp() - started, entry.Runs + 1, entry.GpuMs + timings.GpuMs, entry.WaitMs + timings.WaitMs,
            Math.Max(entry.MaxQueuedMs, queued), entry.Queued + (queued > 2 ? 1 : 0));
    }

    /// <summary>The chunk's line: total wall time, then per graph runs, wall, device and wait time, and the host remainder.</summary>
    /// <param name="frames">The chunk's mel frames.</param>
    /// <param name="first">Whether this is the stream's first chunk.</param>
    public string Report(int frames, bool first)
    {
        static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
        double total = Ms(Stopwatch.GetTimestamp() - _started), staged = 0, gpu = 0;
        var line = new StringBuilder();
        line.Append(CultureInfo.InvariantCulture, $"[t2w-timing] +{_uptimeMs:F0} ms {(first ? "first" : "next")} chunk {frames} frames: {total:F1} ms");
        foreach (var part in Enum.GetValues<Part>())
        {
            var (ticks, runs, gpuMs, waitMs, maxQueued, queued) = _parts[(int)part];
            if (runs == 0)
            {
                continue;
            }

            double wall = Ms(ticks);
            if (part >= Part.CacheRead)
            {
                line.Append(CultureInfo.InvariantCulture, $"; {part} {wall:F1} ms");
                continue;
            }

            staged += wall;
            gpu += gpuMs;
            line.Append(CultureInfo.InvariantCulture,
                $"; {part} {runs}x ({_segments[(int)part]} seg) wall {wall:F1} gpu {gpuMs:F1} wait {waitMs:F1} ms ({queued} queued >2 ms, max {maxQueued:F1})");
        }

        line.Append(CultureInfo.InvariantCulture, $"; device {gpu:F1} ms, host outside runs {total - staged:F1} ms");
        return line.ToString();
    }
}
