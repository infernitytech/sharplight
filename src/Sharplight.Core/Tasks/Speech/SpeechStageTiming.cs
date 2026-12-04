using System.Diagnostics;
using System.Globalization;
using System.Text;
using Sharplight.Runtime;

namespace Sharplight.Speech;

/// <summary>
/// Per-stage timing of encoder-decoder transcriptions (<c>SHARPLIGHT_SPEECH_TIMING=1</c>, #1260): the log-mel features, the encoder, the
/// decoder's first pass of each window (prompt plus the cross-attention K / V projection of the encoder output), its single-token steps,
/// other multi-row passes and the word alignment, each with its wall time and the device time its segments report
/// (<see cref="ICompiledSegment.LastRunTimings"/>), so host time per step = wall - device. One report per request on standard error;
/// with <c>SHARPLIGHT_MTL_PROFILE=1</c> / <c>SHARPLIGHT_VK_PROFILE=1</c> also the per-launch tables of the encoder and decoder segments.
/// Diagnostics only: reading the device time waits for each run, and the format is not stable.
/// </summary>
internal sealed partial class SpeechStageTiming
{
    /// <summary>The stages a transcription's time is split into.</summary>
    internal enum Stage
    {
        /// <summary>Log-mel features of the recording (host or graph front end).</summary>
        Features,
        /// <summary>One encoder run per window.</summary>
        Encoder,
        /// <summary>The first decoder pass of a window: the prompt rows and the cross-attention K / V of the encoder output.</summary>
        Prompt,
        /// <summary>Decoder passes of one token (greedy decoding).</summary>
        Step,
        /// <summary>Later decoder passes of several rows (beams, re-fed prompts).</summary>
        Rows,
        /// <summary>The word-alignment graph.</summary>
        Align,
    }

    private readonly (long Ticks, int Runs, double DeviceMs)[] _stages = new (long, int, double)[Enum.GetValues<Stage>().Length];

    /// <summary>A timer when <c>SHARPLIGHT_SPEECH_TIMING=1</c>, else null.</summary>
    public static SpeechStageTiming? CreateIfEnabled() => FeatureToggles.ReadBool("SHARPLIGHT_SPEECH_TIMING") == true ? new SpeechStageTiming() : null;

    /// <summary>Adds one run of a stage.</summary>
    /// <param name="stage">The stage.</param>
    /// <param name="started">The <see cref="Stopwatch.GetTimestamp"/> before the run.</param>
    /// <param name="model">The compiled graph that ran (its segments' device times are added), or null for host work.</param>
    public void Add(Stage stage, long started, CompiledModel? model)
    {
        double device = model is null ? 0 : model.Segments.Sum(s => s.LastRunTimings.GpuMs);
        ref var entry = ref _stages[(int)stage];
        entry = (entry.Ticks + Stopwatch.GetTimestamp() - started, entry.Runs + 1, entry.DeviceMs + device);
    }

    /// <summary>Formats the stages since the last call (and the per-launch profiles of <paramref name="models"/>), then clears them.</summary>
    /// <param name="totalTicks">The request's wall time in <see cref="Stopwatch"/> ticks.</param>
    /// <param name="models">The compiled graphs whose per-launch profiles to append (profiled segments with data only).</param>
    public string TakeReport(long totalTicks, params (string Name, CompiledModel? Model)[] models)
    {
        static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
        var report = new StringBuilder();
        double total = Ms(totalTicks), staged = 0;
        report.Append(CultureInfo.InvariantCulture, $"[speech-timing] request {total:F1} ms\n");
        foreach (var stage in Enum.GetValues<Stage>())
        {
            var (ticks, runs, device) = _stages[(int)stage];
            if (runs == 0)
            {
                continue;
            }

            double wall = Ms(ticks);
            staged += wall;
            report.Append(CultureInfo.InvariantCulture,
                $"  {stage,-8} {wall,9:F1} ms {runs,5} runs  {wall / runs,8:F2} ms/run  device {device / runs,8:F2} ms/run  host {(wall - device) / runs,7:F2} ms/run\n");
        }

        report.Append(CultureInfo.InvariantCulture, $"  other    {total - staged,9:F1} ms (sampling, timestamp rules, tokenizer, scheduling)\n");
        Array.Clear(_stages);
        foreach (var (name, model) in models)
        {
            foreach (var (segment, index) in (model?.Segments ?? []).OfType<IProfiledSegment>().Select((s, i) => (s, i)))
            {
                if (segment.ProfileData.Count > 0)
                {
                    AppendKinds(report, $"{name} segment {index}", segment.ProfileData);
                    segment.ResetProfile();
                }
            }
        }

        return report.ToString();
    }

    /// <summary>
    /// Appends a segment's per-launch times grouped by kind: layer indices (<c>.12.</c>) and generated node numbers (<c>matmul_37</c>) are
    /// masked, so the 32 encoder layers' launches of one operation add up to one line.
    /// </summary>
    private static void AppendKinds(StringBuilder report, string title, IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)> data)
    {
        var kinds = new Dictionary<string, (double Ms, int Count)>();
        foreach (var (key, (ms, count, _)) in data)
        {
            string kind = LaunchKind(key);
            var sum = kinds.GetValueOrDefault(kind);
            kinds[kind] = (sum.Ms + ms, sum.Count + count);
        }

        double total = kinds.Values.Sum(k => k.Ms);
        report.Append(CultureInfo.InvariantCulture, $"[speech-timing] {title} per launch kind: GPU {total:F2} ms\n");
        foreach (var (kind, (ms, count)) in kinds.OrderByDescending(k => k.Value.Ms).Take(30))
        {
            report.Append(CultureInfo.InvariantCulture, $"  {ms,10:F2} ms {100 * ms / total,5:F1}% {count,6}x  {kind}\n");
        }
    }

    /// <summary>The launch kind of a profile key: layer indices (<c>.12.</c>) become <c>.*.</c>, generated node numbers (<c>matmul_37</c>) <c>_*</c>.</summary>
    /// <param name="key">A key of <see cref="IProfiledSegment.ProfileData"/>.</param>
    internal static string LaunchKind(string key) => LayerIndex().Replace(NodeNumber().Replace(key, "_*"), ".*.");

    [System.Text.RegularExpressions.GeneratedRegex(@"\.\d+\.")]
    private static partial System.Text.RegularExpressions.Regex LayerIndex();

    [System.Text.RegularExpressions.GeneratedRegex(@"_\d+\b")]
    private static partial System.Text.RegularExpressions.Regex NodeNumber();
}
