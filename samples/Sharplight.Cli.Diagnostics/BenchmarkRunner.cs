using System.Diagnostics;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Vulkan;

namespace Sharplight.Cli.Diagnostics;

/// <summary>
/// Measures warm prefill and decode speed. Timings are taken after a warm-up that records the command buffers; best and
/// median are reported next to the mean because they are robust against other applications using the GPU. The summary ends with
/// llama-bench's statistic: the mean and sample standard deviation of the per-run rates (prefill: prompt tokens over one timed
/// prefill from an empty cache; decode: 64 tokens over one run of 64 steps after the prompt, <c>llama-bench -n 64 -d N</c>).
/// </summary>
internal sealed class BenchmarkRunner
{
    private const int DecodeSteps = 64;
    private const int DefaultPrefillRepeats = 4;
    private const string PrefillRepeatsVariable = "SHARPLIGHT_BENCH_PREFILL_REPEATS";
    private const int DefaultDecodeRuns = 1;
    private const string DecodeRunsVariable = "SHARPLIGHT_BENCH_DECODE_RUNS";
    private const int DefaultWarmUpMilliseconds = 1000;
    private const string WarmUpVariable = "SHARPLIGHT_BENCH_WARMUP_MS";
    private const string StepsVariable = "SHARPLIGHT_BENCH_STEPS";
    private const int RandomSeed = 1;
    private const int FirstSyntheticTokenId = 1000;
    private const int EndSyntheticTokenId = 50000;
    private const int WarmUpDecodeTokenId = 5;
    private const string DumpScheduleVariable = "SHARPLIGHT_DUMP_SCHEDULE";
    private const string ProfileTopVariable = "SHARPLIGHT_PROFILE_TOP";
    private const string PromptVariable = "SHARPLIGHT_BENCH_PROMPT";
    private const string WholeVocabularyPrompt = "vocab";

    private readonly InferenceSession _session;
    private readonly TextWriter _log;
    private readonly int[] _promptTokens;
    private readonly ExpertStore? _diskExperts;

    private BenchmarkRunner(InferenceSession session, int promptTokenCount, TextWriter log, ExpertStore? diskExperts)
    {
        _session = session;
        _log = log;
        _diskExperts = diskExperts is { IsActive: true } ? diskExperts : null;
        _promptTokens = CreateSyntheticPrompt(promptTokenCount, session.VocabSize);
    }

    /// <summary>
    /// Timed prefills after the first one (<c>SHARPLIGHT_BENCH_PREFILL_REPEATS</c>, default 4): long prompts (128K) take minutes each.
    /// </summary>
    private static int PrefillRepeats
        => int.TryParse(Environment.GetEnvironmentVariable(PrefillRepeatsVariable), out int repeats) && repeats >= 0 ? repeats : DefaultPrefillRepeats;

    /// <summary>
    /// Timed decode runs of <see cref="DecodeSteps"/> steps (<c>SHARPLIGHT_BENCH_DECODE_RUNS</c>, default 1); each run resets the
    /// session and prefills the prompt untimed first, as llama-bench's repetitions of a tg test at a depth do.
    /// </summary>
    private static int DecodeRuns
        => int.TryParse(Environment.GetEnvironmentVariable(DecodeRunsVariable), out int runs) && runs >= 1 ? runs : DefaultDecodeRuns;

    /// <summary>
    /// How long the warm-up keeps a Vulkan or CUDA device busy with untimed decode steps (<c>SHARPLIGHT_BENCH_WARMUP_MS</c>, default 1000, 0 = none).
    /// </summary>
    private static int WarmUpMilliseconds
        => int.TryParse(Environment.GetEnvironmentVariable(WarmUpVariable), out int milliseconds) && milliseconds >= 0
            ? milliseconds
            : DefaultWarmUpMilliseconds;

    private IEnumerable<IProfiledSegment> ProfiledSegments => _session.Compiled.Segments.OfType<IProfiledSegment>();

    private string ProviderOf(IProfiledSegment segment) => _session.Compiled.Plan.Slots[segment.Segment.DeviceSlot].Device.Info.Provider;

    /// <summary>Compiles a single-sequence session of <paramref name="graph"/>, runs the benchmark on it and returns the one-line summary.</summary>
    /// <param name="model">The loaded model; its experts on disk (if any) report their statistics per phase.</param>
    /// <param name="graph">The decode graph to compile (<see cref="WellKnown.DecodeGraph"/> or <see cref="WellKnown.DecodeMultimodalGraph"/>).</param>
    /// <param name="promptTokenCount">Synthetic prompt length.</param>
    /// <param name="log">Receives the segment statistics and profiles.</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    public static string Run(LlmModel model, string graph, int promptTokenCount, TextWriter log, CancellationToken cancellationToken)
    {
        using var session = model.CreateSession(graph);
        return new BenchmarkRunner(session, promptTokenCount, log, model.DiskExperts).Run(cancellationToken);
    }

    private string Run(CancellationToken cancellationToken)
    {
        WarmUp();
        PrintSegmentStatistics();

        ResetProfiles();
        _session.Compiled.TakeSegmentTimings();
        double firstPrefillSeconds = TimeSeconds(() => _session.Process(_promptTokens));
        PrintProfiles($"prefill T={_promptTokens.Length}");

        ResetProfiles();
        var prefillSeconds = MeasurePrefills(firstPrefillSeconds, cancellationToken);
        if (_session.Compiled.TakeSegmentTimings() is { } prefillTimings)
        {
            // Per prompt pass (up to MaxBatchTokens rows each, #1296): host time per run against the device's time shows whether the wall
            // time between passes goes to the host (inputs, submission, read-back) or to the GPU.
            _log.WriteLine($"--- prefill host time per segment (passes of up to {_session.MaxBatchTokens} rows)\n{prefillTimings}");
        }

        if (_diskExperts is not null)
        {
            _log.WriteLine($"experts on disk, warm-up and prefills: {_diskExperts.Statistics}");
            _diskExperts.ResetStatistics();
        }

        var decode = MeasureDecode(cancellationToken);
        PrintProfiles($"decode x{DecodeSteps}");
        if (_diskExperts is not null)
        {
            _log.WriteLine($"experts on disk, decode: {_diskExperts.Statistics}");
            _diskExperts.ResetStatistics();
        }
        if (_session.Compiled.TakeSegmentTimings() is { } timings)
        {
            _log.WriteLine($"--- decode host time per segment\n{timings}");
        }

        PrintDeviceMemory();
        return FormatSummary(prefillSeconds, decode);
    }

    /// <summary>
    /// What every device of the session holds after the run against the placement's weights and state (#1297): the difference is the
    /// activation arena, segment I/O and driver allocations the device reserve has to cover.
    /// </summary>
    private void PrintDeviceMemory()
    {
        var plan = _session.Compiled.Plan;
        for (int s = 0; s < plan.Slots.Count; s++)
        {
            var device = plan.Slots[s].Device;
            var memory = device.GetMemoryInfo();
            long planned = plan.BytesPerSlot.GetValueOrDefault(s);
            _log.WriteLine($"device memory, slot {s} {device.Info.Name}: holds {memory.Usage >> 20} MiB of {memory.Budget >> 20} MiB "
                + $"(weights+state {planned >> 20} MiB, beyond {(memory.Usage - planned) >> 20} MiB; {memory})");
        }
    }

    /// <summary>
    /// Random token ids from [<see cref="FirstSyntheticTokenId"/>, <see cref="EndSyntheticTokenId"/>), or with <c>SHARPLIGHT_BENCH_PROMPT=vocab</c>
    /// from the whole vocabulary, as llama-bench draws its prompts (the experts a mixture-of-experts prompt selects depend on its tokens).
    /// The range ends at the vocabulary size (#461: Mistral-7B's 32768 ids made the embedding gather read past its table, intermittently
    /// failing with an illegal address), and starts at 0 when the vocabulary has no more than <see cref="FirstSyntheticTokenId"/> ids.
    /// </summary>
    private static int[] CreateSyntheticPrompt(int count, int vocabularySize)
    {
        var random = new Random(RandomSeed);
        bool wholeVocabulary = Environment.GetEnvironmentVariable(PromptVariable) == WholeVocabularyPrompt;
        int end = wholeVocabulary ? vocabularySize : Math.Min(EndSyntheticTokenId, vocabularySize);
        int first = wholeVocabulary || end <= FirstSyntheticTokenId ? 0 : FirstSyntheticTokenId;
        return [.. Enumerable.Range(0, count).Select(_ => random.Next(first, end))];
    }

    private static double TimeSeconds(Action action)
    {
        var stopwatch = Stopwatch.StartNew();
        action();
        return stopwatch.Elapsed.TotalSeconds;
    }

    private void WarmUp()
    {
        _session.Process(_promptTokens);
        _session.Process([WarmUpDecodeTokenId]);
        _session.Reset();
        RaiseDeviceClocks();
    }

    /// <summary>
    /// Decodes untimed until the device had time to reach its clocks (#629): an NVIDIA GPU that idled for a few seconds, as during a
    /// compile, runs at a low memory clock under Vulkan and needs about 0.2 s of load to leave it, longer than a small model's prefills
    /// and first decode steps take. CUDA too (#1316): its context lifts the GPU to P2 at once, but the SM clock boosts in steps only after
    /// a few hundred ms of load (RTX 4090: 2,550 → ~2,800 MHz). Without the warm-up, Qwen3-0.6B Q8_0's 512-token prefills took 6.2 ms
    /// of GPU time for the first 20-27 repeats and 5.67 ms after that, so the median of 5 flipped between 79k and 85k tok/s from process
    /// to process. Not with experts on disk: the steps would change which experts are resident when the measurement starts.
    /// </summary>
    private void RaiseDeviceClocks()
    {
        if (_diskExperts is not null
            || !ProfiledSegments.Any(segment => ProviderOf(segment) is VulkanProvider.ProviderName or CudaProvider.ProviderName))
        {
            return;
        }

        int milliseconds = WarmUpMilliseconds;
        var stopwatch = Stopwatch.StartNew();
        for (int step = 0; stopwatch.ElapsedMilliseconds < milliseconds; step++)
        {
            if (step % DecodeSteps == 0)
            {
                _session.Reset();
            }

            _session.Process([WarmUpDecodeTokenId]);
        }

        _session.Reset();
    }

    /// <summary>The timed prefills after the warm-up (the first one and <see cref="PrefillRepeats"/> more), sorted.</summary>
    private List<double> MeasurePrefills(double firstSeconds, CancellationToken cancellationToken)
    {
        var seconds = new List<double>(PrefillRepeats + 1) { firstSeconds };
        var gpuMilliseconds = new List<double>(PrefillRepeats);
        for (int repeat = 0; repeat < PrefillRepeats; repeat++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            _session.Reset();
            seconds.Add(TimeSeconds(() => _session.Process(_promptTokens)));
            gpuMilliseconds.Add(ProfiledSegments.Sum(segment => segment.LastGpuMs));
        }

        if (Environment.GetEnvironmentVariable(StepsVariable) == "1")
        {
            // In run order, wall time and the last pass's GPU time of each repeat (#1316): a GPU time that steps down from run to run
            // is the device's clock ramp, a gap between the two the host's share.
            _log.WriteLine("prefill ms per repeat (wall/GPU): " + string.Join(" ", seconds.Skip(1).Zip(gpuMilliseconds,
                (wall, gpu) => $"{wall * 1000:F2}/{gpu:F2}")));
        }

        seconds.Sort();
        return seconds;
    }

    private DecodeMeasurement MeasureDecode(CancellationToken cancellationToken)
    {
        int runs = DecodeRuns;
        var stepSeconds = new List<double>(DecodeSteps * runs);
        var gpuMilliseconds = new List<double>(DecodeSteps * runs);
        var runSeconds = new List<double>(runs);
        for (int run = 0; run < runs; run++)
        {
            _session.Reset();
            _session.Process(_promptTokens);
            if (run == 0)
            {
                ResetProfiles();
                _session.Compiled.TakeSegmentTimings();
            }

            double seconds = 0;
            for (int step = 0; step < DecodeSteps; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int token = _promptTokens[step % _promptTokens.Length];
                double stepTime = TimeSeconds(() => _session.Process([token]));
                seconds += stepTime;
                stepSeconds.Add(stepTime);
                gpuMilliseconds.Add(ProfiledSegments.Sum(segment => segment.LastGpuMs));
            }

            runSeconds.Add(seconds);
        }

        if (Environment.GetEnvironmentVariable(StepsVariable) == "1")
        {
            _log.WriteLine("decode GPU ms per step: " + string.Join(" ", gpuMilliseconds.Select(milliseconds => milliseconds.ToString("F2"))));
        }

        return new DecodeMeasurement(stepSeconds, gpuMilliseconds, runSeconds);
    }

    private string FormatSummary(List<double> prefillSeconds, DecodeMeasurement decode)
    {
        double bestPrefillSeconds = prefillSeconds[0];
        double medianPrefillSeconds = Median(prefillSeconds);
        int promptTokens = _promptTokens.Length;
        var steps = decode.SortedStepSeconds;
        var gpu = decode.SortedGpuMilliseconds;
        double meanTokensPerSecond = steps.Count / decode.TotalSeconds;
        var prefillRates = prefillSeconds.Select(seconds => promptTokens / seconds).ToList();
        var decodeRates = decode.RunSeconds.Select(seconds => DecodeSteps / seconds).ToList();
        return $"prefill {promptTokens} tok: best {bestPrefillSeconds * 1000:F0} ms = {promptTokens / bestPrefillSeconds:F1} tok/s"
            + $" | decode: best {1 / steps[0]:F2}, median {1 / Median(steps):F2}, mean {meanTokensPerSecond:F2} tok/s"
            + $" | GPU ms/step: best {gpu[0]:F2}, median {Median(gpu):F2}, wall best {steps[0] * 1000:F2}"
            + $" | prefill median of {prefillSeconds.Count}: {medianPrefillSeconds * 1000:F1} ms = {promptTokens / medianPrefillSeconds:F1} tok/s"
            + $" | per run: prefill {prefillRates.Average():F1} ± {StandardDeviation(prefillRates):F1} tok/s of {prefillRates.Count},"
            + $" decode {decodeRates.Average():F2} ± {StandardDeviation(decodeRates):F2} tok/s of {decodeRates.Count}"
            + $" ({string.Join(", ", decodeRates.Select(rate => rate.ToString("F2")))})";
    }

    private static double Median(IReadOnlyList<double> sorted)
    {
        return sorted[sorted.Count / 2];
    }

    /// <summary>Sample standard deviation (n - 1), as llama-bench reports it; 0 for fewer than two values.</summary>
    private static double StandardDeviation(IReadOnlyList<double> values)
    {
        if (values.Count < 2)
        {
            return 0;
        }

        double mean = values.Average();
        return Math.Sqrt(values.Sum(value => (value - mean) * (value - mean)) / (values.Count - 1));
    }

    private void ResetProfiles()
    {
        foreach (var segment in ProfiledSegments)
        {
            segment.ResetProfile();
        }
    }

    private void PrintProfiles(string phase)
    {
        // SHARPLIGHT_PROFILE_TOP=n prints the n heaviest entries instead of 30 (the Vulkan entries are per node).
        int top = int.TryParse(Environment.GetEnvironmentVariable(ProfileTopVariable), out int n) && n > 0 ? n : 30;
        foreach (var segment in ProfiledSegments.Where(segment => segment.Profile))
        {
            _log.WriteLine($"--- {phase} profile, segment {segment.Segment.Index}");
            _log.WriteLine(segment.ProfileReport(top));
        }
    }

    private void PrintSegmentStatistics()
    {
        bool dumpSchedule = Environment.GetEnvironmentVariable(DumpScheduleVariable) == "1";
        foreach (var segment in ProfiledSegments)
        {
            var (dispatches, barriers) = segment.Stats(1);
            string provider = ProviderOf(segment);
            _log.WriteLine(provider == CudaProvider.ProviderName
                ? $"segment {segment.Segment.Index}: {dispatches} launches per step (cuda, one stream)"
                : $"segment {segment.Segment.Index}: {dispatches} dispatches, {barriers} barriers per step{(provider == VulkanProvider.ProviderName ? "" : $" ({provider})")}");
            if (dumpSchedule)
            {
                PrintSchedule(segment);
            }
        }
    }

    private void PrintSchedule(IProfiledSegment segment)
    {
        foreach (var (name, barrierBefore) in segment.Schedule())
        {
            if (barrierBefore)
            {
                _log.WriteLine("--- barrier");
            }

            _log.WriteLine($"    {name}");
        }
    }

    private sealed class DecodeMeasurement
    {
        public DecodeMeasurement(List<double> stepSeconds, List<double> gpuMilliseconds, IReadOnlyList<double> runSeconds)
        {
            TotalSeconds = stepSeconds.Sum();
            RunSeconds = runSeconds;
            stepSeconds.Sort();
            gpuMilliseconds.Sort();
            SortedStepSeconds = stepSeconds;
            SortedGpuMilliseconds = gpuMilliseconds;
        }

        public double TotalSeconds { get; }

        public IReadOnlyList<double> RunSeconds { get; }

        public IReadOnlyList<double> SortedStepSeconds { get; }

        public IReadOnlyList<double> SortedGpuMilliseconds { get; }
    }
}
