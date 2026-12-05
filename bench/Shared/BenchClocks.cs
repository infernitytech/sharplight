using System.Diagnostics;
using Sharplight.Cuda;
using Sharplight.Vulkan;

namespace Sharplight.Bench;

/// <summary>
/// Raises the GPU clocks before a bench tool times steps (#632, linked as a source file by the bench projects that reference the Vulkan and
/// CUDA providers). An NVIDIA GPU that idled for a few seconds (the compile, a forced pause) runs at a low performance state under Vulkan
/// and needs ~0.2 s of load to leave it, so the first timed steps ran up to 9x slower (RTX 4090, Qwen3-0.6B Q8_0, one row: 12.8 vs 1.42 ms
/// for the first three steps; benchmarks §288 for the RTX PRO 6000); CUDA's SM clock boosts in steps after a few hundred ms of load (#1316).
/// <see cref="Raise"/> repeats an untimed step for <see cref="Milliseconds"/> before the first measurement and before every later one that
/// follows a pause of more than <see cref="IdleThreshold"/>, the rule of <c>sharplight --bench</c>'s <c>SHARPLIGHT_BENCH_WARMUP_MS</c>.
/// </summary>
internal sealed class BenchClocks
{
    /// <summary>The default warm-up (<c>--warmup-ms</c>), as <c>sharplight --bench</c>'s.</summary>
    public const int DefaultMilliseconds = 1000;

    /// <summary>
    /// A pause longer than this between measurements warms up again. §288: 1 s of idle left the clocks up on the RTX PRO 6000, 3 s did not.
    /// </summary>
    public static readonly TimeSpan IdleThreshold = TimeSpan.FromMilliseconds(500);

    private readonly bool _applies;
    private Stopwatch? _sinceBusy;

    /// <summary>Creates the warm-up rule of one device.</summary>
    /// <param name="providerName">The provider the steps run on: Vulkan and CUDA warm up, the rest (CPU, Metal) does not.</param>
    /// <param name="milliseconds">How long each warm-up runs; 0 switches it off.</param>
    public BenchClocks(string providerName, int milliseconds)
    {
        Milliseconds = milliseconds;
        _applies = milliseconds > 0 && providerName is VulkanProvider.ProviderName or CudaProvider.ProviderName;
    }

    /// <summary>How long each warm-up runs.</summary>
    public int Milliseconds { get; }

    /// <summary>Total untimed warm-up time so far, printed by the tools next to their results.</summary>
    public TimeSpan Spent { get; private set; }

    /// <summary>Number of warm-ups run so far.</summary>
    public int Count { get; private set; }

    /// <summary>
    /// Runs <paramref name="step"/> untimed until <see cref="Milliseconds"/> passed or it returns false, if this is the first measurement or the
    /// device may have idled since the last <see cref="MarkBusy"/>; then marks the device busy.
    /// </summary>
    /// <param name="step">
    /// One untimed step of the measurement that follows (same shape, so nothing new is recorded); returns false when no further step may run
    /// (a context that would overflow).
    /// </param>
    public void Raise(Func<bool> step)
    {
        if (_applies && (_sinceBusy is null || _sinceBusy.Elapsed > IdleThreshold))
        {
            var stopwatch = Stopwatch.StartNew();
            while (stopwatch.ElapsedMilliseconds < Milliseconds && step())
            {
            }

            Spent += stopwatch.Elapsed;
            Count++;
        }

        MarkBusy();
    }

    /// <summary>Notes that the device just finished work (the end of a timed measurement), so a measurement right after it needs no warm-up.</summary>
    public void MarkBusy() => _sinceBusy = Stopwatch.StartNew();
}
