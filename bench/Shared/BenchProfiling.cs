using Sharplight.Runtime;

namespace Sharplight.Bench;

/// <summary>Per-launch GPU timing of compiled segments for the bench tools (linked as a source file by the bench projects).</summary>
internal static class BenchProfiling
{
    /// <summary>Clears a segment's profile and turns per-launch timing on or off; a segment without profiling is left alone.</summary>
    /// <param name="segment">The segment.</param>
    /// <param name="on">Time every launch from now on.</param>
    public static void SetProfile(ICompiledSegment segment, bool on)
    {
        if (segment is IProfiledSegment profiled)
        {
            profiled.ResetProfile();
            profiled.Profile = on;
        }
    }
}
