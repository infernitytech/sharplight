using System.Diagnostics.CodeAnalysis;
using Sharplight.Runtime;

namespace Sharplight.Tests;

/// <summary>
/// Skips a model case whose CPU load does not fit the host's memory (shared as a linked source file). The CPU reads mapped weights in place, but the
/// planner still counts them against the physical memory, which a control group's limit bounds: the nightly runs the model suites under
/// <c>MemoryMax=24G</c> (tools/nightly/run.py), less than the 45-62 GiB releases need (#1129, #1414). The planner's refusal is correct there, so the
/// case reports a skip naming the host memory figures; without the cap (agent sessions on bigmem hosts) it runs.
/// </summary>
internal static class HostMemoryFit
{
    /// <summary>Runs <paramref name="create"/> (typically <c>CreateSession</c> of a CPU-placed model) and skips the case if it throws
    /// <see cref="InsufficientMemoryException"/>.</summary>
    public static T OrSkip<T>(Func<T> create, IComputeDevice cpu, string what)
    {
        try
        {
            return create();
        }
        catch (InsufficientMemoryException error)
        {
            Skip(error, cpu, what);
            throw;
        }
    }

    /// <summary>Skips the case with <paramref name="error"/>'s message and the CPU device's total and available memory.</summary>
    [DoesNotReturn]
    public static void Skip(InsufficientMemoryException error, IComputeDevice cpu, string what)
    {
        const double GiB = 1024.0 * 1024 * 1024;
        Assert.Skip($"{what} (CPU): {error.Message} Host memory for this process: {cpu.Info.TotalMemory / GiB:F1} GiB total, "
            + $"{cpu.AvailableMemory / GiB:F1} GiB available (a cgroup limit bounds both).");
    }
}
