using System.Diagnostics;
using Sharplight.Vulkan.Tests;

[assembly: AssemblyFixture(typeof(DeviceTeardown))]

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Disposes the Vulkan devices still open (<see cref="Gpu"/>'s shared one) after the last test, while the runner still waits. Left to the
/// library's <see cref="AppDomain.ProcessExit"/> hook, their last pipeline cache save and pipeline destruction count against xUnit's
/// shutdown limit: from 11 s on it prints "Foreground threads were left running" and exits 1 with every test passed, although no
/// foreground thread exists (MoltenVK, #576).
/// </summary>
public sealed class DeviceTeardown : IDisposable
{
    /// <summary>Teardowns longer than this are printed.</summary>
    private static readonly TimeSpan ReportFrom = TimeSpan.FromSeconds(1);

    /// <inheritdoc/>
    public void Dispose()
    {
        long start = Stopwatch.GetTimestamp();
        VulkanShutdown.DisposeOpen();
        var elapsed = Stopwatch.GetElapsedTime(start);
        if (elapsed >= ReportFrom)
        {
            Console.WriteLine($"Device teardown after the last test: {elapsed.TotalSeconds:F1} s");
        }

        // Read by tools/xunit-run.py (#581); after the teardown, whose last cache save counts.
        Console.WriteLine($"Vulkan pipelines: {PipelineStatistics.Describe()}");
    }
}
