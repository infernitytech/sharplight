using System.Diagnostics;
using Sharplight.Shaders;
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
        // Compiles still queued or running (lazy kernels, pipeline prefetches) must not outlive the runner: a Slang compile running
        // while the native library's globals are destroyed crashed the process after every test passed (#853). The library's
        // ProcessExit hook does the same, but its wait would count against xUnit's shutdown limit.
        if (!SlangWorkerPool.Shared.Shutdown(SlangWorkerPool.DefaultShutdownWait))
        {
            Console.WriteLine("Slang compiles were still running after the last test");
        }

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
