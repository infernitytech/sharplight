using System.Diagnostics;
using System.Reflection;
using Sharplight.Runtime;
using Xunit.v3;

[assembly: Sharplight.Tests.DeviceMemoryTrace]

namespace Sharplight.Tests;

/// <summary>
/// <c>SHARPLIGHT_TEST_MEMORY_TRACE=1</c> (or a file path): after every test, one line with the elapsed minutes, the tests running at
/// that moment, the device memory the process holds (<see cref="DeviceMemoryInfo.UsedByUs"/>, the provider's own allocation figure)
/// and the device-wide usage of every device <see cref="TestGpu.Open"/> opened, and the test's name, on stderr (or appended to the
/// file). Memory that climbs over a suite and never falls shows which test left device memory behind (#1289). A linked source
/// file: every test project that links <c>tests/Shared/TestGpu.cs</c> links this one too and gets the hook for the whole assembly.
/// </summary>
[AttributeUsage(AttributeTargets.Assembly | AttributeTargets.Class | AttributeTargets.Method, AllowMultiple = false)]
internal sealed class DeviceMemoryTraceAttribute : BeforeAfterTestAttribute
{
    private static readonly string? s_target = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_MEMORY_TRACE") is { Length: > 0 } value
        && value != "0"
            ? value
            : null;

    private static readonly Stopwatch s_clock = Stopwatch.StartNew();
    private static readonly Lock s_lock = new();
    private static int s_running;

    /// <inheritdoc/>
    public override void Before(MethodInfo methodUnderTest, IXunitTest test)
    {
        if (s_target is not null)
        {
            Interlocked.Increment(ref s_running);
        }
    }

    /// <inheritdoc/>
    public override void After(MethodInfo methodUnderTest, IXunitTest test)
    {
        if (s_target is null)
        {
            return;
        }

        int running = Interlocked.Decrement(ref s_running) + 1;
        var devices = string.Join(" ", TestGpu.Opened.Select(Describe));
        var line = $"[memtrace] {s_clock.Elapsed.TotalMinutes:F2} min, running {running}, {devices} | {test.TestDisplayName}";
        lock (s_lock)
        {
            if (s_target is "1" or "stderr")
            {
                Console.Error.WriteLine(line);
            }
            else
            {
                File.AppendAllText(s_target, line + Environment.NewLine);
            }
        }
    }

    private static string Describe(IComputeDevice device)
    {
        try
        {
            var memory = device.GetMemoryInfo();
            return $"ours {memory.UsedByUs >> 20} MiB, device {memory.Usage >> 20}/{memory.Total >> 20} MiB";
        }
        catch (Exception error)
        {
            return $"({error.GetType().Name}: {error.Message})";
        }
    }
}
