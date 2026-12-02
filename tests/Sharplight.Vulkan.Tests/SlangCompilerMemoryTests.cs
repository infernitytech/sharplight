using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Compiled kernels leave no native memory behind (#432: each one kept its Slang session, at least 4 MB), and idle compile workers
/// release their global sessions (#640: ~190 MB each, eight of them kept for the life of the process).
/// Linux reads the anonymous resident memory; macOS the malloc zones' live bytes (#672): its allocator keeps freed memory in the
/// footprint unless the process started with <c>MallocSpaceEfficient=1</c> (#809), so the footprint is only printed there.
/// </summary>
public sealed partial class SlangCompilerMemoryTests
{
    private const int Kernels = 192;

    private const string Source = """
        #include "common.slang"
        struct Params { float* x; float* y; uint n; };
        [[vk::push_constant]] Params p;
        [shader("compute")] [numthreads(64, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID)
        {
            float s = VALUE;
            for (uint i = 0; i < p.n; i++) { s += p.x[id.x * 8 + i] * sin(s); }
            p.y[id.x] = s;
        }
        """;

    [Fact]
    public void CompiledKernelsReleaseTheirSessions()
    {
        Assert.SkipUnless(CanMeasure, "Reads the process memory from /proc or the macOS malloc zones");
        // Every worker of the pool has compiled before the first reading: global sessions stay.
        Compile(0, 64);
        long before = NativeMemory();
        Compile(64, Kernels);
        long grown = NativeMemory() - before;
        TestContext.Current.TestOutputHelper?.WriteLine($"{Kernels} kernels: {grown >> 20} MB");
        Assert.True(grown < Kernels * (2L << 20), $"{Kernels} kernels left {grown >> 20} MB");
    }

    [Fact]
    public void IdleWorkersReleaseTheirGlobalSessions()
    {
        Assert.SkipUnless(CanMeasure, "Reads the process memory from /proc or the macOS malloc zones");
        var pool = SlangWorkerPool.Shared;
        Compile(1000, 64);
        int live = pool.LiveSessions;
        long busy = NativeMemory();
        string busyFootprint = FootprintText();
        Assert.True(live > 0, "no worker holds a global session after compiling");
        var wait = System.Diagnostics.Stopwatch.StartNew();
        while ((pool.LiveSessions > 0 || pool.Workers > 0) && wait.Elapsed < TimeSpan.FromSeconds(60))
        {
            Thread.Sleep(100);
        }

        long idle = NativeMemory();
        TestContext.Current.TestOutputHelper?.WriteLine(
            $"{live} global sessions: {busy >> 20} MB {MemoryKind} while compiling{busyFootprint}, {idle >> 20} MB after {wait.Elapsed.TotalSeconds:F1} s idle{FootprintText()}");
        Assert.Equal(0, pool.LiveSessions);
        Assert.Equal(0, pool.Workers);
        Assert.True(busy - idle > live * (64L << 20), $"releasing {live} global sessions returned {(busy - idle) >> 20} MB");

        // Workers start again on demand.
        Compile(2000, 8);
    }

    private static void Compile(int first, int count)
    {
        var compiler = new SlangCompiler();
        var kernels = Enumerable.Range(first, count)
            .Select(i => compiler.Compile("memory.slang", Source, "main", ShaderTarget.SpirV, new Dictionary<string, string> { ["VALUE"] = i.ToString(CultureInfo.InvariantCulture) }))
            .ToList();
        Assert.All(kernels, kernel => Assert.True(kernel.Code.Length > 0));
    }

    private static bool CanMeasure => OperatingSystem.IsLinux() || OperatingSystem.IsMacOS();

    private static string MemoryKind => OperatingSystem.IsMacOS() ? "malloc in use" : "anonymous";

    /// <summary>Linux: resident anonymous memory; macOS: live bytes of every malloc zone (what Slang allocated and still holds).</summary>
    private static long NativeMemory()
    {
        if (OperatingSystem.IsMacOS())
        {
            MallocZoneStatistics(0, out var stats);
            return (long)stats.SizeInUse;
        }

        string line = File.ReadLines("/proc/self/status").First(l => l.StartsWith("RssAnon:", StringComparison.Ordinal));
        return long.Parse(line.Split([' ', '\t'], StringSplitOptions.RemoveEmptyEntries)[1], CultureInfo.InvariantCulture) << 10;
    }

    /// <summary>macOS: ", footprint N MB" (<c>phys_footprint</c>, what Activity Monitor shows); "" elsewhere.</summary>
    private static string FootprintText()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return "";
        }

        // rusage_info_v0: 16-byte uuid, then u64 user / system time, idle / interrupt wakeups, pageins, wired, resident, phys_footprint.
        Span<ulong> info = stackalloc ulong[12];
        return ProcPidRusage(Environment.ProcessId, 0, ref info[0]) == 0 ? $", footprint {info[9] >> 20} MB" : "";
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MallocStatistics
    {
        public uint BlocksInUse;
        public nuint SizeInUse;
        public nuint MaxSizeInUse;
        public nuint SizeAllocated;
    }

    /// <summary><c>malloc_zone_statistics(NULL, ...)</c>: the sum over every zone.</summary>
    [LibraryImport("/usr/lib/libSystem.dylib", EntryPoint = "malloc_zone_statistics")]
    private static partial void MallocZoneStatistics(nint zone, out MallocStatistics stats);

    [LibraryImport("/usr/lib/libSystem.dylib", EntryPoint = "proc_pid_rusage")]
    private static partial int ProcPidRusage(int pid, int flavor, ref ulong buffer);
}
