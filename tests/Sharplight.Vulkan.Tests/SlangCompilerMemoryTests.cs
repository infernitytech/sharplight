using System.Globalization;
using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>Compiled kernels leave no native memory behind (#432: each one kept its Slang session, at least 4 MB).</summary>
public sealed class SlangCompilerMemoryTests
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
        Assert.SkipUnless(OperatingSystem.IsLinux(), "Reads the process memory from /proc");
        // Every worker of the pool has compiled before the first reading: global sessions stay.
        Compile(0, 64);
        long before = AnonymousMemory();
        Compile(64, Kernels);
        long grown = AnonymousMemory() - before;
        TestContext.Current.TestOutputHelper?.WriteLine($"{Kernels} kernels: {grown >> 20} MB");
        Assert.True(grown < Kernels * (2L << 20), $"{Kernels} kernels left {grown >> 20} MB");
    }

    private static void Compile(int first, int count)
    {
        var compiler = new SlangCompiler();
        var kernels = Enumerable.Range(first, count)
            .Select(i => compiler.Compile("memory.slang", Source, "main", ShaderTarget.SpirV, new Dictionary<string, string> { ["VALUE"] = i.ToString(CultureInfo.InvariantCulture) }))
            .ToList();
        Assert.All(kernels, kernel => Assert.True(kernel.Code.Length > 0));
    }

    private static long AnonymousMemory()
    {
        string line = File.ReadLines("/proc/self/status").First(l => l.StartsWith("RssAnon:", StringComparison.Ordinal));
        return long.Parse(line.Split([' ', '\t'], StringSplitOptions.RemoveEmptyEntries)[1], CultureInfo.InvariantCulture) << 10;
    }
}
