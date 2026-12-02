using System.Collections.Concurrent;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A process without Slang (Android, #798) runs the kernels a package or the artifact store holds, and fails every other kernel with a
/// <see cref="KernelCompilerUnavailableException"/> naming the kernel and how to precompile. No device needed (the device form is in
/// <see cref="TwoStagePrecompilationTests"/>).
/// </summary>
public sealed class NoKernelCompilerTests
{
    private const string Source = """
        #include "common.slang"
        struct Params { float* x; float* y; };
        [[vk::push_constant]] Params p;
        [shader("compute")] [numthreads(64, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) { p.y[id.x] = p.x[id.x] * VALUE; }
        """;

    // A kernel no other test compiles, so no compiler's memory holds it.
    private static readonly string s_salt = Guid.NewGuid().ToString("N")[..8];

    [Fact]
    public void StoredKernelsLoadAndMissingOnesFailWithThePrecompileHint()
    {
        var cache = new DictionaryCache();
        var compiled = Compile(new SlangCompiler(), cache).Code;
        // The cache is given the kernel by a completion callback.
        Assert.True(SpinWait.SpinUntil(() => !cache.Entries.IsEmpty, TimeSpan.FromSeconds(10)));

        try
        {
            KernelCompiler.Override = false;
            Assert.False(KernelCompiler.IsAvailable);

            // Fresh compilers (as a new device has): the stored kernel needs no compiler.
            var stored = Compile(new SlangCompiler(), cache);
            Assert.True(stored.FromCache);
            Assert.Equal(compiled, stored.Code);

            // The Vulkan provider's compiler names its precompile profiles.
            var vulkan = new SpirvCodeGenerator(32, 32768, new HashSet<string> { DeviceFeatures.Float16 }, 0, 0, 0, false, 1024).Compiler;
            var missing = Compile(vulkan, null);
            var error = Assert.Throws<KernelCompilerUnavailableException>(() => missing.Code);
            Assert.Contains($"nokc_{s_salt}.slang:main", error.Message, StringComparison.Ordinal);
            Assert.Contains("disabled by a test", error.Message, StringComparison.Ordinal);
            Assert.Contains("sharplight-convert precompile <model>.slm --profile vulkan:android-adreno|", error.Message, StringComparison.Ordinal);
            Assert.Contains("android-mali", error.Message, StringComparison.Ordinal);
            Assert.Contains(SpirvCodeGenerator.MissingCompilerHint, error.Message, StringComparison.Ordinal);

            // Not remembered as failed: a later request with the kernel stored gets it from the same compiler.
            var later = Compile(vulkan, cache);
            Assert.NotSame(missing, later);
            Assert.Equal(compiled, later.Code);
        }
        finally
        {
            KernelCompiler.Override = null;
        }

        Assert.True(KernelCompiler.IsAvailable, KernelCompiler.UnavailableReason);
    }

    [Fact]
    public void OtherCompilersGiveTheProviderNeutralHint()
    {
        try
        {
            KernelCompiler.Override = false;
            var error = Assert.Throws<KernelCompilerUnavailableException>(() => Compile(new SlangCompiler(), null, "2.0").Code);
            Assert.EndsWith(SlangCompiler.DefaultMissingCompilerHint, error.Message, StringComparison.Ordinal);
        }
        finally
        {
            KernelCompiler.Override = null;
        }
    }

    [Fact]
    public void TheSystemHasTheCompilerHere()
    {
        // The test host ships Slang (NuGet runtime assets), so the real probe finds it.
        Assert.Null(KernelCompiler.UnavailableReason);
        Assert.Contains("slang-compiler", KernelCompiler.LibraryFileName, StringComparison.Ordinal);
    }

    private static CompiledKernel Compile(SlangCompiler compiler, ICompilationCache? cache, string value = "3.0")
        => compiler.Compile($"nokc_{s_salt}.slang", Source, "main", ShaderTarget.SpirV,
            new Dictionary<string, string> { ["VALUE"] = value, ["SALT_" + s_salt] = "1" }, cache);

    private sealed class DictionaryCache : ICompilationCache
    {
        public ConcurrentDictionary<string, ReadOnlyMemory<byte>> Entries { get; } = new();

        public bool TryGet(string key, out ReadOnlyMemory<byte> data) => Entries.TryGetValue(key, out data);

        public void Put(string key, ReadOnlyMemory<byte> data) => Entries[key] = data;
    }
}
