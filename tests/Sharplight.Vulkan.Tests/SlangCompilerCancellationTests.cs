using System.Globalization;
using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Kernels queued by a load that was cancelled before their compilation started are skipped, so the compile workers become idle soon
/// after the cancel, and a later request compiles them again (#682).
/// </summary>
public sealed class SlangCompilerCancellationTests
{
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

    // Values no other test compiles, so neither the artifact store nor another compiler's memory has them.
    private static readonly string s_salt = Guid.NewGuid().ToString("N")[..8];

    [Fact]
    public void CancelledLoadsSkipTheirQueuedKernels()
    {
        const int Kernels = 48;
        var pool = new SlangWorkerPool(1, 60_000);
        var compiler = new SlangCompiler(null, null, pool);
        using var cts = new CancellationTokenSource();
        var kernels = Enumerable.Range(0, Kernels).Select(i => Compile(compiler, i, cts.Token)).ToList();
        kernels[0].Wait(TestContext.Current.CancellationToken);
        cts.Cancel();

        // One kernel may be compiling at the cancel; the rest are skipped without compiling.
        Assert.True(SpinWait.SpinUntil(() => pool.Queued == 0 && pool.Running == 0, TimeSpan.FromSeconds(10)),
            $"{pool.Queued} jobs queued, {pool.Running} running 10 s after the cancel");
        int skipped = kernels.Count(k => k.CodeTask.IsCanceled || k.CodeTask.Exception?.InnerException is OperationCanceledException);
        int compiled = kernels.Count(k => k.CodeTask.IsCompletedSuccessfully);
        TestContext.Current.TestOutputHelper?.WriteLine($"{compiled} compiled, {skipped} skipped");
        Assert.Equal(Kernels, skipped + compiled);
        Assert.True(skipped >= Kernels - 3, $"only {skipped} of {Kernels} kernels were skipped");

        // A later load queues the skipped kernels again and gets them.
        var again = Enumerable.Range(0, Kernels).Select(i => Compile(compiler, i, CancellationToken.None)).ToList();
        Assert.All(again, kernel => Assert.True(kernel.Code.Length > 0));
    }

    [Fact]
    public void KernelsAnotherLoadStillWantsAreCompiled()
    {
        const int Kernels = 16;
        var pool = new SlangWorkerPool(1, 60_000);
        var compiler = new SlangCompiler(null, null, pool);
        using var blocker = new ManualResetEventSlim();
        // Hold the only worker, so every kernel below is still queued at the cancel.
        pool.Enqueue(() => blocker.Wait(TimeSpan.FromSeconds(30)), _ => { });
        using var cancelled = new CancellationTokenSource();
        using var live = new CancellationTokenSource();
        var first = Enumerable.Range(1000, Kernels).Select(i => Compile(compiler, i, cancelled.Token)).ToList();
        var second = Enumerable.Range(1000, Kernels / 2).Select(i => Compile(compiler, i, live.Token)).ToList();
        cancelled.Cancel();
        blocker.Set();

        // The kernels the live load shares are the same instances and compile; the others are skipped.
        Assert.All(second, (kernel, i) => Assert.Same(first[i], kernel));
        Assert.All(second, kernel => Assert.True(kernel.Code.Length > 0));
        Assert.True(SpinWait.SpinUntil(() => pool.Queued == 0 && pool.Running == 0, TimeSpan.FromSeconds(10)));
        Assert.All(first.Skip(Kernels / 2), kernel => Assert.ThrowsAny<OperationCanceledException>(() => kernel.Code));
    }

    private static CompiledKernel Compile(SlangCompiler compiler, int i, CancellationToken cancellationToken)
        => compiler.Compile($"cancel_{s_salt}.slang", Source, "main", ShaderTarget.SpirV,
            new Dictionary<string, string> { ["VALUE"] = i.ToString(CultureInfo.InvariantCulture) + ".0", ["SALT_" + s_salt] = "1" }, null, cancellationToken);
}
