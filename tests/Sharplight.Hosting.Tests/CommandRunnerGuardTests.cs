using System.CommandLine;
using Sharplight.Samples;
using Sharplight.Shaders;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// The command-line tools' error mapping (<see cref="CommandRunner.Guard"/>): a kernel this process cannot compile (no Slang, #798) is
/// reported as <c>error: message</c>, also when the load wraps it (#848), and not as an unhandled exception.
/// </summary>
public sealed class CommandRunnerGuardTests
{
    private static Task<int> Invoke(Exception error)
        => CommandRunner.Guard((_, _) => Task.FromException<int>(error))(new RootCommand().Parse([]), TestContext.Current.CancellationToken);

    [Fact]
    public async Task AMissingKernelCompilerIsARuntimeError()
    {
        var missing = new KernelCompilerUnavailableException("Kernel data.slang:fill (SpirV) is not among the model's precompiled kernels");
        Assert.Equal(ExitCodes.RuntimeError, await Invoke(missing));
        Assert.Equal(ExitCodes.RuntimeError, await Invoke(new AggregateException(new InvalidOperationException("load failed", missing))));
    }

    [Fact]
    public async Task OtherExceptionsStillPropagate()
        => await Assert.ThrowsAsync<InvalidOperationException>(() => Invoke(new InvalidOperationException("unexpected")));
}
