using Sharplight.Runtime;

namespace Sharplight.Shaders;

/// <summary>Waits for the kernels of compile-only devices.</summary>
internal static class KernelWait
{
    /// <summary>Waits for all kernels, reporting <see cref="LoadStage.Compiling"/>.</summary>
    /// <param name="kernels">The kernels.</param>
    /// <param name="options">The progress receiver and the cancellation.</param>
    /// <param name="device">Device name of the reports.</param>
    /// <exception cref="KernelCompilationException">Slang rejected one of the kernels.</exception>
    public static void All(IReadOnlyList<CompiledKernel> kernels, CompileOptions options, string device)
    {
        options.CancellationToken.ThrowIfCancellationRequested();
        var progress = new LoadProgressCounter(options.Progress, LoadStage.Compiling, kernels.Count, device, kernels.Count(k => k.FromCache));
        foreach (var kernel in kernels)
        {
            kernel.Wait(options.CancellationToken);
            progress.Add();
        }
    }
}
