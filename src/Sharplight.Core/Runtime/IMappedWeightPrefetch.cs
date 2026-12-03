using Sharplight.Models;

namespace Sharplight.Runtime;

/// <summary>
/// A device that brings the memory-mapped weights it will wrap into memory itself (Metal, #936): <see cref="CompiledModel"/> starts it when the
/// placement is known, so the reads overlap graph lowering and kernel loads instead of following them.
/// </summary>
internal interface IMappedWeightPrefetch
{
    /// <summary>
    /// Starts bringing in the mappings of <paramref name="weights"/> (the weights of the segments placed on this device) in the background, or
    /// returns null when there is nothing to do. Disposing the result stops the reads and waits for those in flight; the caller disposes it
    /// once the device's segments are compiled (or the compilation failed), before the mapped files can close.
    /// </summary>
    /// <param name="weights">The weights the device's segments read.</param>
    /// <param name="options">The compile options (cancellation, timing log).</param>
    public IDisposable? StartMappedWeightPrefetch(IReadOnlyCollection<WeightInfo> weights, CompileOptions options);
}
