using Sharplight.Graph;

namespace Sharplight.Runtime;

/// <summary>
/// Optional capability of an <see cref="ICompiledSegment"/>: filling a byte range of an input from a byte range of another segment's output
/// in device memory, also of another <see cref="CompiledModel"/> (<see cref="CompiledModel.TrySetInputFrom"/>, #950: a block drafter's context
/// pass reads the target's hidden taps without a round trip through host memory).
/// </summary>
internal interface IDeviceInputCopySegment
{
    /// <summary>
    /// Copies <paramref name="bytes"/> bytes of <paramref name="producer"/>'s output <paramref name="output"/> (dense logical layout, from
    /// <paramref name="outputByteOffset"/>, as its last execution left it) into this segment's input <paramref name="input"/> at
    /// <paramref name="inputByteOffset"/>, for the next execution, as <see cref="ICompiledSegment.SetInput"/> would with the same bytes.
    /// The producer may execute again right after the return: the copy is complete then, or (Vulkan, #1496: both segments submit to the
    /// device's one queue) ordered before every later submission, so the producer's next execution cannot overwrite the bytes first.
    /// </summary>
    /// <returns>False when nothing was copied: the producer's memory is not reachable from this segment (another device or provider), or the
    /// ranges exceed either buffer. The caller then passes the value through host memory.</returns>
    public bool TryCopyInputFrom(Value input, long inputByteOffset, ICompiledSegment producer, Value output, long outputByteOffset, long bytes);
}
