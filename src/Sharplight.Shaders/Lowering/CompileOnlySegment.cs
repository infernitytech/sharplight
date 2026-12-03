using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

/// <summary>A segment compiled for a device profile (the compile-only devices of the GPU providers): its kernels exist, nothing else; it cannot run.</summary>
internal sealed class CompileOnlySegment(GraphSegment segment, KernelProgram program) : ICompiledSegment
{
    public GraphSegment Segment { get; } = segment;

    /// <summary>Kernel launches of the lowered program (diagnostics).</summary>
    public int Launches { get; } = program.Launches.Count;

    /// <summary>
    /// The buffers a device with this profile would allocate for the segment, in the program's order (diagnostics, #990): weights after
    /// splitting, each state, the activation arena, inputs, outputs. Sizes only, so the program is not kept alive.
    /// </summary>
    public IReadOnlyList<CompiledBufferSize> Buffers { get; } = [.. program.Buffers.Select(b => new CompiledBufferSize(b.Kind, b.Name, b.Bytes))];

    public long DeviceMemoryBytes => 0;

    /// <summary>False: the segment has no device to run on.</summary>
    public bool CanExecute => false;

    public void SetInput(Value value, ReadOnlySpan<byte> data) => throw NotRunnable();

    public void Execute(RunParameters parameters) => throw NotRunnable();

    public void GetOutput(Value value, Span<byte> destination) => throw NotRunnable();

    /// <summary>Does nothing: the segment owns no state.</summary>
    public void ResetState()
    {
    }

    public void Dispose()
    {
    }

    private static NotSupportedException NotRunnable()
        => new("This segment was compiled for a device profile (offline precompilation) and cannot run.");
}
