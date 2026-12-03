using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

/// <summary>The input and output buffers of a compiled segment that live in the memory of its graph's <see cref="SegmentIoPlan"/>.</summary>
internal static class SegmentIoBuffers
{
    /// <summary>
    /// The buffers of <paramref name="program"/> that hold exactly one boundary value the plan gives a place, with their offsets in the
    /// shared memory and whether the host sets them. Empty for streamed and sparse compilations, which run between the plan's segments.
    /// </summary>
    public static IReadOnlyDictionary<BufferDecl, (long Offset, bool HostInput)> Of(KernelProgram program, GraphSegment segment, CompileOptions options)
    {
        var placed = new Dictionary<BufferDecl, (long Offset, bool HostInput)>();
        if (options.SegmentIo is not { } io || options.StateScope is null || options.StreamWeights)
        {
            return placed;
        }

        foreach (var buffer in program.InputRefs.Concat(program.OutputRefs).GroupBy(kv => kv.Value.Buffer))
        {
            var refs = buffer.ToList();
            if (refs is [{ Value.ByteOffset: 0 } only] && buffer.Key.Kind is BufferKind.Input or BufferKind.Output
                && program.ProducedSymbols.Values.All(p => p.Buffer != buffer.Key)
                && io.TryGetRange(segment.Index, only.Key, out long offset, out long bytes) && buffer.Key.Bytes <= Math.Max(16, bytes))
            {
                placed[buffer.Key] = (offset, buffer.Key.Kind == BufferKind.Input && io.IsHostInput(segment.Index, only.Key));
            }
        }

        return placed;
    }
}
