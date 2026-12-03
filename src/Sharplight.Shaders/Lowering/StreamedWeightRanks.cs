using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

/// <summary>Which of the shared buffers of a streamed-weight memory each weight of a streamed compilation takes.</summary>
internal static class StreamedWeightRanks
{
    /// <summary>
    /// The weight buffers of <paramref name="program"/> with their rank by size (largest first) and the bytes the shared buffer of that rank
    /// needs (<see cref="CompileOptions.StreamedWeightSizes"/>, at least the buffer's own).
    /// </summary>
    public static IReadOnlyDictionary<BufferDecl, (int Rank, long Bytes)> Of(KernelProgram program, CompileOptions options)
    {
        var ranked = program.Buffers.Where(b => b.Kind == BufferKind.Weight).OrderByDescending(b => b.Bytes).ToList();
        return ranked.Select((b, i) => (Buffer: b, Rank: i)).ToDictionary(x => x.Buffer,
            x => (x.Rank, Math.Max(x.Buffer.Bytes, x.Rank < options.StreamedWeightSizes.Count ? options.StreamedWeightSizes[x.Rank] : 0)));
    }
}
