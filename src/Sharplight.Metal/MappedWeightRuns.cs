using Sharplight.Shaders.Lowering;

namespace Sharplight.Metal;

/// <summary>
/// The parts of the memory-mapped model files a segment's kernels read in place (#940): runs of consecutive weights stored as the kernels
/// read them (no repack, no constant data), which Metal wraps without a copy (<see cref="MetalDevice.TryWrapMapping"/>). Only these runs
/// are wrapped, not the whole file: a wrapped range is wired while its buffer is resident, so wrapping the whole mapping kept the pages of
/// every repacked weight (Q8_0 → <see cref="WeightRepack.Q8_0Split"/>) wired next to their copies, twice the weights' memory.
/// </summary>
internal static class MappedWeightRuns
{
    /// <summary>
    /// Bytes between two in-place weights up to which they share a run (the pages between them are wired too): the f32 norms and biases
    /// between a layer's matrices join them, a repacked matrix splits the run.
    /// </summary>
    internal const long MaxGapBytes = 256 << 10;

    /// <summary>
    /// Runs smaller than this are copied rather than wrapped (a layer's norm vectors between repacked matrices): a copy of a few KiB costs
    /// less than one more wrapped buffer per run.
    /// </summary>
    internal const long MinRunBytes = 1 << 20;

    /// <summary>
    /// Alignment a weight's first byte needs to be read in place (#1344): the kernels bind it at its offset in the wrapped range and load
    /// with vector reads of up to 16 bytes (<c>uint4</c>, <c>float4</c>), which Metal requires to be aligned to their size. GGUF aligns
    /// tensors to 32 bytes; safetensors does not align them at all (a 2-byte bf16 scalar shifts every tensor behind it), and a misaligned
    /// weight read in place gave wrong values without any error. Such weights are copied into their own buffer instead.
    /// </summary>
    internal const int InPlaceAlignment = 16;

    /// <summary>A weight's bytes in its mapped file, when Metal may use them in place.</summary>
    /// <param name="Pointer">The weight's first byte.</param>
    /// <param name="MappingBase">The mapping's first byte.</param>
    /// <param name="MappingLength">The mapping's size.</param>
    internal readonly record struct InPlaceWeight(nint Pointer, nint MappingBase, long MappingLength);

    /// <summary>
    /// The mapped bytes of <paramref name="b"/> when its kernels read it as stored and its first byte is aligned to
    /// <see cref="InPlaceAlignment"/>, else null.
    /// </summary>
    internal static InPlaceWeight? InPlace(BufferDecl b)
    {
        if (!DiagnosticSwitches.NoCopyWeights || b.Kind != BufferKind.Weight || b.Repack != WeightRepack.None || b.InitialData is not null
            || b.Weight is not { } w || w.ByteSize != b.Bytes || w.Source?.TryGetPointer() is not { } pointer || pointer == 0
            || pointer % InPlaceAlignment != 0 || !w.Source.TryGetMapping(out nint mappingBase, out long mappingLength))
        {
            return null;
        }

        return new InPlaceWeight(pointer, mappingBase, mappingLength);
    }

    /// <summary>
    /// Groups the in-place weights of <paramref name="buffers"/> into runs per mapping (sorted by address, joined across gaps of at most
    /// <see cref="MaxGapBytes"/>) and returns the run of each weight whose run holds at least <see cref="MinRunBytes"/>; the others are
    /// copied. A run ends before it would exceed <paramref name="maxRunBytes"/> less two pages (the wrap rounds both ends to pages): a wrapped
    /// range is one buffer, at most the device's largest (<c>maxBufferLength</c>, <see cref="Runtime.DeviceMemoryLimits.MaxAllocation"/>;
    /// #766). A weight that does not fit such a run alone is copied (weights above the largest buffer are split at placement).
    /// </summary>
    /// <param name="buffers">The segment's buffers.</param>
    /// <param name="maxRunBytes">The largest buffer the device creates (<see cref="MetalDevice.LargestWeightBuffer"/>).</param>
    internal static Dictionary<BufferDecl, (nint Start, long Bytes)> Plan(IEnumerable<BufferDecl> buffers, long maxRunBytes = long.MaxValue)
    {
        long budget = maxRunBytes == long.MaxValue ? long.MaxValue : maxRunBytes - 2L * Environment.SystemPageSize;
        var result = new Dictionary<BufferDecl, (nint Start, long Bytes)>();
        var weights = new List<(BufferDecl Buffer, InPlaceWeight Place)>();
        foreach (var b in buffers)
        {
            if (InPlace(b) is { } place)
            {
                weights.Add((b, place));
            }
        }

        foreach (var file in weights.GroupBy(w => w.Place.MappingBase))
        {
            var sorted = file.OrderBy(w => w.Place.Pointer).ToList();
            int first = 0;
            while (first < sorted.Count)
            {
                nint start = sorted[first].Place.Pointer;
                nint end = start + (nint)sorted[first].Buffer.Bytes;
                int next = first + 1;
                while (next < sorted.Count && sorted[next].Place.Pointer - end <= MaxGapBytes
                    && Math.Max(end, sorted[next].Place.Pointer + (nint)sorted[next].Buffer.Bytes) - start <= budget)
                {
                    end = Math.Max(end, sorted[next].Place.Pointer + (nint)sorted[next].Buffer.Bytes);
                    next++;
                }

                if (end - start >= MinRunBytes && end - start <= budget)
                {
                    for (int i = first; i < next; i++)
                    {
                        result[sorted[i].Buffer] = (start, end - start);
                    }
                }

                first = next;
            }
        }

        return result;
    }
}
