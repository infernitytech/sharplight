namespace Sharplight.Models;

/// <summary>
/// Where the bytes of a weight source lie in host memory, beyond <see cref="IWeightSource.TryGetPointer"/>: an expert bank's pieces of rows
/// of every expert (#768, <see cref="WeightInfo.Stack"/> of row slices) are no contiguous range, but each expert's rows are, inside the
/// mapped bank they were cut from. Devices that copy selected experts of streamed banks (#991) read them from there.
/// </summary>
internal static class WeightSourceMemory
{
    /// <summary>
    /// The address of part <paramref name="index"/> of <paramref name="parts"/> equal parts of the source (the experts of a bank): in a
    /// contiguous mapped source at its offset, in a stack of one mapped part per expert the part's address; 0 when it has none.
    /// </summary>
    /// <param name="source">The source.</param>
    /// <param name="index">The part.</param>
    /// <param name="parts">Number of equal parts the source is cut into (its experts).</param>
    internal static nint PartPointer(IWeightSource source, int index, int parts)
    {
        if (parts <= 0 || source.ByteLength % parts != 0 || (uint)index >= (uint)parts)
        {
            return 0;
        }

        if (source.TryGetPointer() is var p && p != 0)
        {
            return p + (nint)(index * (source.ByteLength / parts));
        }

        return source is StackedWeightSource stack && stack.Parts.Count == parts ? stack.Parts[index].TryGetPointer() : 0;
    }

    /// <summary>Whether every part of <paramref name="parts"/> equal parts of the source has an address (<see cref="PartPointer"/>).</summary>
    internal static bool HasPartPointers(IWeightSource source, int parts)
    {
        if (source.TryGetPointer() != 0)
        {
            return parts > 0 && source.ByteLength % parts == 0;
        }

        for (int i = 0; i < parts; i++)
        {
            if (PartPointer(source, i, parts) == 0)
            {
                return false;
            }
        }

        return parts > 0;
    }

    /// <summary>
    /// The host memory range that holds all the source's bytes, for a device to import once: a mapped source's own range; for a stack whose
    /// parts are slices of one mapped source (the pieces of a split bank), that source's range, the same for every piece of the bank.
    /// False when the bytes are not all in one mapped source.
    /// </summary>
    /// <param name="source">The source.</param>
    /// <param name="start">The first byte of the range.</param>
    /// <param name="bytes">Bytes in the range.</param>
    internal static bool TryGetHostRange(IWeightSource source, out nint start, out long bytes)
    {
        start = source.TryGetPointer();
        bytes = source.ByteLength;
        if (start != 0)
        {
            return true;
        }

        if (source is not StackedWeightSource { Parts.Count: > 0 } stack)
        {
            return false;
        }

        IWeightSource? common = null;
        foreach (var part in stack.Parts)
        {
            var root = Root(part);
            if (root.TryGetPointer() == 0 || common is not null && !ReferenceEquals(root, common))
            {
                return false;
            }

            common = root;
        }

        start = common!.TryGetPointer();
        bytes = common.ByteLength;
        return true;
    }

    /// <summary>The mapped source a slice views (the bank a piece's expert rows were cut from), else the source itself.</summary>
    private static IWeightSource Root(IWeightSource source)
        => source is SliceWeightSource slice && slice.Parent.TryGetPointer() != 0 ? slice.Parent : source;
}
