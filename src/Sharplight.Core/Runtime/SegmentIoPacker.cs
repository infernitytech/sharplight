namespace Sharplight.Runtime;

/// <summary>Assigns offsets to the boundary values of one device's segments, so that values no segment needs at the same time share memory.</summary>
internal static class SegmentIoPacker
{
    /// <summary>Alignment of every value in the memory.</summary>
    internal const long Alignment = 256;

    /// <summary>
    /// The offset of each item and the size of the memory. The largest items are placed first, each at the lowest offset where it overlaps
    /// no placed item whose segments (first to last, inclusive) meet its own.
    /// </summary>
    /// <param name="items">Bytes and first and last segment of every value.</param>
    public static (long[] Offsets, long Bytes) Pack(IReadOnlyList<(long Bytes, int First, int Last)> items)
    {
        var offsets = new long[items.Count];
        var placed = new List<int>(items.Count);   // by offset
        long total = 0;
        foreach (int i in Enumerable.Range(0, items.Count).OrderByDescending(i => items[i].Bytes).ThenBy(i => items[i].First).ThenBy(i => i))
        {
            var (bytes, first, last) = items[i];
            long size = Aligned(bytes);
            long offset = 0;
            foreach (int j in placed)
            {
                if (items[j].Last < first || items[j].First > last)
                {
                    continue;
                }

                if (offsets[j] >= offset + size)
                {
                    break;
                }

                offset = Math.Max(offset, offsets[j] + Aligned(items[j].Bytes));
            }

            offsets[i] = offset;
            int at = placed.FindIndex(j => offsets[j] > offset);
            placed.Insert(at < 0 ? placed.Count : at, i);
            total = Math.Max(total, offset + size);
        }

        return (offsets, total);
    }

    private static long Aligned(long bytes) => (Math.Max(16, bytes) + Alignment - 1) / Alignment * Alignment;
}
