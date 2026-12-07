namespace Sharplight.Models;

/// <summary>Row-block layouts for <see cref="WeightInfo.GatherRows"/>.</summary>
internal static class WeightRowBlocks
{
    /// <summary>The row blocks of a per-head 3-way split (q | k | v, or x2 | x1 | v), in the order part 0 (all heads) | part 1 | part 2: source rows head · 3·d + part · d.</summary>
    public static IEnumerable<(long FirstRow, long Rows)> PerHeadSplit(int heads, int headDim)
    {
        for (int part = 0; part < 3; part++)
        {
            for (int head = 0; head < heads; head++)
            {
                yield return ((long)(head * 3 + part) * headDim, headDim);
            }
        }
    }
}
