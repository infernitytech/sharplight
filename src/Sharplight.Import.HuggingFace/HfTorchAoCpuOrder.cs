namespace Sharplight.Import.HuggingFace;

/// <summary>
/// A nibble order of <c>aten::_convert_weight_to_int4pack_for_cpu</c> (torchao <c>Int4OpaqueTensor</c>): unsigned codes of N rows by K columns in
/// N * K / 2 bytes, blocks of <see cref="BlockRows"/> rows (the last one N mod <see cref="BlockRows"/>) that hold their rows' codes of one
/// column in consecutive bytes. The order depends on the CPU and the platform the checkpoint was built on, and nothing in the file names it.
/// The codes do, though: the mean of a group's weights is near 0, so the mean of its codes is near the code of 0, 8 - zero / scale, while
/// another order reads them from other rows or columns and has no such relation. <see cref="Detect"/> takes the order that fits best.
/// </summary>
/// <param name="Name">The CPUs (and platforms) that write the order.</param>
/// <param name="BlockRows">Rows per block (four vectors of f32).</param>
/// <param name="Lanes">Whether a byte of a full block holds rows half a block apart; else, and in partial blocks, two adjacent rows.</param>
internal sealed unsafe record HfTorchAoCpuOrder(string Name, int BlockRows, bool Lanes)
{
    private const int SampleRows = 64;
    private const int SampleGroups = 8;
    private const int MinimumGroups = 64;

    /// <summary>The orders torch writes (ATen/native/cpu/int4mm_kernel.cpp), the most common one first.</summary>
    public static readonly IReadOnlyList<HfTorchAoCpuOrder> All =
    [
        new("AVX-512", 64, true),
        new("AVX2", 32, true),
        new("no AVX2, or AVX2 on Windows", 32, false),
        new("AVX-512 on Windows", 64, false),
        new("NEON", 16, false),
    ];

    /// <summary>Where the codes of a row are: in byte <c>Start * K / 2 + k * Stride + Byte</c> for column k, at bit <c>Shift</c>.</summary>
    /// <param name="row">The row.</param>
    /// <param name="rows">The rows of the weight.</param>
    public (long Start, int Stride, int Byte, int Shift) Locate(long row, long rows)
    {
        long start = row / BlockRows * BlockRows;
        int size = (int)Math.Min(BlockRows, rows - start);
        int n = (int)(row - start);
        int half = size / 2;
        return Lanes && size == BlockRows ? (start, half, n % half, n / half * 4) : (start, half, n / 2, (n & 1) * 4);
    }

    /// <summary>Reads the codes of a row from column <paramref name="first"/> on.</summary>
    /// <param name="packed">The packed codes.</param>
    /// <param name="rows">The rows of the weight.</param>
    /// <param name="columns">The columns of the weight.</param>
    /// <param name="row">The row.</param>
    /// <param name="first">The first column to read.</param>
    /// <param name="codes">Receives the codes.</param>
    public void Read(byte* packed, long rows, long columns, long row, long first, Span<byte> codes)
    {
        var (start, stride, offset, shift) = Locate(row, rows);
        byte* source = packed + start * (columns / 2) + first * stride + offset;
        for (int k = 0; k < codes.Length; k++)
        {
            codes[k] = (byte)((source[(long)k * stride] >> shift) & 0xF);
        }
    }

    /// <summary>One packed weight of the checkpoint.</summary>
    /// <param name="Packed">The packed codes.</param>
    /// <param name="Rows">The rows.</param>
    /// <param name="Columns">The columns.</param>
    /// <param name="GroupSize">The columns per group.</param>
    /// <param name="ScaleAndZero">The scale and the zero of a row and group.</param>
    public sealed record Weight(nint Packed, long Rows, long Columns, long GroupSize, Func<long, long, (float Scale, float Zero)> ScaleAndZero);

    /// <summary>
    /// The order of a checkpoint's weights (written in one go, so they share it), or null where the codes do not tell: too few groups, or the
    /// mean squared distance between the groups' mean code and their code of 0 is not at least halved by the best order. Orders that agree on
    /// all weights count as one, and weights without scales (all 0) are read in the first.
    /// </summary>
    /// <param name="weights">The packed weights.</param>
    public static HfTorchAoCpuOrder? Detect(IReadOnlyCollection<Weight> weights)
    {
        var sums = new double[All.Count];
        long count = 0;
        foreach (var weight in weights)
        {
            count += Accumulate(weight, sums);
        }

        int best = Array.IndexOf(sums, sums.Min());
        long[] heights = [.. weights.Select(weight => weight.Rows).Distinct()];
        var rivals = Enumerable.Range(0, All.Count).Where(i => heights.Any(rows => !SameRows(All[i], All[best], rows))).ToList();
        return count == 0 || rivals.Count == 0 ? All[best]
            : count >= MinimumGroups && sums[best] <= 0.5 * rivals.Min(i => sums[i]) ? All[best] : null;
    }

    private static bool SameRows(HfTorchAoCpuOrder a, HfTorchAoCpuOrder b, long rows)
    {
        for (long n = 0; n < rows; n++)
        {
            if (a.Locate(n, rows) != b.Locate(n, rows))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Adds the squared distances of a sample of the weight's groups per order; returns the number of groups.</summary>
    private static long Accumulate(Weight weight, double[] sums)
    {
        long groups = weight.Columns / weight.GroupSize;
        long step = Math.Max(1, groups / SampleGroups);
        long count = 0;
        var codes = new byte[weight.GroupSize];
        long middle = weight.Rows / SampleRows / 2 * SampleRows;
        foreach (long first in middle == 0 ? (long[])[0] : [0, middle])
        {
            for (long row = first; row < Math.Min(weight.Rows, first + SampleRows); row++)
            {
                if (All.All(order => order.Locate(row, weight.Rows) == All[0].Locate(row, weight.Rows)))
                {
                    continue;
                }

                for (long g = 0; g < groups; g += step)
                {
                    var (scale, zero) = weight.ScaleAndZero(row, g);
                    double middleCode = 8 - (double)zero / scale;
                    if (!(scale > 0) || !double.IsFinite(middleCode))
                    {
                        continue;
                    }

                    count++;
                    for (int i = 0; i < All.Count; i++)
                    {
                        All[i].Read((byte*)weight.Packed, weight.Rows, weight.Columns, row, g * weight.GroupSize, codes);
                        long sum = 0;
                        foreach (byte code in codes)
                        {
                            sum += code;
                        }

                        double distance = (double)sum / codes.Length - middleCode;
                        sums[i] += Math.Min(distance * distance, 64);   // a group that does not contain 0 counts no more than a full miss
                    }
                }
            }
        }

        return count;
    }
}
