using System.Numerics;

namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Inverse 5/3 reversible wavelet transform (T.800 F.3, integer lifting with symmetric extension).</summary>
internal static class ReversibleWavelet
{
    /// <summary>Rows (or column groups) per parallel work item.</summary>
    private const int MinLinesPerChunk = 16;

    /// <summary>Reconstructs a tile-component in place from its sub-bands (laid out LL / HL / LH / HH per level).</summary>
    /// <param name="samples">Row-major samples with stride <paramref name="stride"/>.</param>
    /// <param name="stride">Row stride (the tile-component width).</param>
    /// <param name="resolutions">The resolution levels, lowest first.</param>
    /// <remarks>
    /// Rows are independent and so are columns, so each pass runs in parallel; the column pass lifts <see cref="Vector{T}.Count"/>
    /// adjacent columns at once with the same integer operations (bit-exact with the scalar lines).
    /// </remarks>
    public static void Inverse(int[] samples, int stride, ResolutionLevel[] resolutions)
    {
        int longest = resolutions.Max(r => Math.Max(r.Width, r.Height));
        int lanes = Vector<int>.Count;
        for (int level = 1; level < resolutions.Length; level++)
        {
            var lower = resolutions[level - 1];
            var current = resolutions[level];
            int width = current.Width;
            int height = current.Height;
            ParallelWork.For(
                height,
                MinLinesPerChunk,
                () => new int[longest],
                (first, last, line) =>
                {
                    for (int y = first; y < last; y++)
                    {
                        InverseLine(samples, y * stride, 1, width, lower.Width, current.X0 & 1, line);
                    }
                });

            int groups = width / lanes;
            ParallelWork.For(
                groups,
                Math.Max(1, MinLinesPerChunk / lanes),
                () => new Vector<int>[longest],
                (first, last, line) =>
                {
                    for (int group = first; group < last; group++)
                    {
                        InverseColumns(samples, group * lanes, stride, height, lower.Height, current.Y0 & 1, line);
                    }
                });

            var tail = new int[longest];
            for (int x = groups * lanes; x < width; x++)
            {
                InverseLine(samples, x, stride, height, lower.Height, current.Y0 & 1, tail);
            }
        }
    }

    /// <summary>
    /// <see cref="InverseLine"/> on the <see cref="Vector{T}.Count"/> columns starting at <paramref name="x"/>, one vector per row.
    /// </summary>
    private static void InverseColumns(int[] samples, int x, int stride, int length, int lowCount, int parity, Vector<int>[] line)
    {
        if (length <= 1)
        {
            for (int lane = 0; lane < Vector<int>.Count; lane++)
            {
                InverseLine(samples, x + lane, stride, length, lowCount, parity, []);
            }

            return;
        }

        for (int i = 0; i < length; i++)
        {
            int position = i < lowCount ? (2 * i) + parity : (2 * (i - lowCount)) + 1 - parity;
            line[position] = new Vector<int>(samples, x + (i * stride));
        }

        var two = new Vector<int>(2);
        for (int p = parity; p < length; p += 2)
        {
            var left = line[p > 0 ? p - 1 : p + 1];
            var right = line[p + 1 < length ? p + 1 : p - 1];
            line[p] -= Vector.ShiftRightArithmetic(left + right + two, 2);
        }

        for (int p = 1 - parity; p < length; p += 2)
        {
            var left = line[p > 0 ? p - 1 : p + 1];
            var right = line[p + 1 < length ? p + 1 : p - 1];
            line[p] += Vector.ShiftRightArithmetic(left + right, 1);
        }

        for (int i = 0; i < length; i++)
        {
            line[i].CopyTo(samples, x + (i * stride));
        }
    }

    /// <summary>1D_SR on one row or column: <paramref name="lowCount"/> low-pass samples followed by the high-pass samples.</summary>
    /// <param name="samples">The tile-component buffer.</param>
    /// <param name="start">Index of the first sample of the line.</param>
    /// <param name="step">Distance between consecutive samples of the line.</param>
    /// <param name="length">Number of samples in the line.</param>
    /// <param name="lowCount">Number of low-pass samples.</param>
    /// <param name="parity">1 when the line starts at an odd coordinate.</param>
    /// <param name="line">Scratch buffer of at least <paramref name="length"/> samples.</param>
    private static void InverseLine(int[] samples, int start, int step, int length, int lowCount, int parity, int[] line)
    {
        if (length == 1)
        {
            // A lone sample at an odd coordinate is a high-pass sample holding twice the value.
            if (parity == 1)
            {
                samples[start] /= 2;
            }

            return;
        }

        if (length == 0)
        {
            return;
        }

        for (int i = 0; i < length; i++)
        {
            int position = i < lowCount ? (2 * i) + parity : (2 * (i - lowCount)) + 1 - parity;
            line[position] = samples[start + (i * step)];
        }

        int firstEven = parity;
        for (int p = firstEven; p < length; p += 2)
        {
            int left = line[p > 0 ? p - 1 : p + 1];
            int right = line[p + 1 < length ? p + 1 : p - 1];
            line[p] -= (left + right + 2) >> 2;
        }

        for (int p = 1 - parity; p < length; p += 2)
        {
            int left = line[p > 0 ? p - 1 : p + 1];
            int right = line[p + 1 < length ? p + 1 : p - 1];
            line[p] += (left + right) >> 1;
        }

        for (int i = 0; i < length; i++)
        {
            samples[start + (i * step)] = line[i];
        }
    }
}
