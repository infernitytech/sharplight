namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// Inverse 9/7 irreversible wavelet transform with OpenJPEG's single-precision lifting: the same constants, the same operation
/// order, and its 2/K (rather than 1/K) high-pass scaling, which is compensated by step sizes computed without the
/// sub-band gain (see <see cref="Subband.StepSize"/>).
/// </summary>
internal static class IrreversibleWavelet
{
    private const float Alpha = -1.586134342f;
    private const float Beta = -0.052980118f;
    private const float Gamma = 0.882911075f;
    private const float Delta = 0.443506852f;
    private const float K = 1.230174105f;
    private const float TwoOverK = 1.625732422f;

    /// <summary>Reconstructs a tile-component in place from its sub-bands (laid out LL / HL / LH / HH per level).</summary>
    /// <param name="samples">Row-major samples with stride <paramref name="stride"/>.</param>
    /// <param name="stride">Row stride (the tile-component width).</param>
    /// <param name="resolutions">The resolution levels, lowest first.</param>
    public static void Inverse(float[] samples, int stride, ResolutionLevel[] resolutions)
    {
        int longest = resolutions.Max(r => Math.Max(r.Width, r.Height));
        var line = new float[longest];
        for (int level = 1; level < resolutions.Length; level++)
        {
            var lower = resolutions[level - 1];
            var current = resolutions[level];
            for (int y = 0; y < current.Height; y++)
            {
                InverseLine(samples, y * stride, 1, current.Width, lower.Width, current.X0 & 1, line);
            }

            for (int x = 0; x < current.Width; x++)
            {
                InverseLine(samples, x, stride, current.Height, lower.Height, current.Y0 & 1, line);
            }
        }
    }

    /// <summary>Inverse 9/7 lifting of one row or column (low-pass samples first in <paramref name="samples"/>).</summary>
    private static void InverseLine(float[] samples, int start, int step, int length, int lowCount, int parity, float[] line)
    {
        int highCount = length - lowCount;
        bool trivial = parity == 0 ? highCount <= 0 && lowCount <= 1 : lowCount <= 0 && highCount <= 1;
        if (trivial)
        {
            return;
        }

        int low = parity;
        int high = 1 - parity;
        for (int i = 0; i < lowCount; i++)
        {
            line[low + (2 * i)] = samples[start + (i * step)] * K;
        }

        for (int i = 0; i < highCount; i++)
        {
            line[high + (2 * i)] = samples[start + ((lowCount + i) * step)] * TwoOverK;
        }

        Lift(line, high, low + 1, lowCount, Math.Min(lowCount, highCount - low), -Delta);
        Lift(line, low, high + 1, highCount, Math.Min(highCount, lowCount - high), -Gamma);
        Lift(line, high, low + 1, lowCount, Math.Min(lowCount, highCount - low), -Beta);
        Lift(line, low, high + 1, highCount, Math.Min(highCount, lowCount - high), -Alpha);
        for (int i = 0; i < length; i++)
        {
            samples[start + (i * step)] = line[i];
        }
    }

    /// <summary>
    /// One lifting step: <c>line[target + 2i - 1] += (left + right) * coefficient</c> for the <paramref name="count"/> targets,
    /// where the right neighbour is missing for targets beyond <paramref name="pairs"/> (then the left one counts twice).
    /// </summary>
    /// <param name="line">The interleaved line.</param>
    /// <param name="firstLeft">Index of the left neighbour of the first target (its mirror for a target at index 0).</param>
    /// <param name="firstRight">Index of the right neighbour of the first target; the target is the sample before it.</param>
    /// <param name="count">Number of targets.</param>
    /// <param name="pairs">Number of targets that have a right neighbour.</param>
    /// <param name="coefficient">The lifting coefficient.</param>
    private static void Lift(float[] line, int firstLeft, int firstRight, int count, int pairs, float coefficient)
    {
        int left = firstLeft;
        int right = firstRight;
        int withNeighbours = Math.Min(count, pairs);
        for (int i = 0; i < withNeighbours; i++)
        {
            line[right - 1] = line[right - 1] + ((line[left] + line[right]) * coefficient);
            left = right;
            right += 2;
        }

        if (pairs < count)
        {
            line[right - 1] = line[right - 1] + (line[left] * (coefficient + coefficient));
        }
    }
}
