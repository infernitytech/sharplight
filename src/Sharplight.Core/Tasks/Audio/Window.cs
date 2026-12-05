namespace Sharplight.Audio;

/// <summary>Analysis and synthesis windows of signal processing.</summary>
internal static class Window
{
    /// <summary>The periodic Hann window <c>0.5 · (1 - cos(2πn / length))</c> (torch's <c>hann_window</c>, the window of STFT / ISTFT).</summary>
    /// <param name="length">The window length.</param>
    public static float[] Hann(int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        var window = new float[length];
        for (int n = 0; n < length; n++)
        {
            window[n] = (float)(0.5 * (1 - Math.Cos(2 * Math.PI * n / length)));
        }

        return window;
    }

    /// <summary>
    /// The symmetric Hamming window <c>0.54 − 0.46 · cos(2πn / (length − 1))</c> in double precision (numpy's <c>hamming</c>, as references
    /// that cross-fade in float64 use it).
    /// </summary>
    /// <param name="length">The window length (at least 2).</param>
    public static double[] Hamming(int length)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(length, 2);
        var window = new double[length];
        for (int n = 0; n < length; n++)
        {
            window[n] = 0.54 - (0.46 * Math.Cos(2 * Math.PI * n / (length - 1)));
        }

        return window;
    }
}
