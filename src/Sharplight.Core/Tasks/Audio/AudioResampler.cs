namespace Sharplight.Audio;

/// <summary>
/// Band-limited sample-rate conversion by windowed-sinc interpolation (Blackman window, 16 zero crossings per side). When
/// downsampling, the kernel is widened so that it low-passes at the target Nyquist frequency, which keeps aliasing out of speech
/// front-ends (e.g. 44.1 / 48 kHz recordings into a 16 kHz recognizer).
/// </summary>
internal static class AudioResampler
{
    /// <summary>Zero crossings of the kernel on each side (at the input rate when upsampling).</summary>
    internal const int ZeroCrossings = 16;

    /// <summary>Resamples interleaved audio into a new array (cold paths: voice cloning, reference audio).</summary>
    /// <param name="samples">Interleaved input samples (whole frames of <paramref name="channels"/>).</param>
    /// <param name="channels">Channel count (positive).</param>
    /// <param name="fromRate">Input frames per second (positive).</param>
    /// <param name="toRate">Output frames per second (positive).</param>
    /// <returns>Interleaved output samples: <c>round(frames · toRate / fromRate)</c> frames.</returns>
    /// <exception cref="ArgumentException">A rate or the channel count is not positive, or the samples are not whole frames.</exception>
    public static float[] Resample(ReadOnlySpan<float> samples, int channels, int fromRate, int toRate)
    {
        var output = new float[OutputLength(samples.Length, channels, fromRate, toRate)];
        Resample(samples, channels, fromRate, toRate, output);
        return output;
    }

    /// <summary>Resamples interleaved audio into a buffer rented from <paramref name="pool"/> (#1513: the hot path of <see cref="AudioBuffer.Resample"/>).</summary>
    /// <param name="samples">Interleaved input samples (whole frames of <paramref name="channels"/>).</param>
    /// <param name="channels">Channel count (positive).</param>
    /// <param name="fromRate">Input frames per second (positive).</param>
    /// <param name="toRate">Output frames per second (positive).</param>
    /// <param name="pool">The pool, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <returns>Interleaved output samples: <c>round(frames · toRate / fromRate)</c> frames; the caller disposes them.</returns>
    /// <exception cref="ArgumentException">A rate or the channel count is not positive, or the samples are not whole frames.</exception>
    public static PooledBuffer<float> Resample(ReadOnlySpan<float> samples, int channels, int fromRate, int toRate, BufferPool? pool)
    {
        var output = (pool ?? BufferPool.Shared).Rent<float>(OutputLength(samples.Length, channels, fromRate, toRate));
        try
        {
            Resample(samples, channels, fromRate, toRate, output.Span);
        }
        catch
        {
            output.Dispose();
            throw;
        }

        return output;
    }

    /// <summary>The number of interleaved samples <see cref="Resample(ReadOnlySpan{float}, int, int, int, Span{float})"/> writes.</summary>
    /// <param name="length">Interleaved input samples.</param>
    /// <param name="channels">Channel count (positive).</param>
    /// <param name="fromRate">Input frames per second (positive).</param>
    /// <param name="toRate">Output frames per second (positive).</param>
    /// <returns>The output length.</returns>
    /// <exception cref="ArgumentException">A rate or the channel count is not positive, or the samples are not whole frames.</exception>
    public static int OutputLength(int length, int channels, int fromRate, int toRate)
    {
        if (channels <= 0 || fromRate <= 0 || toRate <= 0)
        {
            throw new ArgumentException($"Channel count ({channels}) and rates ({fromRate}, {toRate}) must be positive.");
        }

        if (length % channels != 0)
        {
            throw new ArgumentException($"{length} samples are not whole frames of {channels} channels.");
        }

        int inFrames = length / channels;
        return fromRate == toRate ? length : (int)Math.Round((double)inFrames * toRate / fromRate) * channels;
    }

    /// <summary>Resamples interleaved audio into <paramref name="output"/>.</summary>
    /// <param name="samples">Interleaved input samples (whole frames of <paramref name="channels"/>).</param>
    /// <param name="channels">Channel count (positive).</param>
    /// <param name="fromRate">Input frames per second (positive).</param>
    /// <param name="toRate">Output frames per second (positive).</param>
    /// <param name="output">Exactly <see cref="OutputLength"/> samples.</param>
    /// <exception cref="ArgumentException">A rate or the channel count is not positive, the samples are not whole frames, or the output has the wrong length.</exception>
    public static void Resample(ReadOnlySpan<float> samples, int channels, int fromRate, int toRate, Span<float> output)
    {
        if (output.Length != OutputLength(samples.Length, channels, fromRate, toRate))
        {
            throw new ArgumentException($"The output holds {output.Length} samples, expected {OutputLength(samples.Length, channels, fromRate, toRate)}.", nameof(output));
        }

        if (fromRate == toRate)
        {
            samples.CopyTo(output);
            return;
        }

        int inFrames = samples.Length / channels;
        int outFrames = output.Length / channels;
        double step = (double)fromRate / toRate;
        double cutoff = Cutoff(fromRate, toRate);
        double halfWidth = HalfWidth(cutoff);
        for (int frame = 0; frame < outFrames; frame++)
        {
            double center = frame * step;
            int first = Math.Max(0, (int)Math.Ceiling(center - halfWidth));
            int last = Math.Min(inFrames - 1, (int)Math.Floor(center + halfWidth));
            for (int channel = 0; channel < channels; channel++)
            {
                output[frame * channels + channel] = Interpolate(samples, 0, channels, channel, center, first, last, cutoff, halfWidth);
            }
        }
    }

    /// <summary>The normalized cutoff relative to the input Nyquist frequency: below 1 when downsampling.</summary>
    /// <param name="fromRate">Input frames per second.</param>
    /// <param name="toRate">Output frames per second.</param>
    internal static double Cutoff(int fromRate, int toRate) => Math.Min(1.0, (double)toRate / fromRate);

    /// <summary>The kernel's half width in input frames for <paramref name="cutoff"/>.</summary>
    /// <param name="cutoff">The normalized cutoff (<see cref="Cutoff"/>).</param>
    internal static double HalfWidth(double cutoff) => ZeroCrossings / cutoff;

    /// <summary>
    /// One output sample: the kernel centered at input frame <paramref name="center"/> over the input frames <paramref name="first"/> to
    /// <paramref name="last"/> (absolute frame indices), normalized by the kernel sum. Shared by the whole-buffer and the streaming form
    /// (<see cref="StreamingAudioResampler"/>), so both produce the same samples.
    /// </summary>
    /// <param name="samples">Interleaved input; frame <c>i</c> is at <c>(i - <paramref name="offset"/>) · channels</c>.</param>
    /// <param name="offset">The absolute frame index of the first frame of <paramref name="samples"/>.</param>
    /// <param name="channels">Channel count.</param>
    /// <param name="channel">The channel to interpolate.</param>
    /// <param name="center">The output sample's position in input frames.</param>
    /// <param name="first">The first input frame of the kernel.</param>
    /// <param name="last">The last input frame of the kernel.</param>
    /// <param name="cutoff">The normalized cutoff.</param>
    /// <param name="halfWidth">The kernel's half width.</param>
    internal static float Interpolate(ReadOnlySpan<float> samples, long offset, int channels, int channel, double center, long first, long last, double cutoff, double halfWidth)
    {
        double sum = 0;
        double weightSum = 0;
        for (long k = first; k <= last; k++)
        {
            double weight = Kernel(center - k, cutoff, halfWidth);
            sum += weight * samples[(int)(k - offset) * channels + channel];
            weightSum += weight;
        }

        // Normalizing by the kernel sum keeps DC gain exactly 1, also at the edges where the kernel is cut off.
        return weightSum == 0 ? 0f : (float)(sum / weightSum);
    }

    private static double Kernel(double distance, double cutoff, double halfWidth)
    {
        double x = distance * cutoff;
        double sinc = Math.Abs(x) < 1e-9 ? 1.0 : Math.Sin(Math.PI * x) / (Math.PI * x);
        double phase = Math.PI * (distance / halfWidth + 1.0);
        double window = 0.42 - 0.5 * Math.Cos(phase) + 0.08 * Math.Cos(2 * phase);
        return sinc * window;
    }
}
