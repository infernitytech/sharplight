using System.Buffers;

namespace Sharplight.Audio;

/// <summary>
/// The chroma of a reference melody as transformers' <c>MusicgenMelodyFeatureExtractor</c> computes it from a raw waveform: centered (reflect-padded) STFT with a
/// periodic Hann window, normalized power spectrum, librosa's chroma filter bank (<c>chroma_filter_bank</c>, starting at C), per-frame max normalization and
/// the arg max of each frame as a one-hot row. Runs on the host (one STFT of a 30 s clip at most).
/// </summary>
internal sealed class MelodyChroma
{
    private readonly MelodyChromaSettings _settings;
    private readonly double[] _window;
    private readonly double[][] _filters;
    private readonly FourierTransform _transform;

    public MelodyChroma(MelodyChromaSettings settings)
    {
        if (settings.FftSize <= 0 || settings.HopLength <= 0 || settings.Bins <= 0 || settings.SampleRate <= 0)
        {
            throw new ArgumentException("The chroma settings must be positive.", nameof(settings));
        }

        _settings = settings;
        int n = settings.FftSize;
        _window = new double[n];
        for (int i = 0; i < n; i++)
        {
            _window[i] = 0.5 - (0.5 * Math.Cos(2 * Math.PI * i / n));
        }

        _filters = FilterBank(n, settings.Bins, settings.SampleRate);
        _transform = new FourierTransform(n);
    }

    /// <summary>The settings.</summary>
    public MelodyChromaSettings Settings => _settings;

    /// <summary>
    /// The chroma bin of every frame of a melody (mono, at <see cref="MelodyChromaSettings.SampleRate"/>): <c>1 + length / hop</c> frames of the clip cut to
    /// <see cref="MelodyChromaSettings.MaxSamples"/> and zero-padded (centered) to at least one FFT size.
    /// </summary>
    /// <param name="samples">The melody.</param>
    /// <remarks>The padded signal and the per-thread frame buffers are rented from <see cref="ArrayPool{T}.Shared"/> and returned before it returns.</remarks>
    public int[] Frames(ReadOnlySpan<float> samples)
    {
        int n = _settings.FftSize;
        int hop = _settings.HopLength;
        if (samples.Length > _settings.MaxSamples)
        {
            samples = samples[.._settings.MaxSamples];
        }

        // Shorter clips are zero-padded to one FFT size (the odd sample at the end), then reflect-padded by half an FFT on both sides (torch.stft center=True).
        int length = Math.Max(samples.Length, n);
        int before = (length - samples.Length) / 2;
        double[] clip = ArrayPool<double>.Shared.Rent(length);
        double[] padded = ArrayPool<double>.Shared.Rent(length + n);
        try
        {
            clip.AsSpan(0, length).Clear();
            for (int i = 0; i < samples.Length; i++)
            {
                clip[before + i] = samples[i];
            }

            int half = n / 2;
            for (int i = 0; i < length + n; i++)
            {
                int j = i - half;
                if (j < 0)
                {
                    j = -j;
                }
                else if (j >= length)
                {
                    j = (2 * (length - 1)) - j;
                }

                padded[i] = clip[j];
            }

            return Chroma(padded, length);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(clip);
            ArrayPool<double>.Shared.Return(padded);
        }
    }

    // The chroma bin of every frame of the reflect-padded clip of length samples (padded holds length + fftSize values).
    private int[] Chroma(double[] padded, int length)
    {
        int n = _settings.FftSize;
        int hop = _settings.HopLength;

        int frames = 1 + (length / hop);
        int bins = (n / 2) + 1;
        int chroma = _settings.Bins;
        var result = new int[frames];
        double norm = 0;
        for (int i = 0; i < n; i++)
        {
            norm += _window[i] * _window[i];
        }

        // Per thread one rented array: frame, real, imaginary (n each), work (4 n), power (bins).
        Parallel.For(0, frames, () => ArrayPool<double>.Shared.Rent((7 * n) + bins),
            (frame, _, s) =>
            {
                var input = s.AsSpan(0, n);
                var real = s.AsSpan(n, n);
                var imaginary = s.AsSpan(2 * n, n);
                var power = s.AsSpan(7 * n, bins);
                int offset = frame * hop;
                for (int i = 0; i < n; i++)
                {
                    input[i] = padded[offset + i] * _window[i];
                }

                _transform.Forward(input, real, imaginary, s.AsSpan(3 * n, 4 * n));
                for (int k = 0; k < bins; k++)
                {
                    power[k] = ((real[k] * real[k]) + (imaginary[k] * imaginary[k])) / norm;
                }

                // The max normalization (eps 1e-6) does not move the arg max, except that all-zero frames (silence) pick bin 0, as here.
                int best = 0;
                double bestValue = double.NegativeInfinity;
                for (int c = 0; c < chroma; c++)
                {
                    double sum = 0;
                    var filter = _filters[c];
                    for (int k = 0; k < bins; k++)
                    {
                        sum += filter[k] * power[k];
                    }

                    if (sum > bestValue)
                    {
                        bestValue = sum;
                        best = c;
                    }
                }

                result[frame] = best;
                return s;
            }, static s => ArrayPool<double>.Shared.Return(s));
        return result;
    }

    /// <summary>The one-hot chroma rows f32 <c>[frames, bins]</c> of <see cref="Frames"/>.</summary>
    /// <param name="samples">The melody.</param>
    public float[] OneHot(ReadOnlySpan<float> samples)
    {
        var frames = Frames(samples);
        var rows = new float[frames.Length * _settings.Bins];
        for (int i = 0; i < frames.Length; i++)
        {
            rows[(i * _settings.Bins) + frames[i]] = 1f;
        }

        return rows;
    }

    /// <summary>librosa's chroma filter bank as transformers' <c>chroma_filter_bank(n_fft, bins, rate, tuning=0)</c> builds it: <c>[bins][n_fft / 2 + 1]</c>.</summary>
    /// <param name="fftSize">The FFT size.</param>
    /// <param name="chroma">Chroma bins.</param>
    /// <param name="sampleRate">The sample rate.</param>
    internal static double[][] FilterBank(int fftSize, int chroma, int sampleRate)
    {
        int n = fftSize;
        var freqBins = new double[n];
        double reference = 440.0 / 16;
        for (int k = 1; k < n; k++)
        {
            double frequency = (double)k * sampleRate / n;
            freqBins[k] = chroma * Math.Log2(frequency / reference);
        }

        freqBins[0] = freqBins[1] - (1.5 * chroma);
        var widths = new double[n];
        for (int k = 0; k < n - 1; k++)
        {
            widths[k] = Math.Max(freqBins[k + 1] - freqBins[k], 1.0);
        }

        widths[n - 1] = 1;
        double half = Math.Round(chroma / 2.0, MidpointRounding.ToEven);
        var filters = new double[chroma][];
        for (int c = 0; c < chroma; c++)
        {
            filters[c] = new double[n];
        }

        for (int k = 0; k < n; k++)
        {
            double sumSquares = 0;
            for (int c = 0; c < chroma; c++)
            {
                double d = freqBins[k] - c + half + (10.0 * chroma);
                d = d - (Math.Floor(d / chroma) * chroma) - half;
                double g = 2 * d / widths[k];
                double v = Math.Exp(-0.5 * g * g);
                filters[c][k] = v;
                sumSquares += v * v;
            }

            double scale = Math.Exp(-0.5 * Math.Pow(((freqBins[k] / chroma) - 5.0) / 2.0, 2)) / Math.Sqrt(sumSquares);
            for (int c = 0; c < chroma; c++)
            {
                filters[c][k] *= scale;
            }
        }

        // Start at C: roll by -3 (per 12 bins) over the chroma axis; keep the one-sided bins.
        int shift = 3 * (chroma / 12);
        int bins = 1 + (n / 2);
        var rolled = new double[chroma][];
        for (int c = 0; c < chroma; c++)
        {
            rolled[c] = filters[(c + shift) % chroma].AsSpan(0, bins).ToArray();
        }

        return rolled;
    }
}
