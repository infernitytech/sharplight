namespace Sharplight.Audio;

/// <summary>
/// The streaming form of <see cref="AudioResampler"/> for mono audio (#2873): audio arrives in pieces of any size, and every output sample is
/// emitted as soon as the input its kernel covers has arrived (a delay of the kernel's half width, 16 input frames when upsampling, 16 · from / to
/// when downsampling). The pieces resampled one after another and then <see cref="Flush"/> give the samples of
/// <see cref="AudioResampler.Resample(ReadOnlySpan{float}, int, int, int, Span{float})"/> over the whole audio, bit for bit.
/// </summary>
internal sealed class StreamingAudioResampler
{
    private readonly double _step;
    private readonly double _cutoff;
    private readonly double _halfWidth;
    private float[] _input = new float[256];
    private int _count;
    private long _offset;
    private long _received;
    private long _next;

    /// <summary>Creates a resampler.</summary>
    /// <param name="fromRate">Input frames per second (positive).</param>
    /// <param name="toRate">Output frames per second (positive).</param>
    /// <exception cref="ArgumentException">A rate is not positive.</exception>
    public StreamingAudioResampler(int fromRate, int toRate)
    {
        if (fromRate <= 0 || toRate <= 0)
        {
            throw new ArgumentException($"Rates ({fromRate}, {toRate}) must be positive.");
        }

        FromRate = fromRate;
        ToRate = toRate;
        _step = (double)fromRate / toRate;
        _cutoff = AudioResampler.Cutoff(fromRate, toRate);
        _halfWidth = AudioResampler.HalfWidth(_cutoff);
    }

    /// <summary>Input frames per second.</summary>
    public int FromRate { get; }

    /// <summary>Output frames per second.</summary>
    public int ToRate { get; }

    /// <summary>The most output samples <see cref="Push"/> writes for <paramref name="samples"/> more input samples.</summary>
    /// <param name="samples">Input samples.</param>
    public int MaxOutput(int samples) => (int)Math.Ceiling(samples / _step) + 1;

    /// <summary>The output samples <see cref="Push"/> writes for <paramref name="samples"/> more input samples.</summary>
    /// <param name="samples">Input samples.</param>
    public int OutputFor(int samples)
    {
        long available = _received + samples;
        long next = _next;
        while (Math.Floor((next * _step) + _halfWidth) <= available - 1)
        {
            next++;
        }

        return (int)(next - _next);
    }

    /// <summary>The output samples <see cref="Flush"/> writes now.</summary>
    public int FlushLength => (int)Math.Max(0, Total - _next);

    private long Total => FromRate == ToRate ? _received : (long)Math.Round((double)_received * ToRate / FromRate);

    /// <summary>Takes the next input samples and writes the output samples that became complete.</summary>
    /// <param name="samples">The next input samples.</param>
    /// <param name="output">Room for at least <see cref="OutputFor"/> samples.</param>
    /// <returns>The samples written.</returns>
    public int Push(ReadOnlySpan<float> samples, Span<float> output)
    {
        Append(samples);
        int written = 0;
        while (true)
        {
            double center = _next * _step;
            long last = (long)Math.Floor(center + _halfWidth);
            if (last > _received - 1)
            {
                break;
            }

            output[written++] = Sample(center, last);
            _next++;
        }

        Trim();
        return written;
    }

    /// <summary>Ends the audio: writes the remaining output samples (the kernel cut off at the end, as the whole-buffer form does), then starts over.</summary>
    /// <param name="output">Room for at least <see cref="FlushLength"/> samples.</param>
    /// <returns>The samples written.</returns>
    public int Flush(Span<float> output)
    {
        long total = Total;
        int written = 0;
        for (; _next < total; _next++)
        {
            double center = _next * _step;
            output[written++] = Sample(center, Math.Min(_received - 1, (long)Math.Floor(center + _halfWidth)));
        }

        Reset();
        return written;
    }

    /// <summary>Forgets the audio so far.</summary>
    public void Reset()
    {
        _count = 0;
        _offset = 0;
        _received = 0;
        _next = 0;
    }

    private float Sample(double center, long last)
    {
        long first = Math.Max(0, (long)Math.Ceiling(center - _halfWidth));
        return AudioResampler.Interpolate(_input.AsSpan(0, _count), _offset, 1, 0, center, first, last, _cutoff, _halfWidth);
    }

    private void Append(ReadOnlySpan<float> samples)
    {
        if (_count + samples.Length > _input.Length)
        {
            Array.Resize(ref _input, Math.Max(_input.Length * 2, _count + samples.Length));
        }

        samples.CopyTo(_input.AsSpan(_count));
        _count += samples.Length;
        _received += samples.Length;
    }

    // Drops the input no later output sample reaches.
    private void Trim()
    {
        long keepFrom = Math.Min(_received, Math.Max(_offset, (long)Math.Ceiling((_next * _step) - _halfWidth)));
        int drop = (int)(keepFrom - _offset);
        if (drop > 0)
        {
            _input.AsSpan(drop, _count - drop).CopyTo(_input);
            _count -= drop;
            _offset = keepFrom;
        }
    }
}
