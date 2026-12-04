namespace Sharplight.Audio;

/// <summary>
/// Decoded PCM audio: 32-bit float samples, nominally in [-1, 1], interleaved by channel (frame-major: all channels of frame 0,
/// then frame 1, ...). Immutable.
/// <para>
/// Ownership (docs/api/buffers.md, #1513): audio the engine produces (synthesis, codecs, separation stems, music / audio generation,
/// decoded files, speech-to-speech answers, streamed chunks, <see cref="ToMono"/> / <see cref="Resample"/> / <see cref="ConvertTo"/>)
/// owns pooled samples: dispose it (<c>using var audio = …</c>) to return them, after which <see cref="Samples"/> throws and views taken
/// earlier must not be used. Audio that is never disposed is simply collected. A buffer built over caller memory
/// (<see cref="AudioBuffer(ReadOnlyMemory{float}, int, int)"/>) owns nothing: <see cref="Dispose"/> does not touch the memory and
/// <see cref="Samples"/> stays valid.
/// </para>
/// </summary>
public sealed class AudioBuffer : IDisposable
{
    private readonly PooledBuffer<float>? _owner;
    private readonly ReadOnlyMemory<float> _samples;
    private readonly int _length;

    /// <summary>Creates a buffer over interleaved samples the caller owns (not copied; keep them unchanged while the buffer is used).</summary>
    /// <param name="samples">Interleaved samples; the length must be a multiple of <paramref name="channels"/>. Not copied.</param>
    /// <param name="sampleRate">Frames per second (positive).</param>
    /// <param name="channels">Channel count (positive).</param>
    /// <exception cref="ArgumentException">The rate or channel count is not positive, or the samples are not whole frames.</exception>
    public AudioBuffer(ReadOnlyMemory<float> samples, int sampleRate, int channels = 1)
    {
        Validate(samples.Length, sampleRate, channels);
        _samples = samples;
        _length = samples.Length;
        SampleRate = sampleRate;
        Channels = channels;
    }

    /// <summary>Creates a buffer that owns pooled samples: <see cref="Dispose"/> disposes <paramref name="samples"/>.</summary>
    /// <param name="samples">Interleaved samples; the length must be a multiple of <paramref name="channels"/>. The buffer takes ownership.</param>
    /// <param name="sampleRate">Frames per second (positive).</param>
    /// <param name="channels">Channel count (positive).</param>
    /// <exception cref="ArgumentException">The rate or channel count is not positive, or the samples are not whole frames.</exception>
    public AudioBuffer(PooledBuffer<float> samples, int sampleRate, int channels = 1)
    {
        ArgumentNullException.ThrowIfNull(samples);
        Validate(samples.Length, sampleRate, channels);
        _owner = samples;
        _samples = samples.Memory;
        _length = samples.Length;
        SampleRate = sampleRate;
        Channels = channels;
    }

    /// <summary>
    /// Interleaved samples (<see cref="FrameCount"/> · <see cref="Channels"/> values). For pooled audio a view valid until
    /// <see cref="Dispose"/>; copy it (<c>Samples.ToArray()</c>) to keep it longer.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The buffer owns pooled samples and was disposed.</exception>
    public ReadOnlyMemory<float> Samples
    {
        get
        {
            ObjectDisposedException.ThrowIf(_owner is { IsDisposed: true }, this);
            return _samples;
        }
    }

    /// <summary>Whether the buffer owns pooled samples that <see cref="Dispose"/> returns (false for buffers over caller memory).</summary>
    public bool IsPooled => _owner is not null;

    /// <summary>Frames per second.</summary>
    public int SampleRate { get; }

    /// <summary>Channels per frame.</summary>
    public int Channels { get; }

    /// <summary>Number of frames (samples per channel). Still valid after <see cref="Dispose"/>.</summary>
    public int FrameCount => _length / Channels;

    /// <summary>Length of the audio. Still valid after <see cref="Dispose"/>.</summary>
    public TimeSpan Duration => TimeSpan.FromSeconds((double)FrameCount / SampleRate);

    /// <summary>
    /// Rents a buffer of <paramref name="frames"/> frames from <paramref name="pool"/> for a producer to fill (<see cref="PooledBuffer{T}.Span"/>
    /// of the returned owner; its contents are undefined until written), then wrap with <see cref="AudioBuffer(PooledBuffer{float}, int, int)"/>.
    /// </summary>
    /// <param name="pool">The pool, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <param name="frames">Frames (non-negative).</param>
    /// <param name="channels">Channels per frame (positive).</param>
    /// <returns>The samples' owner.</returns>
    public static PooledBuffer<float> RentSamples(BufferPool? pool, int frames, int channels = 1)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(frames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        return (pool ?? BufferPool.Shared).Rent<float>(checked(frames * channels));
    }

    /// <summary>A pooled buffer holding a copy of <paramref name="samples"/>.</summary>
    /// <param name="samples">Interleaved samples to copy.</param>
    /// <param name="sampleRate">Frames per second (positive).</param>
    /// <param name="channels">Channel count (positive).</param>
    /// <param name="pool">The pool, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <returns>The pooled copy; dispose it.</returns>
    public static AudioBuffer CopyOf(ReadOnlySpan<float> samples, int sampleRate, int channels = 1, BufferPool? pool = null)
    {
        Validate(samples.Length, sampleRate, channels);
        return new AudioBuffer((pool ?? BufferPool.Shared).RentCopy(samples), sampleRate, channels);
    }

    /// <summary>
    /// A copy of this audio over a new array (no pool), for callers that keep audio beyond the lifetime of a pooled result (run histories,
    /// saved voices, caches).
    /// </summary>
    /// <returns>The copy; it owns nothing.</returns>
    /// <exception cref="ObjectDisposedException">The buffer was disposed.</exception>
    public AudioBuffer Detach() => new(Samples.ToArray(), SampleRate, Channels);

    /// <summary>
    /// A mono buffer: the average of the channels per frame, rented from <paramref name="pool"/>. When this buffer already is mono the result is a
    /// view of its samples that owns nothing (valid while this buffer is not disposed). Either way the result is a new object that the caller
    /// may dispose without affecting this buffer.
    /// </summary>
    /// <param name="pool">The pool, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <returns>The mono audio; dispose it.</returns>
    public AudioBuffer ToMono(BufferPool? pool = null)
    {
        if (Channels == 1)
        {
            return View();
        }

        int frames = FrameCount;
        var mono = RentSamples(pool, frames);
        try
        {
            Span<float> target = mono.Span;
            ReadOnlySpan<float> samples = Samples.Span;
            float scale = 1f / Channels;
            for (int frame = 0; frame < frames; frame++)
            {
                float sum = 0;
                int offset = frame * Channels;
                for (int channel = 0; channel < Channels; channel++)
                {
                    sum += samples[offset + channel];
                }

                target[frame] = sum * scale;
            }
        }
        catch
        {
            mono.Dispose();
            throw;
        }

        return new AudioBuffer(mono, SampleRate, 1);
    }

    /// <summary>
    /// This audio at another sample rate (band-limited windowed-sinc interpolation: Blackman window, 16 zero crossings per side, low-passed at the
    /// target Nyquist frequency when downsampling), rented from <paramref name="pool"/>. When the rate already matches the result is a view of this
    /// buffer's samples that owns nothing. Either way the result is a new object that the caller may dispose without affecting this buffer.
    /// </summary>
    /// <param name="sampleRate">The target rate in frames per second.</param>
    /// <param name="pool">The pool, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <returns>The resampled audio; dispose it.</returns>
    public AudioBuffer Resample(int sampleRate, BufferPool? pool = null)
        => sampleRate == SampleRate
            ? View()
            : new AudioBuffer(AudioResampler.Resample(Samples.Span, Channels, SampleRate, sampleRate, pool), sampleRate, Channels);

    /// <summary>
    /// This audio with another sample rate and channel count: channels are duplicated (mono to more), averaged (more to mono) or
    /// truncated/repeated as needed, and the signal is resampled. <c>ConvertTo(rate, 1)</c> is the mono signal speech and audio models consume
    /// (e.g. 16 kHz for Whisper): averaged first, then resampled once. Converted samples are rented from <paramref name="pool"/>; when both
    /// already match the result is a view of this buffer's samples that owns nothing. Either way the result is a new object that the caller may
    /// dispose without affecting this buffer.
    /// </summary>
    /// <param name="sampleRate">Target frames per second.</param>
    /// <param name="channels">Target channels per frame.</param>
    /// <param name="pool">The pool, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <returns>The converted audio; dispose it.</returns>
    public AudioBuffer ConvertTo(int sampleRate, int channels, BufferPool? pool = null)
    {
        if (channels <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(channels));
        }

        if (channels == 1 && Channels != 1)
        {
            AudioBuffer mono = ToMono(pool);
            if (sampleRate == SampleRate)
            {
                return mono;
            }

            using (mono)
            {
                return mono.Resample(sampleRate, pool);
            }
        }

        AudioBuffer resampled = Resample(sampleRate, pool);
        if (channels == resampled.Channels)
        {
            return resampled;
        }

        using var source = resampled;
        int frames = source.FrameCount;
        var mixed = RentSamples(pool, frames, channels);
        try
        {
            Span<float> target = mixed.Span;
            ReadOnlySpan<float> sourceSamples = source.Samples.Span;
            for (int frame = 0; frame < frames; frame++)
            {
                for (int channel = 0; channel < channels; channel++)
                {
                    target[frame * channels + channel] = sourceSamples[frame * source.Channels + (channel % source.Channels)];
                }
            }
        }
        catch
        {
            mixed.Dispose();
            throw;
        }

        return new AudioBuffer(mixed, sampleRate, channels);
    }

    /// <summary>Returns pooled samples to their pool; a no-op for buffers over caller memory. Idempotent.</summary>
    public void Dispose() => _owner?.Dispose();

    private AudioBuffer View() => new(Samples, SampleRate, Channels);

    private static void Validate(int length, int sampleRate, int channels)
    {
        if (sampleRate <= 0 || channels <= 0)
        {
            throw new ArgumentException($"Sample rate ({sampleRate}) and channel count ({channels}) must be positive.");
        }

        if (length % channels != 0)
        {
            throw new ArgumentException($"{length} samples are not whole frames of {channels} channels.");
        }
    }
}
