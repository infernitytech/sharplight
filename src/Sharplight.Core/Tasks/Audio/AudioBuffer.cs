namespace Sharplight.Audio;

/// <summary>
/// Decoded PCM audio: 32-bit float samples, nominally in [-1, 1], interleaved by channel (frame-major: all channels of frame 0,
/// then frame 1, ...). Immutable: the samples are
/// not copied, so keep the memory the buffer was created over unchanged.
/// </summary>
public sealed class AudioBuffer
{
    /// <summary>Creates a buffer over interleaved samples.</summary>
    /// <param name="samples">Interleaved samples; the length must be a multiple of <paramref name="channels"/>. Not copied.</param>
    /// <param name="sampleRate">Frames per second (positive).</param>
    /// <param name="channels">Channel count (positive).</param>
    /// <exception cref="ArgumentException">The rate or channel count is not positive, or the samples are not whole frames.</exception>
    public AudioBuffer(ReadOnlyMemory<float> samples, int sampleRate, int channels = 1)
    {
        if (sampleRate <= 0 || channels <= 0)
        {
            throw new ArgumentException($"Sample rate ({sampleRate}) and channel count ({channels}) must be positive.");
        }

        if (samples.Length % channels != 0)
        {
            throw new ArgumentException($"{samples.Length} samples are not whole frames of {channels} channels.");
        }

        Samples = samples;
        SampleRate = sampleRate;
        Channels = channels;
    }

    /// <summary>Interleaved samples (<see cref="FrameCount"/> · <see cref="Channels"/> values).</summary>
    public ReadOnlyMemory<float> Samples { get; }

    /// <summary>Frames per second.</summary>
    public int SampleRate { get; }

    /// <summary>Channels per frame.</summary>
    public int Channels { get; }

    /// <summary>Number of frames (samples per channel).</summary>
    public int FrameCount => Samples.Length / Channels;

    /// <summary>Length of the audio.</summary>
    public TimeSpan Duration => TimeSpan.FromSeconds((double)FrameCount / SampleRate);

    /// <summary>A mono buffer: the average of the channels per frame, or this buffer when it already is mono.</summary>
    public AudioBuffer ToMono()
    {
        if (Channels == 1)
        {
            return this;
        }

        var mono = new float[FrameCount];
        ReadOnlySpan<float> samples = Samples.Span;
        float scale = 1f / Channels;
        for (int frame = 0; frame < mono.Length; frame++)
        {
            float sum = 0;
            int offset = frame * Channels;
            for (int channel = 0; channel < Channels; channel++)
            {
                sum += samples[offset + channel];
            }

            mono[frame] = sum * scale;
        }

        return new AudioBuffer(mono, SampleRate, 1);
    }

    /// <summary>
    /// This audio at another sample rate (band-limited, see <see cref="AudioResampler"/>), or this buffer when the rate already matches.
    /// </summary>
    /// <param name="sampleRate">The target rate in frames per second.</param>
    public AudioBuffer Resample(int sampleRate)
        => sampleRate == SampleRate ? this : new AudioBuffer(AudioResampler.Resample(Samples.Span, Channels, SampleRate, sampleRate), sampleRate, Channels);

    /// <summary>
    /// The mono signal at <paramref name="sampleRate"/> that speech and audio models consume (e.g. 16 kHz for Whisper): channels are
    /// averaged, then the signal is resampled.
    /// </summary>
    /// <param name="sampleRate">The model's input rate.</param>
    public AudioBuffer ToModelInput(int sampleRate) => ToMono().Resample(sampleRate);

    /// <summary>
    /// This audio with another sample rate and channel count: resampled, then channels are duplicated (mono to more), averaged
    /// (more to mono) or truncated/repeated as needed. Returns this buffer when both already match.
    /// </summary>
    /// <param name="sampleRate">Target frames per second.</param>
    /// <param name="channels">Target channels per frame.</param>
    public AudioBuffer ConvertTo(int sampleRate, int channels)
    {
        if (channels <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(channels));
        }

        AudioBuffer resampled = Resample(sampleRate);
        if (channels == resampled.Channels)
        {
            return resampled;
        }

        int frames = resampled.FrameCount;
        var mixed = new float[frames * channels];
        AudioBuffer source = channels == 1 ? resampled.ToMono() : resampled;
        ReadOnlySpan<float> sourceSamples = source.Samples.Span;
        for (int frame = 0; frame < frames; frame++)
        {
            for (int channel = 0; channel < channels; channel++)
            {
                mixed[frame * channels + channel] = sourceSamples[frame * source.Channels + (channel % source.Channels)];
            }
        }

        return new AudioBuffer(mixed, sampleRate, channels);
    }
}
