namespace Sharplight.Audio;

/// <summary>
/// Frame-level features of a recording: channel-major [<see cref="Channels"/>, <see cref="Frames"/>] f32 in a buffer it owns (rented from the
/// extractor's <see cref="BufferPool"/>, #1547). The consumer disposes it once the values are uploaded or copied; <see cref="Values"/> throws after that.
/// </summary>
internal sealed class AudioFeatures : IDisposable
{
    private readonly PooledBuffer<float> _values;

    /// <summary>Takes ownership of pooled feature values.</summary>
    /// <param name="values">Channel-major values, exactly <paramref name="channels"/> · <paramref name="frames"/>; disposed with the features.</param>
    /// <param name="channels">Feature channels.</param>
    /// <param name="frames">Frames.</param>
    public AudioFeatures(PooledBuffer<float> values, int channels, int frames)
    {
        if (values.Length != (long)channels * frames)
        {
            throw new ArgumentException($"{values.Length} values are not [{channels}, {frames}].");
        }

        _values = values;
        Channels = channels;
        Frames = frames;
    }

    /// <summary>Wraps feature values (no pool; for tests and one-off callers).</summary>
    /// <param name="values">Channel-major values; not copied.</param>
    /// <param name="channels">Feature channels.</param>
    /// <param name="frames">Frames.</param>
    public AudioFeatures(float[] values, int channels, int frames)
        : this(PooledBuffer<float>.FromArray(values), channels, frames)
    {
    }

    /// <summary>Channel-major values, valid until <see cref="Dispose"/>.</summary>
    /// <exception cref="ObjectDisposedException">The features were disposed.</exception>
    public Span<float> Values => _values.Span;

    /// <summary>Feature channels.</summary>
    public int Channels { get; }

    /// <summary>Frames.</summary>
    public int Frames { get; }

    /// <summary>The time-major copy [<see cref="Frames"/>, <see cref="Channels"/>] in a new array (for callers that keep it).</summary>
    public float[] ToTimeMajor()
    {
        var result = new float[Values.Length];
        WriteTimeMajor(result);
        return result;
    }

    /// <summary>Writes the time-major [<see cref="Frames"/>, <see cref="Channels"/>] transpose into <paramref name="destination"/>.</summary>
    /// <param name="destination">Receives Frames · Channels values.</param>
    public void WriteTimeMajor(Span<float> destination)
    {
        ReadOnlySpan<float> values = Values;
        for (int c = 0; c < Channels; c++)
        {
            var row = values.Slice(c * Frames, Frames);
            for (int f = 0; f < Frames; f++)
            {
                destination[(f * Channels) + c] = row[f];
            }
        }
    }

    /// <summary>
    /// Copies frames <c>[first, first + count)</c> into a channel-major [<see cref="Channels"/>, <paramref name="count"/>] window; frames past
    /// the end are filled with <paramref name="fill"/>.
    /// </summary>
    /// <param name="first">The first frame.</param>
    /// <param name="count">Frames per window.</param>
    /// <param name="destination">Receives Channels · count values.</param>
    /// <param name="fill">The value of frames past the end.</param>
    public void CopyWindow(int first, int count, Span<float> destination, float fill = 0f)
    {
        ReadOnlySpan<float> values = Values;
        int available = Math.Clamp(Frames - first, 0, count);
        for (int channel = 0; channel < Channels; channel++)
        {
            var row = destination.Slice(channel * count, count);
            values.Slice((channel * Frames) + first, available).CopyTo(row);
            row[available..].Fill(fill);
        }
    }

    /// <summary>Returns the values to their pool. Idempotent.</summary>
    public void Dispose() => _values.Dispose();
}
