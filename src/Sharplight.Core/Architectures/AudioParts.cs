using Sharplight.Audio;

namespace Sharplight.Architectures;

/// <summary>
/// The decoded slices of an utterance, concatenated into one pooled <see cref="AudioBuffer"/>: the slices are copied into a buffer rented once and disposed with this collector.
/// </summary>
internal sealed class AudioParts : IDisposable
{
    private readonly List<AudioBuffer> _parts = [];

    /// <summary>Adds a slice; this collector disposes it.</summary>
    /// <param name="part">The slice.</param>
    public void Add(AudioBuffer part) => _parts.Add(part);

    /// <summary>The slices as one mono buffer rented from <paramref name="pool"/> (the slices stay until this collector is disposed).</summary>
    /// <param name="sampleRate">The rate of the result.</param>
    /// <param name="pool">The pool to rent from.</param>
    public AudioBuffer ToBuffer(int sampleRate, BufferPool? pool)
    {
        int total = 0;
        foreach (var part in _parts)
        {
            total += part.Samples.Length;
        }

        var samples = AudioBuffer.RentSamples(pool, total);
        try
        {
            int offset = 0;
            foreach (var part in _parts)
            {
                part.Samples.Span.CopyTo(samples.Span[offset..]);
                offset += part.Samples.Length;
            }

            return new AudioBuffer(samples, sampleRate);
        }
        catch
        {
            samples.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var part in _parts)
        {
            part.Dispose();
        }

        _parts.Clear();
    }
}
