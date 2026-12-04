namespace Sharplight.Audio;

/// <summary>
/// The discrete codes an <see cref="IAudioCodec"/> produced for a piece of audio: one code per codebook per frame. Codes a codec produced own
/// pooled memory (docs/api/buffers.md, #1513): dispose them (<c>using var codes = …</c>) to return it, after which <see cref="Values"/> and
/// <see cref="Scales"/> throw. Codes built over caller memory own nothing and <see cref="Dispose"/> is a no-op for them.
/// </summary>
public sealed class CodecCodes : IDisposable
{
    private readonly PooledBuffer<int>? _valuesOwner;
    private readonly PooledBuffer<float>? _scalesOwner;
    private readonly ReadOnlyMemory<int> _values;
    private readonly ReadOnlyMemory<float> _scales;

    /// <summary>Creates codes from codebook-major values.</summary>
    /// <param name="codebooks">The number of codebooks (residual quantizer stages).</param>
    /// <param name="frames">The number of frames.</param>
    /// <param name="values">The codes, codebook-major: <c>values[codebook * frames + frame]</c>. Not copied.</param>
    /// <exception cref="ArgumentException">The length is not <c>codebooks · frames</c>.</exception>
    public CodecCodes(int codebooks, int frames, ReadOnlyMemory<int> values)
        : this(codebooks, frames, values, ReadOnlyMemory<float>.Empty)
    {
    }

    /// <summary>Creates codes from codebook-major values and the per-chunk scales of a normalizing codec (EnCodec 48 kHz).</summary>
    /// <param name="codebooks">The number of codebooks (residual quantizer stages).</param>
    /// <param name="frames">The number of frames.</param>
    /// <param name="values">The codes, codebook-major: <c>values[codebook * frames + frame]</c>. Not copied.</param>
    /// <param name="scales">One scale per chunk of the encoded audio (see <see cref="Scales"/>), or empty. Not copied.</param>
    /// <exception cref="ArgumentException">The length is not <c>codebooks · frames</c>.</exception>
    public CodecCodes(int codebooks, int frames, ReadOnlyMemory<int> values, ReadOnlyMemory<float> scales)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(codebooks);
        ArgumentOutOfRangeException.ThrowIfNegative(frames);
        if (values.Length != (long)codebooks * frames)
        {
            throw new ArgumentException($"Expected {(long)codebooks * frames} codes for {codebooks} codebooks and {frames} frames, got {values.Length}.", nameof(values));
        }

        Codebooks = codebooks;
        Frames = frames;
        _values = values;
        _scales = scales;
    }

    /// <summary>Creates codes that own pooled values (and scales): <see cref="Dispose"/> disposes them.</summary>
    /// <param name="codebooks">The number of codebooks (residual quantizer stages).</param>
    /// <param name="frames">The number of frames.</param>
    /// <param name="values">The codes, codebook-major: <c>values[codebook * frames + frame]</c>. The codes take ownership.</param>
    /// <param name="scales">One scale per chunk of the encoded audio (see <see cref="Scales"/>), or <see langword="null"/>. The codes take ownership.</param>
    /// <exception cref="ArgumentException">The length is not <c>codebooks · frames</c>.</exception>
    public CodecCodes(int codebooks, int frames, PooledBuffer<int> values, PooledBuffer<float>? scales = null)
        : this(codebooks, frames, ValuesOf(values), scales is null ? ReadOnlyMemory<float>.Empty : (ReadOnlyMemory<float>)scales.Memory)
    {
        _valuesOwner = values;
        _scalesOwner = scales;
    }

    /// <summary>The number of codebooks (residual quantizer stages).</summary>
    public int Codebooks { get; }

    /// <summary>The number of frames.</summary>
    public int Frames { get; }

    /// <summary>The codes, codebook-major: <c>Values[codebook * Frames + frame]</c>. For pooled codes a view valid until <see cref="Dispose"/>.</summary>
    /// <exception cref="ObjectDisposedException">The codes own pooled memory and were disposed.</exception>
    public ReadOnlyMemory<int> Values
    {
        get
        {
            ObjectDisposedException.ThrowIf(_valuesOwner is { IsDisposed: true }, this);
            return _values;
        }
    }

    /// <summary>
    /// The scale of each chunk of the encoded audio, for codecs that normalize their input (<see cref="AudioCodecGraphs.NormalizeKey"/>: the chunk's RMS,
    /// which the decoder multiplies its audio by); empty for the others. A normalizing codec decodes codes without scales at scale 1. For pooled
    /// codes a view valid until <see cref="Dispose"/>.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The codes own pooled memory and were disposed.</exception>
    public ReadOnlyMemory<float> Scales
    {
        get
        {
            ObjectDisposedException.ThrowIf(_valuesOwner is { IsDisposed: true }, this);
            return _scales;
        }
    }

    /// <summary>The code of one codebook at one frame.</summary>
    /// <param name="codebook">The codebook.</param>
    /// <param name="frame">The frame.</param>
    public int this[int codebook, int frame] => Values.Span[(codebook * Frames) + frame];

    /// <summary>The codes of one codebook over all frames: a view of <see cref="Values"/>, valid while the codes are not disposed.</summary>
    /// <param name="codebook">The codebook.</param>
    public ReadOnlySpan<int> Codebook(int codebook) => Values.Span.Slice(codebook * Frames, Frames);

    /// <summary>Returns pooled values and scales to their pool; a no-op for codes over caller memory. Idempotent.</summary>
    public void Dispose()
    {
        _valuesOwner?.Dispose();
        _scalesOwner?.Dispose();
    }

    private static ReadOnlyMemory<int> ValuesOf(PooledBuffer<int> values)
    {
        ArgumentNullException.ThrowIfNull(values);
        return values.Memory;
    }
}
