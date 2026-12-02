namespace Sharplight.Audio;

/// <summary>The discrete codes an <see cref="IAudioCodec"/> produced for a piece of audio: one code per codebook per frame.</summary>
public sealed class CodecCodes
{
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
        Values = values;
        Scales = scales;
    }

    /// <summary>The number of codebooks (residual quantizer stages).</summary>
    public int Codebooks { get; }

    /// <summary>The number of frames.</summary>
    public int Frames { get; }

    /// <summary>The codes, codebook-major: <c>Values[codebook * Frames + frame]</c>.</summary>
    public ReadOnlyMemory<int> Values { get; }

    /// <summary>
    /// The scale of each chunk of the encoded audio, for codecs that normalize their input (<see cref="AudioCodecGraphs.NormalizeKey"/>: the chunk's RMS,
    /// which the decoder multiplies its audio by); empty for the others. A normalizing codec decodes codes without scales at scale 1.
    /// </summary>
    public ReadOnlyMemory<float> Scales { get; }

    /// <summary>The code of one codebook at one frame.</summary>
    /// <param name="codebook">The codebook.</param>
    /// <param name="frame">The frame.</param>
    public int this[int codebook, int frame] => Values.Span[(codebook * Frames) + frame];

    /// <summary>The codes of one codebook over all frames.</summary>
    /// <param name="codebook">The codebook.</param>
    public ReadOnlySpan<int> Codebook(int codebook) => Values.Span.Slice(codebook * Frames, Frames);
}
