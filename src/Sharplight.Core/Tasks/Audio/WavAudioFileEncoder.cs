using System.Buffers;

namespace Sharplight.Audio;

/// <summary>The built-in <see cref="IAudioFileEncoder"/>: WAV only (<see cref="WavFile"/>). Used when no native encoder is registered.</summary>
/// <param name="pool">The pool of <see cref="Encode(AudioBuffer, AudioEncodeOptions?)"/>'s results, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
internal sealed class WavAudioFileEncoder(BufferPool? pool = null) : IAudioFileEncoder
{
    private readonly BufferPool _pool = pool ?? BufferPool.Shared;

    /// <inheritdoc />
    public bool SupportsFormat(AudioEncodingFormat format) => WavFile.Supports(format);

    /// <inheritdoc />
    public PooledBuffer<byte> Encode(AudioBuffer audio, AudioEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var format = WavFormat(options);
        var buffer = _pool.Rent<byte>(WavFile.EncodedLength(audio, format));
        try
        {
            WavFile.Write(buffer.Span, audio, format);
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public void Encode(AudioBuffer audio, IBufferWriter<byte> destination, AudioEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentNullException.ThrowIfNull(destination);
        var format = WavFormat(options);
        int length = WavFile.EncodedLength(audio, format);
        WavFile.Write(destination.GetSpan(length)[..length], audio, format);
        destination.Advance(length);
    }

    /// <inheritdoc />
    public void Save(AudioBuffer audio, string path, AudioEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(audio);
        WavFile.Write(path, audio, WavFormat(options));
    }

    private static AudioEncodingFormat WavFormat(AudioEncodeOptions? options)
    {
        var format = options?.Format ?? AudioEncodingFormat.WavPcm16;
        return WavFile.Supports(format)
            ? format
            : throw new NotSupportedException($"The built-in encoder cannot write {format}; register Sharplight.Audio (services.AddSharplightAudio()).");
    }
}
