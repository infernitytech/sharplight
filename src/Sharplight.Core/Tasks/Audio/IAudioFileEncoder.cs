using System.Buffers;

namespace Sharplight.Audio;

/// <summary>
/// Encodes <see cref="AudioBuffer"/>s to audio files. Resolve it from the container: <c>services.AddWavAudioCodecs()</c> registers the built-in WAV-only
/// encoder, <c>services.AddSharplightAudio()</c> (package <c>Sharplight.Audio</c>) one that also writes Ogg Opus. Not to be confused with neural
/// audio codecs (<see cref="IAudioCodec"/>).
/// </summary>
public interface IAudioFileEncoder
{
    /// <summary>Whether <paramref name="format"/> can be written by this encoder.</summary>
    /// <param name="format">The format to test.</param>
    public bool SupportsFormat(AudioEncodingFormat format);

    /// <summary>Encodes audio into a buffer the caller owns (docs/api/buffers.md), rented from the encoder's <see cref="BufferPool"/>.</summary>
    /// <param name="audio">The audio.</param>
    /// <param name="options">Format and bit rate; <see langword="null"/> selects 16-bit WAV.</param>
    /// <returns>The encoded file; dispose it to return the buffer to the pool.</returns>
    /// <exception cref="NotSupportedException">The format or the audio's sample rate / channel count is not supported by the format.</exception>
    public PooledBuffer<byte> Encode(AudioBuffer audio, AudioEncodeOptions? options = null);

    /// <summary>Encodes audio and appends the file to <paramref name="destination"/> (a caller-supplied buffer, a pipe writer, ...).</summary>
    /// <param name="audio">The audio.</param>
    /// <param name="destination">Receives the encoded file.</param>
    /// <param name="options">Format and bit rate; <see langword="null"/> selects 16-bit WAV.</param>
    /// <exception cref="NotSupportedException">The format or the audio's sample rate / channel count is not supported by the format.</exception>
    public void Encode(AudioBuffer audio, IBufferWriter<byte> destination, AudioEncodeOptions? options = null);

    /// <summary>Encodes audio to a file, replacing it.</summary>
    /// <param name="audio">The audio.</param>
    /// <param name="path">The file to write.</param>
    /// <param name="options">Format and bit rate; <see langword="null"/> selects 16-bit WAV.</param>
    /// <exception cref="NotSupportedException">The format or the audio's sample rate / channel count is not supported by the format.</exception>
    public void Save(AudioBuffer audio, string path, AudioEncodeOptions? options = null);
}
