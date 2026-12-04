namespace Sharplight.Audio;

/// <summary>
/// Decodes audio files to <see cref="AudioBuffer"/>s; the format is detected from the content, not the extension. Resolve it from the container:
/// <c>services.AddWavAudioCodecs()</c> registers the built-in WAV-only decoder, <c>services.AddSharplightAudio()</c> (package <c>Sharplight.Audio</c>)
/// one that also reads FLAC, MP3, Ogg Vorbis and Ogg Opus. Not to be confused with neural audio codecs (<see cref="IAudioCodec"/>).
/// </summary>
public interface IAudioFileDecoder
{
    /// <summary>Decodes a whole file at its stored sample rate and channel count. The result owns pooled samples; the caller disposes it.</summary>
    /// <param name="path">The file to read.</param>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is corrupt or in an unsupported format.</exception>
    public AudioBuffer Decode(string path);

    /// <summary>Decodes a whole in-memory file. The result owns pooled samples; the caller disposes it.</summary>
    /// <param name="data">The file content.</param>
    /// <exception cref="InvalidDataException">The data is corrupt or in an unsupported format.</exception>
    public AudioBuffer Decode(ReadOnlyMemory<byte> data);

    /// <summary>Opens a file for chunked reading.</summary>
    /// <param name="path">The file to read.</param>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is corrupt or in an unsupported format.</exception>
    public IAudioReader OpenReader(string path);

    /// <summary>Opens in-memory data for chunked reading; the data is copied.</summary>
    /// <param name="data">The file content.</param>
    /// <exception cref="InvalidDataException">The data is corrupt or in an unsupported format.</exception>
    public IAudioReader OpenReader(ReadOnlyMemory<byte> data);
}
