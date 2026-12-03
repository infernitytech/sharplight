namespace Sharplight.Audio;

/// <summary>The built-in <see cref="IAudioFileDecoder"/>: WAV only (<see cref="WavFile"/>). Used when no native decoder is registered.</summary>
internal sealed class WavAudioFileDecoder : IAudioFileDecoder
{
    /// <inheritdoc />
    public AudioBuffer Decode(string path) => WavFile.Read(path);

    /// <inheritdoc />
    public AudioBuffer Decode(ReadOnlyMemory<byte> data)
    {
        using var stream = new MemoryStream(data.ToArray(), writable: false);
        return WavFile.Read(stream);
    }

    /// <inheritdoc />
    public IAudioReader OpenReader(string path) => new BufferAudioReader(Decode(path), "wav");

    /// <inheritdoc />
    public IAudioReader OpenReader(ReadOnlyMemory<byte> data) => new BufferAudioReader(Decode(data), "wav");
}
