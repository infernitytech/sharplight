using System.Runtime.InteropServices;

namespace Sharplight.Audio;

/// <summary>The built-in <see cref="IAudioFileDecoder"/>: WAV only (<see cref="WavFile"/>). Used when no native decoder is registered.</summary>
internal sealed class WavAudioFileDecoder : IAudioFileDecoder
{
    private readonly BufferPool? _pool;

    /// <summary>Creates the decoder.</summary>
    /// <param name="pool">The pool the decoded samples are rented from, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    public WavAudioFileDecoder(BufferPool? pool = null)
    {
        _pool = pool;
    }

    /// <inheritdoc />
    public AudioBuffer Decode(string path) => WavFile.Read(path, _pool);

    /// <inheritdoc />
    public AudioBuffer Decode(ReadOnlyMemory<byte> data)
    {
        var bytes = MemoryMarshal.TryGetArray(data, out var segment) ? segment : new ArraySegment<byte>(data.ToArray());
        using var stream = new MemoryStream(bytes.Array!, bytes.Offset, bytes.Count, writable: false);
        return WavFile.Read(stream, _pool);
    }

    /// <inheritdoc />
    public IAudioReader OpenReader(string path) => new BufferAudioReader(Decode(path), "wav");

    /// <inheritdoc />
    public IAudioReader OpenReader(ReadOnlyMemory<byte> data) => new BufferAudioReader(Decode(data), "wav");
}
