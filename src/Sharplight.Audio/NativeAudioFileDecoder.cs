namespace Sharplight.Audio;

/// <summary>
/// <see cref="IAudioFileDecoder"/> over the native library: WAV (16/24/32-bit integer, float), FLAC, MP3, Ogg Vorbis and Ogg Opus, detected from
/// the content. Opus is always decoded at 48 kHz (the codec's native rate).
/// </summary>
internal sealed class NativeAudioFileDecoder : IAudioFileDecoder
{
    private const int ChunkFrames = 16384;
    private readonly BufferPool? _pool;

    /// <summary>Creates the decoder.</summary>
    /// <param name="pool">The pool the decoded samples are rented from, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    public NativeAudioFileDecoder(BufferPool? pool = null)
    {
        _pool = pool;
    }

    /// <inheritdoc />
    public AudioBuffer Decode(string path)
    {
        using NativeAudioReader reader = NativeAudioReader.Open(path);
        return ReadAll(reader);
    }

    /// <inheritdoc />
    public AudioBuffer Decode(ReadOnlyMemory<byte> data)
    {
        using NativeAudioReader reader = NativeAudioReader.Open(data);
        return ReadAll(reader);
    }

    /// <inheritdoc />
    public IAudioReader OpenReader(string path) => NativeAudioReader.Open(path);

    /// <inheritdoc />
    public IAudioReader OpenReader(ReadOnlyMemory<byte> data) => NativeAudioReader.Open(data);

    private AudioBuffer ReadAll(NativeAudioReader reader)
    {
        AudioStreamInfo info = reader.Info;
        int channels = info.Channels;
        long expected = info.TotalFrames ?? 0;
        int capacity = (int)Math.Min(Math.Max(expected, ChunkFrames), int.MaxValue / channels - ChunkFrames) * channels;
        using var writer = new PooledBufferWriter<float>(_pool, capacity);
        while (true)
        {
            int read = reader.Read(writer.GetSpan(ChunkFrames * channels)[..(ChunkFrames * channels)]);
            if (read == 0)
            {
                break;
            }

            writer.Advance(read * channels);
        }

        return new AudioBuffer(writer.DetachBuffer(), info.SampleRate, channels);
    }
}
