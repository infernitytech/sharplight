using Sharplight.Audio;

namespace Sharplight.Video.Ffmpeg;

/// <summary>
/// Cuts the resampler's output of <see cref="FfmpegVideoReader.ReadAudioChunks"/> into pooled <see cref="AudioBuffer"/> chunks of a fixed frame count
/// (the last one shorter). Holds one chunk and one resampler buffer, whatever the length of the track.
/// </summary>
internal sealed class AudioChunker
{
    private readonly BufferPool _pool;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly Action<AudioBuffer> _emit;
    private readonly float[] _pending;
    private float[] _scratch = [];
    private int _filled;

    /// <param name="pool">The pool of the emitted chunks.</param>
    /// <param name="sampleRate">The rate of the samples.</param>
    /// <param name="channels">Interleaved channels.</param>
    /// <param name="chunkFrames">Frames per chunk.</param>
    /// <param name="emit">Receives each chunk and owns it.</param>
    public AudioChunker(BufferPool pool, int sampleRate, int channels, int chunkFrames, Action<AudioBuffer> emit)
    {
        _pool = pool;
        _sampleRate = sampleRate;
        _channels = channels;
        _emit = emit;
        _pending = new float[checked(chunkFrames * channels)];
    }

    /// <summary>A buffer for at least <paramref name="frames"/> frames for the resampler to write; then call <see cref="Append"/>.</summary>
    /// <param name="frames">Frames the resampler may write.</param>
    /// <returns>The buffer (reused between calls).</returns>
    public float[] Scratch(int frames)
    {
        int length = checked(frames * _channels);
        if (_scratch.Length < length)
        {
            _scratch = new float[length];
        }

        return _scratch;
    }

    /// <summary>Takes the first <paramref name="frames"/> frames of <see cref="Scratch"/>, emitting every chunk that fills up.</summary>
    /// <param name="frames">Frames the resampler wrote.</param>
    public void Append(int frames)
    {
        ReadOnlySpan<float> source = _scratch.AsSpan(0, checked(frames * _channels));
        while (!source.IsEmpty)
        {
            int take = Math.Min(source.Length, _pending.Length - _filled);
            source[..take].CopyTo(_pending.AsSpan(_filled));
            _filled += take;
            source = source[take..];
            if (_filled == _pending.Length)
            {
                Flush();
            }
        }
    }

    /// <summary>Emits the frames collected so far as a (shorter) chunk.</summary>
    public void Flush()
    {
        if (_filled == 0)
        {
            return;
        }

        var chunk = AudioBuffer.CopyOf(_pending.AsSpan(0, _filled), _sampleRate, _channels, _pool);
        _filled = 0;
        _emit(chunk);
    }
}
