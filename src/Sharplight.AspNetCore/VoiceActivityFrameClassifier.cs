using Sharplight.Audio;

namespace Sharplight.AspNetCore;

/// <summary>
/// Speech / non-speech of the 10 ms frames of <see cref="SpeechTurnDetector"/> from a voice activity detector's probabilities (Silero; #1780): a frame is speech when a
/// detector frame overlapping it reaches <see cref="RealtimeTurnDetection.Threshold"/> (the probability threshold, as OpenAI defines <c>server_vad</c>'s).
/// The detector analyzes <see cref="ChunkSamples"/> at a time behind <see cref="Lookback"/> of the previous audio, because
/// <see cref="IVoiceActivityDetector.GetProbabilitiesAsync"/> starts every call from a fresh state.
/// </summary>
internal sealed class VoiceActivityFrameClassifier
{
    /// <summary>The audio analyzed at once; turn decisions lag the input by up to this much.</summary>
    public static readonly TimeSpan Chunk = TimeSpan.FromMilliseconds(100);

    /// <summary>The previous audio analyzed again before each chunk, so the detector's state has settled when it reaches the chunk.</summary>
    public static readonly TimeSpan Lookback = TimeSpan.FromMilliseconds(500);

    private readonly IVoiceActivityDetector _detector;
    private readonly int _sampleRate;
    private readonly float _threshold;
    private readonly int _lookback;
    private float[] _history = [];

    /// <summary>Creates the classifier of one stream.</summary>
    /// <param name="detector">The detector (shared: the built-in one serializes its calls).</param>
    /// <param name="sampleRate">The stream's sample rate.</param>
    /// <param name="threshold">The speech probability a frame needs.</param>
    public VoiceActivityFrameClassifier(IVoiceActivityDetector detector, int sampleRate, float threshold)
    {
        _detector = detector;
        _sampleRate = sampleRate;
        _threshold = threshold;
        _lookback = (int)(Lookback.TotalSeconds * sampleRate);
        ChunkSamples = Math.Max(1, (int)(Chunk.TotalSeconds * sampleRate));
    }

    /// <summary>The samples the turn detector collects before it asks (a multiple of its 10 ms frame at the usual rates; the last call of a stream may be shorter).</summary>
    public int ChunkSamples { get; }

    /// <summary>Forgets the previous audio (the client cleared its buffer).</summary>
    public void Reset() => _history = [];

    /// <summary>Classifies the frames of <paramref name="frame"/> samples of the next audio (the last one may be shorter): <see langword="true"/> for speech.</summary>
    public async Task<bool[]> ClassifyAsync(ReadOnlyMemory<float> samples, int frame, CancellationToken cancellationToken)
    {
        var window = new float[_history.Length + samples.Length];
        _history.CopyTo(window, 0);
        samples.Span.CopyTo(window.AsSpan(_history.Length));
        int offset = _history.Length;
        _history = window[Math.Max(0, window.Length - _lookback)..];

        using var probabilities = await _detector.GetProbabilitiesAsync(new AudioBuffer(window, _sampleRate, 1), cancellationToken);
        var p = probabilities.Span;
        // One detector frame in samples of the stream.
        double length = _detector.FrameSamples * (double)_sampleRate / _detector.SampleRate;
        var speech = new bool[(samples.Length + frame - 1) / frame];
        for (int i = 0; i < speech.Length; i++)
        {
            int start = offset + (i * frame);
            int end = Math.Min(window.Length, start + frame);
            int first = Math.Min(p.Length - 1, (int)(start / length));
            int last = Math.Min(p.Length - 1, (int)Math.Ceiling(end / length) - 1);
            for (int j = Math.Max(0, first); j <= last && !speech[i]; j++)
            {
                speech[i] = p[j] >= _threshold;
            }
        }

        return speech;
    }
}
