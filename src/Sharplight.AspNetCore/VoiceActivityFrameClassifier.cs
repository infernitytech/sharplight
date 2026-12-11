using Sharplight.Audio;

namespace Sharplight.AspNetCore;

/// <summary>
/// Speech / non-speech of the 10 ms frames of <see cref="SpeechTurnDetector"/> from a voice activity detector's probabilities (Silero; #1780): a frame is speech when a
/// detector frame overlapping it reaches <see cref="RealtimeTurnDetection.Threshold"/> (the probability threshold, as OpenAI defines <c>server_vad</c>'s).
/// The audio runs through one <see cref="IVoiceActivityStream"/> (#2873), which keeps the detector's state from frame to frame, so every sample is analyzed once and a
/// frame can be classified as soon as the detector frames covering it are complete (Silero: 32 ms, plus about 1 ms of resampling at other rates).
/// Positions count the stream's samples since the classifier started or was <see cref="Reset"/>.
/// </summary>
internal sealed class VoiceActivityFrameClassifier : IDisposable
{
    private readonly IVoiceActivityStream _stream;
    private readonly float _threshold;
    // One detector frame in samples of the stream.
    private readonly double _frameLength;
    private readonly List<float> _probabilities = [];
    // The detector frame index of _probabilities[0].
    private long _firstFrame;
    private long _frames;
    private bool _flushed;

    /// <summary>Creates the classifier of one stream.</summary>
    /// <param name="detector">The detector (shared: its streams serialize their frames).</param>
    /// <param name="sampleRate">The stream's sample rate.</param>
    /// <param name="threshold">The speech probability a frame needs.</param>
    public VoiceActivityFrameClassifier(IVoiceActivityDetector detector, int sampleRate, float threshold)
    {
        _stream = detector.CreateStream(sampleRate);
        _threshold = threshold;
        _frameLength = detector.FrameSamples * (double)sampleRate / detector.SampleRate;
    }

    /// <summary>The samples taken since the start or the last <see cref="Reset"/>.</summary>
    public long Received { get; private set; }

    /// <summary>The samples the completed detector frames cover (all of <see cref="Received"/> after <see cref="FlushAsync"/>).</summary>
    public long Covered => _flushed ? Received : Math.Min(Received, (long)Math.Floor(_frames * _frameLength));

    /// <summary>Analyzes the next samples of the stream.</summary>
    public async Task AppendAsync(ReadOnlyMemory<float> samples, CancellationToken cancellationToken)
    {
        using var probabilities = await _stream.ProcessAsync(samples, cancellationToken);
        Add(probabilities.Span);
        Received += samples.Length;
    }

    /// <summary>Completes the last detector frame (the input ended or the client committed), so that every sample taken is covered; <see cref="Reset"/> follows.</summary>
    public Task FlushAsync(CancellationToken cancellationToken)
    {
        using var probabilities = _stream.Flush(cancellationToken);
        Add(probabilities.Span);
        _flushed = true;
        return Task.CompletedTask;
    }

    /// <summary>Whether the samples <c>[start, end)</c> (within <see cref="Covered"/>) contain speech; forgets the detector frames that end at or before <paramref name="start"/>.</summary>
    public bool IsSpeech(long start, long end)
    {
        long first = (long)(start / _frameLength);
        Discard(first);
        long last = Math.Min(_frames - 1, (long)Math.Ceiling(end / _frameLength) - 1);
        for (long j = Math.Max(first, _firstFrame); j <= last; j++)
        {
            if (_probabilities[(int)(j - _firstFrame)] >= _threshold)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Starts over (the client cleared its buffer, or after <see cref="FlushAsync"/>): the detector's state, the buffered audio and the positions.</summary>
    public void Reset()
    {
        _stream.Reset();
        _probabilities.Clear();
        _firstFrame = 0;
        _frames = 0;
        _flushed = false;
        Received = 0;
    }

    /// <inheritdoc/>
    public void Dispose()
        => _stream.Dispose();

    private void Add(ReadOnlySpan<float> probabilities)
    {
        foreach (float p in probabilities)
        {
            _probabilities.Add(p);
        }

        _frames += probabilities.Length;
    }

    private void Discard(long frame)
    {
        int drop = (int)Math.Clamp(frame - _firstFrame, 0, _probabilities.Count);
        if (drop > 0)
        {
            _probabilities.RemoveRange(0, drop);
            _firstFrame += drop;
        }
    }
}
