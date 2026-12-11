namespace Sharplight.AspNetCore;

/// <summary>
/// Voice activity of <see cref="RealtimeTurnDetection"/> over a mono stream, in 10 ms frames: <see cref="Push"/> splits audio into the parts before, inside and
/// after a turn, keeping the last <see cref="RealtimeTurnDetection.PrefixPadding"/> of the audio between turns to start the next turn with. A frame is speech by
/// the voice activity detector's probability when the session has one (<see cref="VoiceActivityFrameClassifier"/>, #1780; a frame then waits until the detector
/// frames covering it are complete, or until <see cref="Flush"/>), else by its RMS level (<see cref="RealtimeTurnDetection.Level"/>).
/// </summary>
/// <param name="settings">The thresholds.</param>
/// <param name="sampleRate">The stream's sample rate.</param>
/// <param name="classifier">The voice activity detector's classifier, or <see langword="null"/> for the energy rule.</param>
internal sealed class SpeechTurnDetector(RealtimeTurnDetection settings, int sampleRate, VoiceActivityFrameClassifier? classifier = null) : IDisposable
{
    private readonly int _frame = Math.Max(1, sampleRate / 100);
    private readonly int _prefixSamples = (int)(settings.PrefixPadding.TotalSeconds * sampleRate);
    private readonly int _silenceSamples = Math.Max(1, (int)(settings.SilenceDuration.TotalSeconds * sampleRate));
    private readonly float _level = settings.Level;
    private readonly List<float> _prefix = [];
    // Audio not classified yet (the detector frames covering it are not complete), the stream position of its first sample and its position in the classifier.
    private readonly List<float> _pending = [];
    private long _pendingPosition;
    private long _pendingOffset;
    private int _silence;

    /// <summary>The stream's sample rate.</summary>
    public int SampleRate => sampleRate;

    /// <summary>Whether a turn is open.</summary>
    public bool InTurn { get; private set; }

    /// <summary>Closes the open turn without a <c>stopped</c> callback (the client committed it); the audio after it stays.</summary>
    public void EndTurn()
    {
        InTurn = false;
        _silence = 0;
    }

    /// <summary>Forgets the open turn, the kept prefix and the audio not classified yet (the client cleared its buffer).</summary>
    public void Reset()
    {
        InTurn = false;
        _silence = 0;
        _prefix.Clear();
        _pending.Clear();
        _pendingOffset = 0;
        classifier?.Reset();
    }

    /// <inheritdoc/>
    public void Dispose()
        => classifier?.Dispose();

    /// <summary>
    /// Takes the next audio, whose first sample is the stream's sample <paramref name="position"/>, and calls back in order: <paramref name="started"/> with the start
    /// (sample position, including the prefix padding) when a turn opens, <paramref name="audio"/> with the samples that belong to the open turn (the prefix first), and
    /// <paramref name="stopped"/> with the end position when a turn closes. With a detector, audio whose detector frames are not complete waits for the next call or <see cref="Flush"/>.
    /// </summary>
    public async Task Push(ReadOnlyMemory<float> samples, long position, Func<long, Task> started, Func<ReadOnlyMemory<float>, Task> audio, Func<long, Task> stopped,
        CancellationToken cancellationToken = default)
    {
        if (classifier is null)
        {
            await Split(samples, position, Energy(samples.Span), started, audio, stopped);
            return;
        }

        if (_pending.Count == 0)
        {
            _pendingPosition = position;
        }

        _pending.AddRange(samples.Span);
        await classifier.AppendAsync(samples, cancellationToken);
        int ready = (int)Math.Min(_pending.Count, (classifier.Covered - _pendingOffset) / _frame * _frame);
        if (ready > 0)
        {
            await Classify(ready, started, audio, stopped);
        }
    }

    /// <summary>
    /// Classifies the audio that waits for the detector (the input ended or the client committed), with the same callbacks as <see cref="Push"/>: the detector's last
    /// frame is completed with zeros, and its analysis starts over with the next audio.
    /// </summary>
    public async Task Flush(Func<long, Task> started, Func<ReadOnlyMemory<float>, Task> audio, Func<long, Task> stopped, CancellationToken cancellationToken = default)
    {
        if (_pending.Count > 0)
        {
            await classifier!.FlushAsync(cancellationToken);
            await Classify(_pending.Count, started, audio, stopped);
            classifier.Reset();
            _pendingOffset = 0;
        }
    }

    private async Task Classify(int count, Func<long, Task> started, Func<ReadOnlyMemory<float>, Task> audio, Func<long, Task> stopped)
    {
        float[] chunk = [.. _pending.GetRange(0, count)];
        long position = _pendingPosition;
        var speech = new bool[(count + _frame - 1) / _frame];
        for (int i = 0; i < speech.Length; i++)
        {
            long start = _pendingOffset + (i * (long)_frame);
            speech[i] = classifier!.IsSpeech(start, Math.Min(_pendingOffset + count, start + _frame));
        }

        _pending.RemoveRange(0, count);
        _pendingPosition += count;
        _pendingOffset += count;
        await Split(chunk, position, speech, started, audio, stopped);
    }

    // The state machine over classified frames (speech[i] covers the samples [i · frame, (i + 1) · frame)).
    private async Task Split(ReadOnlyMemory<float> samples, long position, bool[] speech, Func<long, Task> started, Func<ReadOnlyMemory<float>, Task> audio,
        Func<long, Task> stopped)
    {
        int turnFrom = 0;
        for (int index = 0, offset = 0; offset < samples.Length; index++, offset += _frame)
        {
            int length = Math.Min(_frame, samples.Length - offset);
            var frame = samples.Slice(offset, length);
            if (!InTurn)
            {
                if (!speech[index])
                {
                    _prefix.AddRange(frame.Span);
                    if (_prefix.Count > _prefixSamples)
                    {
                        _prefix.RemoveRange(0, _prefix.Count - _prefixSamples);
                    }

                    continue;
                }

                InTurn = true;
                _silence = 0;
                await started(position + offset - _prefix.Count);
                if (_prefix.Count > 0)
                {
                    await audio(_prefix.ToArray());
                    _prefix.Clear();
                }

                turnFrom = offset;
                continue;
            }

            _silence = speech[index] ? 0 : _silence + length;
            if (_silence >= _silenceSamples)
            {
                await audio(samples[turnFrom..(offset + length)]);
                InTurn = false;
                _silence = 0;
                await stopped(position + offset + length);
                turnFrom = offset + length;
            }
        }

        if (InTurn && turnFrom < samples.Length)
        {
            await audio(samples[turnFrom..]);
        }
    }

    private bool[] Energy(ReadOnlySpan<float> samples)
    {
        var speech = new bool[(samples.Length + _frame - 1) / _frame];
        for (int i = 0; i < speech.Length; i++)
        {
            int offset = i * _frame;
            speech[i] = Rms(samples.Slice(offset, Math.Min(_frame, samples.Length - offset))) >= _level;
        }

        return speech;
    }

    private static float Rms(ReadOnlySpan<float> frame)
    {
        double sum = 0;
        foreach (float sample in frame)
        {
            sum += sample * sample;
        }

        return frame.Length == 0 ? 0 : (float)Math.Sqrt(sum / frame.Length);
    }
}
