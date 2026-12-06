namespace Sharplight.AspNetCore;

/// <summary>
/// Energy-based voice activity of <see cref="RealtimeTurnDetection"/> over a mono stream, in 10 ms frames: <see cref="Push"/> splits audio into the parts before, inside and
/// after a turn, keeping the last <see cref="RealtimeTurnDetection.PrefixPadding"/> of the audio between turns to start the next turn with.
/// </summary>
/// <param name="settings">The thresholds.</param>
/// <param name="sampleRate">The stream's sample rate.</param>
internal sealed class SpeechTurnDetector(RealtimeTurnDetection settings, int sampleRate)
{
    private readonly int _frame = Math.Max(1, sampleRate / 100);
    private readonly int _prefixSamples = (int)(settings.PrefixPadding.TotalSeconds * sampleRate);
    private readonly int _silenceSamples = Math.Max(1, (int)(settings.SilenceDuration.TotalSeconds * sampleRate));
    private readonly float _level = settings.Level;
    private readonly List<float> _prefix = [];
    private int _silence;

    /// <summary>Whether a turn is open.</summary>
    public bool InTurn { get; private set; }

    /// <summary>Forgets the open turn and the kept prefix (the client cleared its buffer).</summary>
    public void Reset()
    {
        InTurn = false;
        _silence = 0;
        _prefix.Clear();
    }

    /// <summary>
    /// Takes the next audio, whose first sample is the stream's sample <paramref name="position"/>, and calls back in order: <paramref name="started"/> with the start
    /// (sample position, including the prefix padding) when a turn opens, <paramref name="audio"/> with the samples that belong to the open turn (the prefix first), and
    /// <paramref name="stopped"/> with the end position when a turn closes.
    /// </summary>
    public async Task Push(ReadOnlyMemory<float> samples, long position, Func<long, Task> started, Func<ReadOnlyMemory<float>, Task> audio, Func<long, Task> stopped)
    {
        int turnFrom = 0;
        for (int offset = 0; offset < samples.Length; offset += _frame)
        {
            int length = Math.Min(_frame, samples.Length - offset);
            var frame = samples.Slice(offset, length);
            bool speech = Rms(frame.Span) >= _level;
            if (!InTurn)
            {
                if (!speech)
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

            _silence = speech ? 0 : _silence + length;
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
