namespace Sharplight.Speech;

/// <summary>
/// Long pauses of a recording shortened before a timestamp-token recognizer (Whisper) decodes it, and the decoded times moved back to the recording
/// (#2871). In a window with a long pause (a dictation's thinking pause) Whisper often hallucinates through the silence — a phrase repeated, or one
/// word per second stepping through it — and the timestamps it walks through the pause swallow the passage on the other side: whole passages of a
/// single ≤ 30 s clip went missing, before or after the pause, in Sharplight and transcribe.cpp alike. Each quiet stretch of at least
/// <see cref="MinPause"/> keeps <see cref="KeptEdge"/> at both ends (the rest is cut), as faster-whisper's VAD filter joins speech chunks. Quiet is
/// <see cref="WaveformChunking.LoudSeconds(ReadOnlySpan{float}, int, int, int, int)"/>' rule per 0.1 s window: below -50 dBFS or less than 12 dB above the recording's quietest window.
/// </summary>
internal sealed class SilenceCompaction
{
    /// <summary>The shortest quiet stretch that is shortened.</summary>
    public static readonly TimeSpan MinPause = TimeSpan.FromSeconds(2);

    /// <summary>The quiet audio kept at each end of a shortened stretch (a shortened pause lasts twice this).</summary>
    public static readonly TimeSpan KeptEdge = TimeSpan.FromSeconds(0.5);

    private readonly (int Start, int End)[] _kept;
    private readonly int[] _offsets;
    private readonly int _sampleRate;

    private SilenceCompaction((int Start, int End)[] kept, int sampleRate)
    {
        _kept = kept;
        _sampleRate = sampleRate;
        _offsets = new int[kept.Length];
        int offset = 0;
        for (int i = 0; i < kept.Length; i++)
        {
            _offsets[i] = offset;
            offset += kept[i].End - kept[i].Start;
        }

        Length = offset;
    }

    /// <summary>The kept sample ranges of the recording, in order.</summary>
    public IReadOnlyList<(int Start, int End)> Kept => _kept;

    /// <summary>The samples of the shortened recording.</summary>
    public int Length { get; }

    /// <summary>The shortening of <paramref name="samples"/>, or null when it has no quiet stretch of <see cref="MinPause"/>.</summary>
    /// <param name="samples">The mono recording.</param>
    /// <param name="sampleRate">Its sample rate.</param>
    public static SilenceCompaction? Find(ReadOnlySpan<float> samples, int sampleRate)
    {
        int window = Math.Max(1, sampleRate / 10);
        int windows = samples.Length / window;
        int minWindows = (int)Math.Ceiling(MinPause.TotalSeconds * sampleRate / window);
        if (windows < minWindows)
        {
            return null;
        }

        var levels = new double[windows];
        double floor = double.PositiveInfinity;
        for (int w = 0; w < windows; w++)
        {
            double sum = 0;
            foreach (float sample in samples.Slice(w * window, window))
            {
                sum += (double)sample * sample;
            }

            levels[w] = Math.Sqrt(sum / window);
            floor = Math.Min(floor, levels[w]);
        }

        double threshold = Math.Max(WaveformChunking.LoudLevel, 4 * floor);
        int edge = (int)Math.Round(KeptEdge.TotalSeconds * sampleRate);
        var kept = new List<(int Start, int End)>();
        int keptStart = 0;
        for (int w = 0; w < windows;)
        {
            if (levels[w] >= threshold)
            {
                w++;
                continue;
            }

            int run = w;
            while (run < windows && levels[run] < threshold)
            {
                run++;
            }

            // The last partial window counts with the run when the run reaches it, so a trailing pause is shortened up to the end.
            int quietStart = w * window;
            int quietEnd = run == windows ? samples.Length : run * window;
            if (run - w >= minWindows && quietEnd - quietStart > 2 * edge)
            {
                kept.Add((keptStart, quietStart + edge));
                keptStart = quietEnd - edge;
            }

            w = run;
        }

        if (kept.Count == 0)
        {
            return null;
        }

        kept.Add((keptStart, samples.Length));
        return new SilenceCompaction([.. kept], sampleRate);
    }

    /// <summary>Writes the kept samples of <paramref name="samples"/> (<see cref="Length"/> of them) into <paramref name="destination"/>.</summary>
    /// <param name="samples">The recording <see cref="Find"/> looked at.</param>
    /// <param name="destination">Receives the shortened recording.</param>
    public void Compact(ReadOnlySpan<float> samples, Span<float> destination)
    {
        for (int i = 0; i < _kept.Length; i++)
        {
            var (start, end) = _kept[i];
            samples[start..end].CopyTo(destination[_offsets[i]..]);
        }
    }

    /// <summary>
    /// The recording's time of <paramref name="time"/> in the shortened recording. A time at the join of two kept ranges is the later range's start
    /// for a start (<paramref name="isEnd"/> false) and the earlier range's end for an end, so no segment spans a cut it does not overlap.
    /// </summary>
    /// <param name="time">A time in the shortened recording.</param>
    /// <param name="isEnd">Whether the time ends a segment or word.</param>
    public TimeSpan ToRecording(TimeSpan time, bool isEnd)
    {
        double position = time.TotalSeconds * _sampleRate;
        int piece = _kept.Length - 1;
        for (int i = 0; i < _kept.Length; i++)
        {
            double pieceEnd = _offsets[i] + (_kept[i].End - _kept[i].Start);
            if (isEnd ? position <= pieceEnd : position < pieceEnd)
            {
                piece = i;
                break;
            }
        }

        double mapped = _kept[piece].Start + Math.Max(0, position - _offsets[piece]);
        return TimeSpan.FromSeconds(mapped / _sampleRate);
    }

    /// <summary>The segment with its times (and its words' times) moved back to the recording.</summary>
    /// <param name="segment">A segment of the shortened recording.</param>
    public TranscriptionSegment ToRecording(TranscriptionSegment segment) => segment with
    {
        Start = ToRecording(segment.Start, isEnd: false),
        End = ToRecording(segment.End, isEnd: true),
        Words = [.. segment.Words.Select(w => w with { Start = ToRecording(w.Start, isEnd: false), End = ToRecording(w.End, isEnd: true) })],
    };
}
