using System.Text;

namespace Sharplight.Speech;

/// <summary>
/// The bookkeeping of a re-decoded live transcription (<see cref="LiveTranscription"/>): the pending audio (everything after the last cut), the hypotheses of
/// the last passes and how many of their leading words are confirmed. Each pass's transcription of the pending audio goes through <see cref="Accept"/>, which
/// confirms the words the last <see cref="LiveTranscriptionOptions.AgreementPasses"/> hypotheses agree on (compared without case and punctuation) and cuts the
/// pending audio at the end of fully confirmed segments (or confirmed words, where the recognizer gives word times) once it grows long, so passes stay short.
/// </summary>
internal sealed class LiveTranscriptionState
{
    // Pending audio is only cut once it is this share of MaxPendingAudio long: more context gives the model better hypotheses.
    private const double TrimShare = 0.5;

    // Audio without any recognized word is dropped beyond this much, keeping the newest seconds in case a word is starting.
    private static readonly TimeSpan s_silenceKeep = TimeSpan.FromSeconds(2);
    private static readonly TimeSpan s_silenceLimit = TimeSpan.FromSeconds(5);

    // Words this close to the end of the pending audio are not confirmed before the stream ends: the next pass may still change or extend them.
    private static readonly TimeSpan s_tailGuard = TimeSpan.FromSeconds(1);

    private readonly LiveTranscriptionOptions _options;
    private readonly int _sampleRate;
    private readonly List<float> _pending = [];
    private readonly List<List<string>> _previous = [];
    private readonly StringBuilder _confirmedText = new();
    private long _pendingStart;
    private int _confirmed;
    private bool _anyFinal;
    private string _partial = "";
    private List<WordTiming> _lastWords = [];
    private string? _lastLanguage;

    /// <summary>Creates the state of one stream.</summary>
    /// <param name="options">The live settings.</param>
    /// <param name="sampleRate">The sample rate of the audio passed to <see cref="Append"/>.</param>
    public LiveTranscriptionState(LiveTranscriptionOptions options, int sampleRate)
    {
        _options = options;
        _sampleRate = sampleRate;
    }

    /// <summary>Samples received so far.</summary>
    public long Received { get; private set; }

    /// <summary>The confirmed text so far.</summary>
    public string ConfirmedText => _confirmedText.ToString();

    /// <summary>The language the passes detected, once one did.</summary>
    public string? Language { get; private set; }

    /// <summary>The pending audio (to transcribe in the next pass).</summary>
    public float[] Pending => [.. _pending];

    /// <summary>Appends received samples.</summary>
    /// <param name="samples">Mono samples at the stream's rate.</param>
    public void Append(ReadOnlySpan<float> samples)
    {
        _pending.AddRange(samples);
        Received += samples.Length;
    }

    /// <summary>Takes a pass's transcription of <see cref="Pending"/> and returns the updates it gives.</summary>
    /// <param name="hypothesis">The transcription of the pending audio as it was when the pass started (<paramref name="pendingSamples"/> samples).</param>
    /// <param name="pendingSamples">How many pending samples the pass transcribed.</param>
    /// <param name="last">Whether the stream has ended: everything is confirmed.</param>
    public List<SpeechRecognitionUpdate> Accept(Transcription hypothesis, int pendingSamples, bool last)
    {
        ArgumentNullException.ThrowIfNull(hypothesis);
        Language ??= hypothesis.Language;
        var words = Words(hypothesis, out var segmentEnds, out bool timed);
        var keys = words.Select(w => Key(w.Text)).ToList();
        var updates = new List<SpeechRecognitionUpdate>();
        var duration = Time(pendingSamples);

        // Confirm the words all of the last passes agree on.
        int agreed = keys.Count;
        if (!last)
        {
            int needed = Math.Max(1, _options.AgreementPasses) - 1;
            if (_previous.Count < needed)
            {
                agreed = 0;
            }

            foreach (var earlier in _previous.TakeLast(needed))
            {
                agreed = Math.Min(agreed, CommonPrefix(earlier, keys));
            }

            // Words at the very end of the audio have no right context yet: passes often agree on a misheard word there.
            while (agreed > 0 && Relative(words[agreed - 1].End) > duration - s_tailGuard)
            {
                agreed--;
            }
        }

        Confirm(words, Math.Max(_confirmed, agreed), hypothesis.Language, updates);

        // Cut the pending audio where confirmed text ends, once it is long.
        if (!last)
        {
            int cutWords = 0;
            var cut = TimeSpan.Zero;
            if (words.Count == 0)
            {
                if (duration > s_silenceLimit)
                {
                    cut = duration - s_silenceKeep;
                }
            }
            else if (duration > _options.MaxPendingAudio * TrimShare)
            {
                (cutWords, cut) = ConfirmedBoundary(words, segmentEnds, timed, duration);
                if (cutWords == 0 && duration > _options.MaxPendingAudio)
                {
                    // Too long without a confirmed boundary: confirm all but the last segment (or the words that end well before the end), as they stand.
                    (cutWords, cut) = ForcedBoundary(words, segmentEnds, timed, duration);
                    Confirm(words, Math.Max(_confirmed, cutWords), hypothesis.Language, updates);
                }
            }

            Cut(cut, cutWords, pendingSamples);
            if (cutWords > 0)
            {
                words.RemoveRange(0, cutWords);
                keys.RemoveRange(0, cutWords);
            }
        }

        _lastWords = words;
        _lastLanguage = hypothesis.Language;
        _previous.Add(keys);
        if (_previous.Count > Math.Max(1, _options.AgreementPasses))
        {
            _previous.RemoveAt(0);
        }

        if (_options.PartialResults)
        {
            var rest = last ? [] : words.Skip(_confirmed).ToList();
            string text = Join(rest, !_anyFinal);
            if (text != _partial || updates.Count > 0)
            {
                _partial = text;
                updates.Add(new SpeechRecognitionUpdate
                {
                    Kind = SpeechRecognitionUpdateKind.Partial,
                    Text = text,
                    Start = rest.Count > 0 ? rest[0].Start : Time(_pendingStart + pendingSamples),
                    End = rest.Count > 0 ? rest[^1].End : Time(_pendingStart + pendingSamples),
                    Words = rest,
                    Language = hypothesis.Language ?? Language,
                    Received = Time(Received),
                });
            }
        }

        return updates;
    }

    /// <summary>Ends the stream without another pass (no audio came after the last one): confirms the rest of the last hypothesis as it stands.</summary>
    public List<SpeechRecognitionUpdate> Finish()
    {
        var updates = new List<SpeechRecognitionUpdate>();
        Confirm(_lastWords, _lastWords.Count, _lastLanguage, updates);
        if (_options.PartialResults && (_partial.Length > 0 || updates.Count > 0))
        {
            _partial = "";
            var end = Time(Received);
            updates.Add(new SpeechRecognitionUpdate
            {
                Kind = SpeechRecognitionUpdateKind.Partial,
                Text = "",
                Start = end,
                End = end,
                Language = _lastLanguage ?? Language,
                Received = end,
            });
        }

        return updates;
    }

    // Confirms words [_confirmed, upTo) of the hypothesis.
    private void Confirm(List<WordTiming> words, int upTo, string? language, List<SpeechRecognitionUpdate> updates)
    {
        upTo = Math.Min(upTo, words.Count);
        if (upTo <= _confirmed)
        {
            return;
        }

        var confirmed = words.GetRange(_confirmed, upTo - _confirmed);
        _confirmed = upTo;
        string text = Join(confirmed, !_anyFinal);
        if (text.Length == 0)
        {
            return;
        }

        _anyFinal = true;
        _confirmedText.Append(text);
        updates.Add(new SpeechRecognitionUpdate
        {
            Kind = SpeechRecognitionUpdateKind.Final,
            Text = text,
            Start = confirmed[0].Start,
            End = confirmed[^1].End,
            Words = confirmed,
            Language = language ?? Language,
            Received = Time(Received),
        });
    }

    // The last cut point at or before which every word is confirmed: the end of a fully confirmed segment that is followed by more audio, or with word times the
    // gap after the last confirmed word. Returns the words before it and its time (pending-relative).
    private (int Words, TimeSpan Time) ConfirmedBoundary(List<WordTiming> words, List<(int Words, TimeSpan End)> segmentEnds, bool timed, TimeSpan duration)
    {
        if (_confirmed == 0)
        {
            return (0, TimeSpan.Zero);
        }

        if (timed && _confirmed < words.Count)
        {
            return (_confirmed, Relative(Midpoint(words[_confirmed - 1].End, words[_confirmed].Start)));
        }

        for (int s = segmentEnds.Count - 1; s >= 0; s--)
        {
            var (count, end) = segmentEnds[s];
            if (count <= _confirmed && count > 0 && Relative(end) < duration - s_tailGuard)
            {
                return (count, Relative(end));
            }
        }

        return (0, TimeSpan.Zero);
    }

    private (int Words, TimeSpan Time) ForcedBoundary(List<WordTiming> words, List<(int Words, TimeSpan End)> segmentEnds, bool timed, TimeSpan duration)
    {
        if (segmentEnds.Count >= 2 && segmentEnds[^2].Words > 0)
        {
            return (segmentEnds[^2].Words, Relative(segmentEnds[^2].End));
        }

        if (timed)
        {
            int count = 0;
            while (count < words.Count && Relative(words[count].End) < duration - s_tailGuard)
            {
                count++;
            }

            if (count > 0)
            {
                return (count, Relative(count < words.Count ? Midpoint(words[count - 1].End, words[count].Start) : words[count - 1].End));
            }
        }

        // One segment without word times: everything, as it stands (a word across the end may be cut).
        return (words.Count, duration);
    }

    private void Cut(TimeSpan cut, int cutWords, int pendingSamples)
    {
        int samples = Math.Clamp((int)Math.Round(cut.TotalSeconds * _sampleRate), 0, pendingSamples);
        if (samples == 0 && cutWords == 0)
        {
            return;
        }

        _pending.RemoveRange(0, samples);
        _pendingStart += samples;
        _confirmed -= cutWords;
        foreach (var earlier in _previous)
        {
            earlier.RemoveRange(0, Math.Min(cutWords, earlier.Count));
        }
    }

    // The words of a transcription with stream-absolute times; segments without word times spread their time over their words by length.
    private List<WordTiming> Words(Transcription hypothesis, out List<(int Words, TimeSpan End)> segmentEnds, out bool timed)
    {
        var offset = Time(_pendingStart);
        var words = new List<WordTiming>();
        segmentEnds = [];
        timed = hypothesis.Segments.Count > 0;
        foreach (var segment in hypothesis.Segments)
        {
            if (segment.Words.Count > 0)
            {
                words.AddRange(segment.Words.Where(w => w.Text.Trim().Length > 0).Select(w => w with { Start = w.Start + offset, End = w.End + offset }));
            }
            else
            {
                timed = false;
                var pieces = segment.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
                double total = pieces.Sum(p => p.Length + 1.0);
                double at = 0;
                var span = segment.End - segment.Start;
                foreach (string piece in pieces)
                {
                    var start = segment.Start + (span * (at / total));
                    at += piece.Length + 1;
                    words.Add(new WordTiming(" " + piece, start + offset, segment.Start + (span * (at / total)) + offset));
                }
            }

            segmentEnds.Add((words.Count, segment.End + offset));
        }

        return words;
    }

    private TimeSpan Relative(TimeSpan absolute) => absolute - Time(_pendingStart);

    private TimeSpan Time(long samples) => TimeSpan.FromTicks(samples * TimeSpan.TicksPerSecond / _sampleRate);

    private static TimeSpan Midpoint(TimeSpan a, TimeSpan b) => b > a ? a + ((b - a) / 2) : a;

    private static string Join(List<WordTiming> words, bool first)
    {
        string text = string.Concat(words.Select(w => w.Text));
        return first ? text.TrimStart() : text;
    }

    private static int CommonPrefix(List<string> a, List<string> b)
    {
        int n = 0;
        while (n < a.Count && n < b.Count && a[n] == b[n])
        {
            n++;
        }

        return n;
    }

    // A word as passes compare it: lower case, letters and digits only (passes often differ in punctuation and capitals of an unchanged word).
    private static string Key(string word)
    {
        var key = new StringBuilder(word.Length);
        foreach (char c in word)
        {
            if (char.IsLetterOrDigit(c))
            {
                key.Append(char.ToLowerInvariant(c));
            }
        }

        return key.Length > 0 ? key.ToString() : word.Trim();
    }
}
