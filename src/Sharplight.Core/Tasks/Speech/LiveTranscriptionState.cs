using System.Text;

namespace Sharplight.Speech;

/// <summary>
/// The bookkeeping of a re-decoded live transcription (<see cref="LiveTranscription"/>): the pending audio (everything after the last cut), the hypotheses of
/// the last passes and where the confirmed text ends. Each pass's transcription of the pending audio goes through <see cref="Accept"/>, which confirms the words
/// the last <see cref="LiveTranscriptionOptions.AgreementPasses"/> hypotheses agree on (compared without case and punctuation) and cuts the pending audio at the
/// end of fully confirmed segments (or confirmed words, where the recognizer gives word times) once it grows long, so passes stay short.
/// <para>
/// Pending audio still holds confirmed speech until it is cut, and a pass may hear that speech with another word count than the pass that confirmed it ("don't"
/// vs "do not", a split or merged token). So a hypothesis is aligned with the confirmed text by time, not by word index: its words centred at or before the end of
/// the last confirmed word count as confirmed, and a few words just after it that repeat the tail of the confirmed text are dropped too (as whisper_streaming
/// does). Agreement, partials and cuts only look at the unconfirmed rest.
/// </para>
/// </summary>
internal sealed class LiveTranscriptionState
{
    // Pending audio is only cut once it is this share of MaxPendingAudio long: more context gives the model better hypotheses.
    private const double TrimShare = 0.5;

    // Longest repeat of the confirmed tail that is dropped (whisper_streaming's n-gram limit).
    private const int MaxOverlapWords = 5;

    // Aligning a hypothesis with the confirmed text: how many confirmed words it looks for, and how far (in words) from the time boundary.
    private const int MaxTailMatch = 3;
    private const int MaxShift = 2;

    // Audio without any recognized word is dropped beyond this much, keeping the newest seconds in case a word is starting.
    private static readonly TimeSpan s_silenceKeep = TimeSpan.FromSeconds(2);
    private static readonly TimeSpan s_silenceLimit = TimeSpan.FromSeconds(5);

    // Words this close to the end of the pending audio are not confirmed before the stream ends: the next pass may still change or extend them.
    private static readonly TimeSpan s_tailGuard = TimeSpan.FromSeconds(1);

    // Words of an unconfirmed tail that repeat the tail of the confirmed text are dropped if they start this close after the confirmed end.
    private static readonly TimeSpan s_overlapWindow = TimeSpan.FromSeconds(1);

    // How far from the time boundary a hypothesis may repeat several confirmed words to be aligned there (times estimated from text length drift this much).
    private static readonly TimeSpan s_alignWindow = TimeSpan.FromSeconds(3);

    private readonly LiveTranscriptionOptions _options;
    private readonly int _sampleRate;
    private readonly List<float> _pending = [];

    // The words of the last passes, stream-absolute times (aligned with the confirmed text again whenever they are compared).
    private readonly List<List<WordTiming>> _previous = [];
    private readonly List<string> _confirmedKeys = [];
    private readonly StringBuilder _confirmedText = new();
    private long _pendingStart;

    // Stream-absolute end of the last confirmed word (null: nothing confirmed yet).
    private TimeSpan? _confirmedEnd;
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
    public List<SpeechRecognitionUpdate> Accept(SpeechRecognitionResult hypothesis, int pendingSamples, bool last)
    {
        ArgumentNullException.ThrowIfNull(hypothesis);
        Language ??= hypothesis.Language;
        var words = Words(hypothesis, out var segmentEnds, out bool timed);
        var updates = new List<SpeechRecognitionUpdate>();
        var duration = Time(pendingSamples);
        int confirmed = Align(words);

        // Confirm the words all of the last passes agree on, comparing only what follows the confirmed text in each.
        int agreed = words.Count - confirmed;
        if (!last)
        {
            int needed = Math.Max(1, _options.AgreementPasses) - 1;
            if (_previous.Count < needed)
            {
                agreed = 0;
            }

            foreach (var earlier in _previous.TakeLast(needed))
            {
                agreed = Math.Min(agreed, CommonPrefix(earlier, Align(earlier), words, confirmed));
            }

            // Words at the very end of the audio have no right context yet: passes often agree on a misheard word there.
            while (agreed > 0 && Relative(words[confirmed + agreed - 1].End) > duration - s_tailGuard)
            {
                agreed--;
            }
        }

        confirmed = Confirm(words, confirmed, confirmed + agreed, hypothesis.Language, updates);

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
                (cutWords, cut) = ConfirmedBoundary(words, confirmed, segmentEnds, timed, duration);
                if (cutWords == 0 && duration > _options.MaxPendingAudio)
                {
                    // Too long without a confirmed boundary: confirm all but the last segment (or the words that end well before the end), as they stand.
                    (cutWords, cut) = ForcedBoundary(words, segmentEnds, timed, duration);
                    confirmed = Confirm(words, confirmed, cutWords, hypothesis.Language, updates);
                }
            }

            if (Cut(cut, pendingSamples) && cutWords >= confirmed)
            {
                // Nothing confirmed is left in the pending audio: later passes are aligned at the cut (estimated word times may reach past it).
                _confirmedEnd = Time(_pendingStart);
                _confirmedKeys.Clear();
            }

            if (cutWords > 0)
            {
                words.RemoveRange(0, cutWords);
                confirmed = Math.Max(0, confirmed - cutWords);
            }
        }

        _lastWords = words;
        _lastLanguage = hypothesis.Language;
        _previous.Add(words);
        if (_previous.Count > Math.Max(1, _options.AgreementPasses))
        {
            _previous.RemoveAt(0);
        }

        if (_options.PartialResults)
        {
            var rest = last ? [] : words.Skip(confirmed).ToList();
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
        Confirm(_lastWords, Align(_lastWords), _lastWords.Count, _lastLanguage, updates);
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

    // How many leading words of a hypothesis (stream-absolute times) are confirmed text already. By time, the words centred at or before the confirmed end; that
    // boundary is then moved to where the hypothesis ends with the tail of the confirmed text, longest match and nearest position first, if that is near
    // (Near) — times estimated from text length drift when a pass hears a word differently. Without such a match, words right after the
    // time boundary that repeat the confirmed tail are skipped as well (a boundary word heard as two).
    private int Align(List<WordTiming> words)
    {
        if (_confirmedEnd is not { } end)
        {
            return 0;
        }

        int count = 0;
        while (count < words.Count && Center(words[count]) <= end)
        {
            count++;
        }

        for (int n = Math.Min(MaxTailMatch, _confirmedKeys.Count); n > 0; n--)
        {
            for (int shift = 0; shift <= words.Count; shift++)
            {
                foreach (int at in shift == 0 ? [count] : (int[])[count - shift, count + shift])
                {
                    if (at >= n && at <= words.Count && Near(words, at, shift, n, end) && EndsWithConfirmedTail(words, at, n, similar: true))
                    {
                        return at;
                    }
                }
            }
        }

        for (int n = Math.Min(MaxOverlapWords, Math.Min(_confirmedKeys.Count, words.Count - count)); n > 0; n--)
        {
            if (words[count + n - 1].Start <= end + s_overlapWindow && EndsWithConfirmedTail(words, count + n, n, similar: false))
            {
                return count + n;
            }
        }

        return count;
    }

    // Whether a tail match ending before word `at` is close enough to the time boundary (`shift` words away) to be trusted: a match of several words within
    // MaxShift words or the align window, a single word within MaxShift words and the overlap window.
    private static bool Near(List<WordTiming> words, int at, int shift, int n, TimeSpan end)
    {
        var distance = (Center(words[at - 1]) - end).Duration();
        return n > 1 ? shift <= MaxShift || distance <= s_alignWindow : shift <= MaxShift && distance <= s_overlapWindow;
    }

    // Whether words [at - n, at) are the last n confirmed words (or, if `similar`, forms of them: a pass may hear "asked" where an earlier one confirmed "ask").
    private bool EndsWithConfirmedTail(List<WordTiming> words, int at, int n, bool similar)
    {
        for (int i = 0; i < n; i++)
        {
            string key = Key(words[at - n + i].Text);
            string confirmed = _confirmedKeys[_confirmedKeys.Count - n + i];
            if (key != confirmed && !(similar && Similar(key, confirmed)))
            {
                return false;
            }
        }

        return true;
    }

    // Two forms of a word: they share a stem of at least three characters that misses at most one character of the shorter.
    private static bool Similar(string a, string b)
    {
        int prefix = 0;
        while (prefix < a.Length && prefix < b.Length && a[prefix] == b[prefix])
        {
            prefix++;
        }

        return prefix >= Math.Max(3, Math.Min(a.Length, b.Length) - 1);
    }

    // Confirms words [from, upTo) of the hypothesis; returns the new count of its confirmed words.
    private int Confirm(List<WordTiming> words, int from, int upTo, string? language, List<SpeechRecognitionUpdate> updates)
    {
        upTo = Math.Min(upTo, words.Count);
        if (upTo <= from)
        {
            return from;
        }

        var confirmed = words.GetRange(from, upTo - from);
        _confirmedEnd = _confirmedEnd is { } end && end > confirmed[^1].End ? end : confirmed[^1].End;
        _confirmedKeys.AddRange(confirmed.Select(w => Key(w.Text)));
        if (_confirmedKeys.Count > MaxOverlapWords)
        {
            _confirmedKeys.RemoveRange(0, _confirmedKeys.Count - MaxOverlapWords);
        }

        string text = Join(confirmed, !_anyFinal);
        if (text.Length == 0)
        {
            return upTo;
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
        return upTo;
    }

    // The last cut point at or before which every word is confirmed (the first `confirmed` words): the end of a fully confirmed segment that is followed by more
    // audio, or with word times the gap after the last confirmed word. Returns the words before it and its time (pending-relative).
    private (int Words, TimeSpan Time) ConfirmedBoundary(List<WordTiming> words, int confirmed, List<(int Words, TimeSpan End)> segmentEnds, bool timed, TimeSpan duration)
    {
        if (confirmed == 0)
        {
            return (0, TimeSpan.Zero);
        }

        if (timed && confirmed < words.Count)
        {
            return (confirmed, Relative(Midpoint(words[confirmed - 1].End, words[confirmed].Start)));
        }

        for (int s = segmentEnds.Count - 1; s >= 0; s--)
        {
            var (count, end) = segmentEnds[s];
            if (count <= confirmed && count > 0 && Relative(end) < duration - s_tailGuard)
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

    // Drops the pending audio before the cut; returns whether any was dropped.
    private bool Cut(TimeSpan cut, int pendingSamples)
    {
        int samples = Math.Clamp((int)Math.Round(cut.TotalSeconds * _sampleRate), 0, pendingSamples);
        _pending.RemoveRange(0, samples);
        _pendingStart += samples;
        return samples > 0;
    }

    // The words of a transcription with stream-absolute times; segments without word times spread their time over their words by length.
    private List<WordTiming> Words(SpeechRecognitionResult hypothesis, out List<(int Words, TimeSpan End)> segmentEnds, out bool timed)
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

    private static TimeSpan Center(WordTiming word) => word.Start + ((word.End - word.Start) / 2);

    // The common prefix of a[aFrom..] and b[bFrom..], compared by key.
    private static int CommonPrefix(List<WordTiming> a, int aFrom, List<WordTiming> b, int bFrom)
    {
        int n = 0;
        while (aFrom + n < a.Count && bFrom + n < b.Count && Key(a[aFrom + n].Text) == Key(b[bFrom + n].Text))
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
