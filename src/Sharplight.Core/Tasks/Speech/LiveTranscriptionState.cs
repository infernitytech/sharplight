using System.Text;

namespace Sharplight.Speech;

/// <summary>
/// The bookkeeping of a re-decoded live transcription (<see cref="LiveTranscription"/>): the pending audio (everything after the last cut), the hypotheses of
/// the last passes and where the confirmed text ends. Each pass's transcription of the pending audio goes through <see cref="Accept"/>, which confirms the words
/// the last <see cref="LiveTranscriptionOptions.AgreementPasses"/> hypotheses agree on (compared without case and punctuation) and cuts the pending audio once it
/// grows long, so passes stay short: before the end of the confirmed text, at a quiet point that leaves a few seconds of confirmed speech as context, so the next
/// pass never starts after the confirmed end or mid-speech (#1460: Parakeet drops the first words of such a window or hears nothing in it).
/// <para>
/// Pending audio holds confirmed speech (until it is cut, and as context after it), and a pass may hear that speech with another word count than the pass that confirmed it ("don't"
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

    // A stretch of audio is silent when it stays below this share of the words' RMS (EnergyWindow stretches).
    private const double SilenceShare = 0.25;

    // The RMS windows of cut search and silence checks.
    private static readonly TimeSpan s_energyWindow = TimeSpan.FromSeconds(0.1);

    // Confirmed speech a pass keeps before the confirmed end after a cut (as context, so it does not start mid-speech).
    private static readonly TimeSpan s_contextMin = TimeSpan.FromSeconds(2);
    private static readonly TimeSpan s_contextMax = TimeSpan.FromSeconds(5);

    // Words this close to the end of the pending audio are not confirmed before the stream ends: the next pass may still change or extend them.
    private static readonly TimeSpan s_tailGuard = TimeSpan.FromSeconds(1);

    // Words of an unconfirmed tail that repeat the tail of the confirmed text are dropped if they start this close after the confirmed end.
    private static readonly TimeSpan s_overlapWindow = TimeSpan.FromSeconds(1);

    // How far from the time boundary a hypothesis may repeat several confirmed words to be aligned there (times estimated from text length drift this much).
    private static readonly TimeSpan s_alignWindow = TimeSpan.FromSeconds(3);

    private readonly LiveTranscriptionOptions _options;
    private readonly int _sampleRate;

    // The pending audio: _pendingCount samples from _pendingOffset in a sliding buffer (#1547). Cuts move the offset, appends compact or grow
    // the buffer only when its tail is full, so a pass reads the pending audio in place (PendingMemory) instead of a copy.
    private float[] _pending = [];
    private int _pendingOffset;
    private int _pendingCount;

    // The words of the last passes, stream-absolute times (aligned with the confirmed text again whenever they are compared).
    private readonly List<List<WordTiming>> _previous = [];
    private readonly List<string> _confirmedKeys = [];
    private readonly StringBuilder _confirmedText = new();
    private long _pendingStart;

    // Stream-absolute end of the last confirmed word (null: nothing confirmed yet).
    private TimeSpan? _confirmedEnd;

    // The RMS of the audio of the last pass that heard words (0: none yet).
    private double _speechLevel;

    // Whether the last pass heard no word after the confirmed text.
    private bool _quietBefore;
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

    /// <summary>The pending audio (to transcribe in the next pass): a view valid until the next <see cref="Append"/> or <see cref="Accept"/>.</summary>
    public ReadOnlySpan<float> PendingSamples => PendingMemory.Span;

    /// <summary><see cref="PendingSamples"/> as memory (a pass's zero-copy audio), valid until the next <see cref="Append"/> or <see cref="Accept"/>.</summary>
    public ReadOnlyMemory<float> PendingMemory => _pending.AsMemory(_pendingOffset, _pendingCount);

    /// <summary>The number of pending samples (<see cref="PendingSamples"/>).</summary>
    public int PendingCount => _pendingCount;

    /// <summary>Appends received samples.</summary>
    /// <param name="samples">Mono samples at the stream's rate.</param>
    public void Append(ReadOnlySpan<float> samples)
    {
        int end = _pendingOffset + _pendingCount;
        if (end + samples.Length > _pending.Length)
        {
            int needed = _pendingCount + samples.Length;
            if (needed <= _pending.Length - (_pending.Length / 4))
            {
                // Room enough after moving the pending samples to the front (cuts freed the head).
                _pending.AsSpan(_pendingOffset, _pendingCount).CopyTo(_pending);
            }
            else
            {
                var grown = new float[Math.Max(needed, _pending.Length * 2)];
                _pending.AsSpan(_pendingOffset, _pendingCount).CopyTo(grown);
                _pending = grown;
            }

            _pendingOffset = 0;
            end = _pendingCount;
        }

        samples.CopyTo(_pending.AsSpan(end));
        _pendingCount += samples.Length;
        Received += samples.Length;
    }

    /// <summary>Takes a pass's transcription of <see cref="PendingSamples"/> and returns the updates it gives.</summary>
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

        if (last && words.Count == 0 && _lastWords.Count > 0)
        {
            // The last pass heard nothing at all where the one before heard words: a failed pass (models may come back empty on a short window), not
            // silence — the earlier hypothesis stands.
            Finish(updates);
        }

        confirmed = Confirm(words, confirmed, confirmed + agreed, hypothesis.Language, updates);

        // Cut the pending audio before the confirmed text ends, once it is long: the next pass keeps some confirmed speech as context (a pass that starts
        // mid-speech may drop or mishear its first words, #1460) and alignment drops the repeated words.
        if (!last)
        {
            int cutWords = 0;
            var cut = TimeSpan.Zero;
            NoteSpeechLevel(words, pendingSamples);
            bool quiet = confirmed == words.Count;
            var heard = words.Count > 0 ? Relative(words[^1].End) : TimeSpan.Zero;
            if (quiet && duration - heard > s_silenceLimit
                && ((_quietBefore && Silent(heard, duration - s_silenceKeep, pendingSamples)) || duration > _options.MaxPendingAudio))
            {
                // A long stretch after the last word that two passes in a row heard nothing in and that is quiet (or the pending audio is too long): drop it
                // as silence, keeping the newest seconds in case a word is starting. Neither an empty pass nor the hypotheses alone are proof: a model may skip
                // speech in one pass and hear it in the next, so audio as loud as the words is kept.
                (cutWords, cut) = (words.Count, duration - s_silenceKeep);
            }
            else if (duration > _options.MaxPendingAudio * TrimShare)
            {
                (cutWords, cut) = ContextBoundary(words, confirmed, pendingSamples);
                if (cutWords == 0 && duration > _options.MaxPendingAudio)
                {
                    // Too long without a confirmed boundary: confirm all but the last segment (or the words that end well before the end), as they stand.
                    var forced = ForcedBoundary(words, segmentEnds, timed, duration);
                    confirmed = Confirm(words, confirmed, forced.Words, hypothesis.Language, updates);
                    (cutWords, cut) = ContextBoundary(words, confirmed, pendingSamples);
                    if (cutWords == 0)
                    {
                        (cutWords, cut) = forced;
                    }
                }
            }

            _quietBefore = quiet;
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
            var rest = last ? [] : Continuation(words.Skip(confirmed).ToList(), confirmed);
            string text = Join(rest);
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
        Finish(updates);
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

    // Confirms the rest of the last hypothesis as it stands.
    private void Finish(List<SpeechRecognitionUpdate> updates) => Confirm(_lastWords, Align(_lastWords), _lastWords.Count, _lastLanguage, updates);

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

        var confirmed = Continuation(words.GetRange(from, upTo - from), from);
        _confirmedEnd = _confirmedEnd is { } end && end > confirmed[^1].End ? end : confirmed[^1].End;
        _confirmedKeys.AddRange(confirmed.Select(w => Key(w.Text)));
        if (_confirmedKeys.Count > MaxOverlapWords)
        {
            _confirmedKeys.RemoveRange(0, _confirmedKeys.Count - MaxOverlapWords);
        }

        string text = Join(confirmed);
        if (text.Length == 0)
        {
            return upTo;
        }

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

    // Where to cut the pending audio so that the next pass still hears the end of the confirmed text (the first `confirmed` words): at the quietest point
    // (lowest RMS over EnergyWindow, a pause if there is one) of the stretch that leaves ContextMin-ContextMax of confirmed audio after it. Word gaps don't
    // show pauses (transducers give contiguous word times, segment-only times are estimated), the audio does; a pass that starts mid-speech may drop its
    // first words or come back empty (#1460). Returns the words before the cut (centred before it, all confirmed) and its time (pending-relative), or no cut.
    private (int Words, TimeSpan Time) ContextBoundary(List<WordTiming> words, int confirmed, int pendingSamples)
    {
        if (confirmed < 2)
        {
            return (0, TimeSpan.Zero);
        }

        var end = Relative(words[confirmed - 1].End);
        int window = Samples(s_energyWindow);
        int from = Math.Max(window, Samples(end - s_contextMax));
        int to = Math.Min(pendingSamples, Samples(end - s_contextMin));
        if (to - from < window)
        {
            return (0, TimeSpan.Zero);
        }

        int quietest = WaveformChunking.QuietestPoint(PendingSamples, from, to, window);
        var cut = Time(Math.Min(quietest + (window / 2), to));
        int count = 0;
        while (count < confirmed && Relative(Center(words[count])) <= cut)
        {
            count++;
        }

        return count > 0 ? (count, cut) : (0, TimeSpan.Zero);
    }

    // Whether pending audio [from, to) holds no speech: none of its EnergyWindow stretches reaches SilenceShare of the level of the speech heard so far (before
    // any word was heard, whatever it holds counts as silence, as the passes heard nothing).
    private bool Silent(TimeSpan from, TimeSpan to, int pendingSamples)
    {
        if (_speechLevel <= 0)
        {
            return true;
        }

        var samples = PendingSamples[..pendingSamples];
        int window = Samples(s_energyWindow);
        int start = Math.Clamp(Samples(from), 0, pendingSamples);
        int stop = Math.Clamp(Samples(to), start, pendingSamples);
        for (int at = start; at + window <= stop; at += window)
        {
            if (Rms(samples.Slice(at, window)) >= _speechLevel * SilenceShare)
            {
                return false;
            }
        }

        return true;
    }

    // Notes the RMS of the audio a pass heard words in (from its first to its last word), the reference for Silent.
    private void NoteSpeechLevel(List<WordTiming> words, int pendingSamples)
    {
        if (words.Count == 0)
        {
            return;
        }

        int start = Math.Clamp(Samples(Relative(words[0].Start)), 0, pendingSamples);
        int end = Math.Clamp(Samples(Relative(words[^1].End)), start, pendingSamples);
        if (end - start >= Samples(s_silenceKeep) / 4)
        {
            _speechLevel = Rms(PendingSamples[start..end]);
        }
    }

    private static double Rms(ReadOnlySpan<float> samples)
    {
        double sum = 0;
        foreach (float sample in samples)
        {
            sum += (double)sample * sample;
        }

        return samples.Length > 0 ? Math.Sqrt(sum / samples.Length) : 0;
    }

    private int Samples(TimeSpan time) => (int)Math.Round(time.TotalSeconds * _sampleRate);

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
        _pendingOffset += samples;
        _pendingCount -= samples;
        if (_pendingCount == 0)
        {
            _pendingOffset = 0;
        }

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

    // The text of words that follow the confirmed text: the recognizer's spacing, with the language's separator where two words (or the confirmed text and the
    // first word) would touch without one — a word without leading space after a cut glued them ("minorBugs", #1460). The first text of the stream has no
    // leading space.
    private string Join(List<WordTiming> words)
    {
        var text = new StringBuilder();
        char previous = _confirmedText.Length > 0 ? _confirmedText[^1] : ' ';
        foreach (var word in words)
        {
            string piece = word.Text;
            if (piece.Length == 0)
            {
                continue;
            }

            if (NeedsSeparator(previous, piece[0]))
            {
                text.Append(' ');
            }

            text.Append(piece);
            previous = piece[^1];
        }

        return _confirmedText.Length == 0 ? text.ToString().TrimStart() : text.ToString();
    }

    // Whether a space goes between two characters that meet at a word boundary: not next to whitespace, not before closing punctuation, and not between
    // characters of scripts written without spaces (Chinese, Japanese, Thai, Lao, Khmer, Myanmar, ...).
    private static bool NeedsSeparator(char before, char after)
        => !char.IsWhiteSpace(before) && !char.IsWhiteSpace(after) && !IsClosingPunctuation(after) && !Unspaced(before) && !Unspaced(after);

    private static bool IsClosingPunctuation(char c)
        => char.GetUnicodeCategory(c) is System.Globalization.UnicodeCategory.ClosePunctuation or System.Globalization.UnicodeCategory.FinalQuotePunctuation
            || (char.GetUnicodeCategory(c) == System.Globalization.UnicodeCategory.OtherPunctuation && c is not '"' and not '\'' and not '#' and not '%' and not '&' and not '*' and not '@' and not '¡' and not '¿');

    private static bool Unspaced(char c)
        => c is (>= '\u0E00' and <= '\u0EFF') // Thai, Lao
            or (>= '\u1000' and <= '\u109F') // Myanmar
            or (>= '\u1780' and <= '\u17FF') // Khmer
            or (>= '\u2E80' and <= '\u9FFF') // CJK radicals, punctuation, kana, ideographs
            or (>= '\uF900' and <= '\uFAFF') // CJK compatibility ideographs
            or (>= '\uFF00' and <= '\uFFEF'); // full-width forms

    // Words that continue the confirmed text: a pass that starts at a cut decodes its first word (index 0 of the pass) without left context and capitalises it
    // as a sentence start ("Measure and improve" after "so that", #1460). Its decoder casing is kept only when the confirmed text ended a sentence; otherwise the
    // first letter is lowered — unless the word is written in capitals throughout ("NASA") or is a one-letter word ("I", "I'm").
    private List<WordTiming> Continuation(List<WordTiming> words, int index)
    {
        if (index != 0 || words.Count == 0 || _confirmedText.Length == 0 || EndsSentence(_confirmedText))
        {
            return words;
        }

        string text = words[0].Text;
        int first = 0;
        while (first < text.Length && !char.IsLetter(text[first]))
        {
            first++;
        }

        int letters = 0;
        bool otherUpper = false;
        for (int i = first; i < text.Length && (char.IsLetterOrDigit(text[i]) || text[i] == '-'); i++)
        {
            letters += char.IsLetterOrDigit(text[i]) ? 1 : 0;
            otherUpper |= i > first && char.IsUpper(text[i]);
        }

        if (first == text.Length || !char.IsUpper(text[first]) || letters < 2 || otherUpper)
        {
            return words;
        }

        var lowered = new List<WordTiming>(words);
        lowered[0] = words[0] with { Text = string.Concat(text.AsSpan(0, first), char.ToLowerInvariant(text[first]).ToString(), text.AsSpan(first + 1)) };
        return lowered;
    }

    // Whether text ends a sentence (its last non-space character, before closing quotes and brackets, is a sentence end).
    private static bool EndsSentence(StringBuilder text)
    {
        for (int i = text.Length - 1; i >= 0; i--)
        {
            char c = text[i];
            if (char.IsWhiteSpace(c) || char.GetUnicodeCategory(c) is System.Globalization.UnicodeCategory.ClosePunctuation or System.Globalization.UnicodeCategory.FinalQuotePunctuation || c is '"' or '\'')
            {
                continue;
            }

            return c is '.' or '!' or '?' or '…' or '。' or '！' or '？' or '؟' or '।' or '։' or '።';
        }

        return true;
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
