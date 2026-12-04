namespace Sharplight.Speech;

/// <summary>
/// Picks the words each window of a long recording keeps (<see cref="FrameWindowing"/>), so that every word the overlapping windows heard is
/// kept by exactly one of them (#941, #1257). Rules, in frames of the recording:
/// <list type="bullet">
/// <item>A window keeps the words that start before its keep boundary (<see cref="FrameWindow.Keep"/>, a second past its cut: there it still
/// has context, while the next window, which starts at the cut, would hear them at its very edge) and at or after the threshold the window
/// before it left.</item>
/// <item>The threshold lies between the last kept word and the word after it, by the earlier window's estimates: halfway between their starts,
/// and at least one row before the end of the last kept word or the start of the next one, whichever is earlier (a word that runs on past the
/// cut is not kept twice). Two windows' estimates of a word away from their edges differ by a row or two.</item>
/// <item>Where they still land on different sides, the two word sequences are aligned at the threshold: the next window's first word is dropped
/// when it is the earlier window's last kept word (same text, start within the jitter), and its word just before the threshold is kept when it
/// is the earlier window's next word.</item>
/// <item>A window that starts in speech can skip its first words altogether (parakeet-tdt-0.6b-v3 drops whole phrases there): the earlier
/// window's words past its keep boundary that it heard whole are borrowed, up to the one the next window's first kept word is (by text and
/// time), or without such a one those that start more than the jitter before it.</item>
/// <item>A window that starts in speech can also emit its first words late (nemotron-3.5-asr-streaming-0.6b, a cache-aware streaming encoder,
/// 0.2-0.3 s at its start: "Ask what what you can do", #1416), so its first kept word is also matched to the earlier window's words by a run of
/// words: the same texts (up to <see cref="RunWords"/>, at least two unless the earlier window heard only one more) with the first starts within <see cref="RunLagJitters"/> jitters. A run
/// that starts at one of the earlier window's last kept words drops the words that continue them; one in its words past the keep boundary
/// stops the borrowing there.</item>
/// </list>
/// Stateful: one instance per recording, windows in order.
/// </summary>
internal sealed class FrameWordMerge
{
    /// <summary>The words of a run that matches two windows' words despite a late start (see the class remarks).</summary>
    internal const int RunWords = 3;

    /// <summary>How many jitters apart the first words of a matching run may start.</summary>
    internal const int RunLagJitters = 4;

    private readonly long _jitter;
    private readonly long _row;
    private FrameWord? _last;
    private FrameWord? _next;
    private List<FrameWord> _kept = [];
    private List<FrameWord> _tail = [];

    /// <summary>Creates the merge of one recording.</summary>
    /// <param name="jitter">How far (in frames) two windows' estimates of one word's start may lie apart.</param>
    /// <param name="row">The frames of one decoder row.</param>
    public FrameWordMerge(long jitter, long row)
    {
        _jitter = jitter;
        _row = Math.Max(1, row);
    }

    /// <summary>The frame the next window's words must start at (or after) to be kept.</summary>
    public long Threshold { get; private set; }

    /// <summary>The words of the next window to keep, a contiguous run of <paramref name="words"/>.</summary>
    /// <param name="words">The window's words in order of their start.</param>
    /// <param name="keep">The window's keep boundary (<see cref="FrameWindow.Keep"/>; <see cref="int.MaxValue"/> for the last window).</param>
    /// <param name="end">The frame the window's audio ends at (its words that end within a row of it are not whole).</param>
    /// <returns>
    /// The index of the first kept word, the number of kept words, and the words of the previous window to put before them (indices into the
    /// previous window's words and tokens; those the window skipped at its start).
    /// </returns>
    public (int First, int Count, IReadOnlyList<FrameWord> Borrowed) Keep(IReadOnlyList<FrameWord> words, long keep, long end)
    {
        int first = 0;
        while (first < words.Count && words[first].Start < Threshold)
        {
            first++;
        }

        if (_last is { } last && first < words.Count && words[first].Start < keep && Same(words[first], last))
        {
            first++;
        }
        else if (_next is { } next && first > 0 && Same(words[first - 1], next) && (_last is not { } kept || !Same(words[first - 1], kept)))
        {
            first--;
        }

        first = SkipKept(words, first, keep);
        int stop = first;
        while (stop < words.Count && words[stop].Start < keep)
        {
            stop++;
        }

        var borrowed = Borrowed(words, first, stop);
        if (stop > first)
        {
            var lastKept = words[stop - 1];
            FrameWord? after = stop < words.Count ? words[stop] : null;
            long nextStart = after?.Start ?? lastKept.End + _jitter;
            long threshold = Math.Max((lastKept.Start + nextStart) / 2, Math.Min(lastKept.End, nextStart) - _row);
            Threshold = Math.Max(threshold, lastKept.Start + 1);
            _last = lastKept;
            _next = after;
            _kept = [.. words.Take(stop).Skip(first).Where(w => w.Start >= lastKept.Start - (RunLagJitters * _jitter))];
        }
        else
        {
            // Nothing kept: no word of this window can come back in the next one, which keeps everything from its start.
            _last = null;
            _next = stop < words.Count ? words[stop] : null;
            _kept = [];
        }

        _tail = [.. words.Skip(stop).Where(w => w.End <= end - _row)];
        return (first, stop - first, borrowed);
    }

    // A window that emits its first words late (see the class remarks): the first word after those that continue a run of the earlier window's
    // last kept words (and their punctuation), or first when its words start no such run.
    private int SkipKept(IReadOnlyList<FrameWord> words, int first, long keep)
    {
        if (_kept.Count == 0 || first >= words.Count || words[first].Start >= keep)
        {
            return first;
        }

        List<FrameWord> earlier = [.. _kept, .. _tail];
        for (int m = 0; m < _kept.Count; m++)
        {
            if (!Runs(words, first, earlier, m))
            {
                continue;
            }

            int i = m;
            int j = first;
            while (i < _kept.Count && j < words.Count)
            {
                if (earlier[i].Key.Length == 0)
                {
                    i++;
                }
                else if (words[j].Key.Length == 0)
                {
                    j++;
                }
                else if (earlier[i].Key == words[j].Key)
                {
                    i++;
                    j++;
                }
                else
                {
                    break;
                }
            }

            if (i < _kept.Count)
            {
                return first;
            }

            while (j < words.Count && words[j].Key.Length == 0)
            {
                j++;
            }

            return j;
        }

        return first;
    }

    // The previous window's words past its keep boundary that this window skipped: those before the one this window's first kept word is
    // (same text, start within the jitter, or the start of the same run of words, see Runs), or without such a one, those starting more than
    // the jitter before it.
    private List<FrameWord> Borrowed(IReadOnlyList<FrameWord> words, int first, int stop)
    {
        if (first >= stop)
        {
            return _tail;
        }

        var word = words[first];
        int match = _tail.FindIndex(w => Same(w, word));
        if (match < 0)
        {
            match = Enumerable.Range(0, _tail.Count).Where(m => Runs(words, first, _tail, m)).DefaultIfEmpty(-1).First();
        }

        return match >= 0 ? _tail[..match] : [.. _tail.Where(w => w.Start < word.Start - _jitter)];
    }

    // Whether the words from words[at] and earlier[from] on are the same run: the same texts for RunWords words (or as many as both have,
    // at least two unless the earlier window heard no more whole words; words without text are passed over), the first two starting within
    // RunLagJitters jitters of each other.
    private bool Runs(IReadOnlyList<FrameWord> words, int at, IReadOnlyList<FrameWord> earlier, int from)
    {
        if (at >= words.Count || from >= earlier.Count || words[at].Key.Length == 0 || earlier[from].Key.Length == 0
            || Math.Abs(words[at].Start - earlier[from].Start) > RunLagJitters * _jitter)
        {
            return false;
        }

        var a = words.Skip(at).Where(w => w.Key.Length > 0).Take(RunWords).Select(w => w.Key).ToList();
        var b = earlier.Skip(from).Where(w => w.Key.Length > 0).Take(RunWords).Select(w => w.Key).ToList();
        int n = Math.Min(a.Count, b.Count);
        return n >= Math.Min(2, b.Count) && n > 0 && a.Take(n).SequenceEqual(b.Take(n));
    }

    private bool Same(FrameWord word, FrameWord other) => word.Key.Length > 0 && word.Key == other.Key && Math.Abs(word.Start - other.Start) <= _jitter;
}
