using System.Numerics;

namespace Sharplight.Speech;

/// <summary>
/// Word timestamps from cross-attention (the original Whisper's <c>timing.py</c>): the alignment heads' attention of the text tokens over the
/// window's encoder rows, normalized per row, median-filtered and averaged over the heads, aligned with dynamic time warping; each word starts
/// at the row where the path enters its first token. Then the reference's corrections: words at sentence marks and the first words after a
/// pause are cut to twice the median word duration, punctuation joins its neighbouring word, and the segments' start and end move to their
/// words unless a word is much longer than its segment.
/// </summary>
internal static class WordAlignment
{
    /// <summary>The median filter width over encoder rows (the reference's <c>medfilt_width</c>).</summary>
    private const int MedianWidth = 7;

    /// <summary>Punctuation merged into the following word.</summary>
    private const string Prepended = "\"'“¿([{-";

    /// <summary>Punctuation merged into the preceding word.</summary>
    private const string Appended = "\"'.。,，!！?？:：”)]}、";

    private const string SentenceEnds = ".。!！?？";

    /// <summary>Python's <c>string.punctuation</c>.</summary>
    private const string Punctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

    /// <summary>Languages without spaces between words: words are split at every complete character instead.</summary>
    private static readonly HashSet<string> UnspacedLanguages = new(StringComparer.Ordinal) { "zh", "ja", "th", "lo", "my", "yue" };

    /// <summary>One aligned word, times relative to the window.</summary>
    internal sealed class Word(string text, List<int> tokens, double start, double end, float? probability)
    {
        public string Text { get; set; } = text;
        public List<int> Tokens { get; set; } = tokens;
        public double Start { get; set; } = start;
        public double End { get; set; } = end;
        public float? Probability { get; } = probability;
    }

    /// <summary>
    /// Aligns the text tokens with the window (<c>find_alignment</c>).
    /// </summary>
    /// <param name="scores">Cross-attention scores [heads, rows, sourceRows] of the sequence prompt, no-timestamps token, text, end token.</param>
    /// <param name="heads">The number of alignment heads.</param>
    /// <param name="sourceRows">Encoder rows per score row.</param>
    /// <param name="contentRows">Encoder rows that hold the recording (the rest of a window is padding); at least 1.</param>
    /// <param name="promptLength">Tokens before the no-timestamps token (start, language, task).</param>
    /// <param name="textTokens">The text tokens.</param>
    /// <param name="probabilities">Each text token's probability, or <see langword="null"/>.</param>
    /// <param name="rowSeconds">Seconds per encoder row (Whisper: 0.02).</param>
    /// <param name="decode">Decodes tokens to text (special tokens included, invalid UTF-8 as U+FFFD).</param>
    /// <param name="endId">The end token (the first special token).</param>
    /// <param name="language">The language (ISO 639-1) or <see langword="null"/>.</param>
    public static List<Word> Find(float[] scores, int heads, int sourceRows, int contentRows, int promptLength, IReadOnlyList<int> textTokens,
        IReadOnlyList<float>? probabilities, double rowSeconds, Func<IReadOnlyList<int>, string> decode, int endId, string? language)
    {
        if (textTokens.Count == 0)
        {
            return [];
        }

        int rows = promptLength + textTokens.Count + 2;
        if (scores.Length != heads * rows * sourceRows)
        {
            throw new ArgumentException($"Alignment scores of {scores.Length} values, expected {heads} x {rows} x {sourceRows}.", nameof(scores));
        }

        int cols = Math.Clamp(contentRows, 1, sourceRows);
        var weights = new float[heads * rows * cols];
        for (int a = 0; a < heads; a++)
        {
            for (int t = 0; t < rows; t++)
            {
                var source = scores.AsSpan(((a * rows) + t) * sourceRows, cols);
                var target = weights.AsSpan(((a * rows) + t) * cols, cols);
                Softmax(source, target);
            }

            Standardize(weights.AsSpan(a * rows * cols, rows * cols), rows, cols);
            // Only the rows the cost matrix below reads are filtered (#2888: the filter is most of the alignment's host time).
            for (int t = promptLength; t <= promptLength + textTokens.Count; t++)
            {
                MedianFilter(weights.AsSpan(((a * rows) + t) * cols, cols));
            }
        }

        // Rows of the no-timestamps token and the text tokens (each predicts the next token), averaged over the heads.
        int n = textTokens.Count + 1;
        var matrix = new double[n * cols];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                float sum = 0;
                for (int a = 0; a < heads; a++)
                {
                    sum += weights[(((a * rows) + promptLength + i) * cols) + j];
                }

                matrix[(i * cols) + j] = -(double)(sum / heads);
            }
        }

        var (textIndices, timeIndices) = Dtw(matrix, n, cols);
        var jumpTimes = new List<double>();
        for (int k = 0; k < textIndices.Length; k++)
        {
            if (k == 0 || textIndices[k] != textIndices[k - 1])
            {
                jumpTimes.Add(timeIndices[k] * rowSeconds);
            }
        }

        var (words, wordTokens) = SplitWords([.. textTokens, endId], decode, endId, language);
        if (wordTokens.Count <= 1)
        {
            return [];
        }

        var result = new List<Word>(words.Count - 1);
        int boundary = 0;
        for (int w = 0; w < words.Count - 1; w++)
        {
            int next = boundary + wordTokens[w].Count;
            float? probability = null;
            if (probabilities is not null && next > boundary)
            {
                double sum = 0;
                for (int i = boundary; i < next; i++)
                {
                    sum += probabilities[i];
                }

                probability = (float)(sum / (next - boundary));
            }

            result.Add(new Word(words[w], wordTokens[w], jumpTimes[boundary], jumpTimes[Math.Min(next, jumpTimes.Count - 1)], probability));
            boundary = next;
        }

        return result;
    }

    /// <summary>
    /// Adds word timings to the segments of one window (<c>add_word_timestamps</c>): aligns their text tokens together, applies the duration and
    /// punctuation rules, gives each segment its words (absolute times, rounded to 10 ms) and moves its start and end to them.
    /// </summary>
    /// <param name="segments">The window's segments in order (replaced by copies with words).</param>
    /// <param name="alignment">The aligned words of the segments' text tokens (<see cref="Find"/>), times relative to the window.</param>
    /// <param name="windowOffset">The window's start in the recording, in seconds.</param>
    /// <param name="endId">The end token; tokens from it on are not text.</param>
    /// <param name="lastSpeech">The end of the last speech before the window, in seconds; updated.</param>
    public static void Apply(List<TranscriptionSegment> segments, List<Word> alignment, double windowOffset, int endId, ref double lastSpeech)
    {
        var durations = alignment.Select(w => w.End - w.Start).Where(d => d != 0).ToArray();
        double median = durations.Length > 0 ? Math.Min(0.7, Median(durations)) : 0;
        double maxDuration = median * 2;
        if (durations.Length > 0)
        {
            for (int i = 1; i < alignment.Count; i++)
            {
                if (alignment[i].End - alignment[i].Start > maxDuration)
                {
                    if (SentenceEnds.Contains(alignment[i].Text, StringComparison.Ordinal))
                    {
                        alignment[i].End = alignment[i].Start + maxDuration;
                    }
                    else if (SentenceEnds.Contains(alignment[i - 1].Text, StringComparison.Ordinal))
                    {
                        alignment[i].Start = alignment[i].End - maxDuration;
                    }
                }
            }
        }

        MergePunctuation(alignment);
        int wordIndex = 0;
        for (int s = 0; s < segments.Count; s++)
        {
            var segment = segments[s];
            int textCount = segment.Tokens.Count(t => t < endId);
            int saved = 0;
            var words = new List<(string Text, double Start, double End, float? Probability)>();
            while (wordIndex < alignment.Count && saved < textCount)
            {
                var timing = alignment[wordIndex];
                if (timing.Text.Length > 0)
                {
                    words.Add((timing.Text, Round2(windowOffset + timing.Start), Round2(windowOffset + timing.End), timing.Probability));
                }

                saved += timing.Tokens.Count;
                wordIndex++;
            }

            double start = segment.Start.TotalSeconds;
            double end = segment.End.TotalSeconds;
            if (words.Count > 0)
            {
                // The first and second word after a pause are not longer than twice the median word duration.
                if (words[0].End - lastSpeech > median * 4
                    && (words[0].End - words[0].Start > maxDuration || (words.Count > 1 && words[1].End - words[0].Start > maxDuration * 2)))
                {
                    if (words.Count > 1 && words[1].End - words[1].Start > maxDuration)
                    {
                        double cut = Math.Max(words[1].End / 2, words[1].End - maxDuration);
                        words[0] = words[0] with { End = cut };
                        words[1] = words[1] with { Start = cut };
                    }

                    words[0] = words[0] with { Start = Math.Max(0, words[0].End - maxDuration) };
                }

                // The segment's start wins when the first word is too long, else the segment starts with it; the same at the end.
                if (start < words[0].End && start - 0.5 > words[0].Start)
                {
                    words[0] = words[0] with { Start = Math.Max(0, Math.Min(words[0].End - median, start)) };
                }
                else
                {
                    start = words[0].Start;
                }

                if (end > words[^1].Start && end + 0.5 < words[^1].End)
                {
                    words[^1] = words[^1] with { End = Math.Max(words[^1].Start + median, end) };
                }
                else
                {
                    end = words[^1].End;
                }

                lastSpeech = end;
            }

            segments[s] = segment with
            {
                Start = TimeSpan.FromSeconds(start),
                End = TimeSpan.FromSeconds(end),
                Words = [.. words.Select(w => new WordTiming(w.Text, TimeSpan.FromSeconds(w.Start), TimeSpan.FromSeconds(w.End), w.Probability))],
            };
        }
    }

    /// <summary>Splits tokens into words (<c>split_to_word_tokens</c>): at spaces, special tokens and punctuation, or at every complete character.</summary>
    internal static (List<string> Words, List<List<int>> Tokens) SplitWords(IReadOnlyList<int> tokens, Func<IReadOnlyList<int>, string> decode, int endId, string? language)
    {
        var (subwords, subwordTokens) = SplitOnUnicode(tokens, decode);
        if (language is not null && UnspacedLanguages.Contains(language))
        {
            return (subwords, subwordTokens);
        }

        var words = new List<string>();
        var wordTokens = new List<List<int>>();
        for (int i = 0; i < subwords.Count; i++)
        {
            bool special = subwordTokens[i][0] >= endId;
            bool withSpace = subwords[i].StartsWith(' ');
            bool punctuation = Punctuation.Contains(subwords[i].Trim(), StringComparison.Ordinal);
            if (special || withSpace || punctuation || words.Count == 0)
            {
                words.Add(subwords[i]);
                wordTokens.Add(subwordTokens[i]);
            }
            else
            {
                words[^1] += subwords[i];
                wordTokens[^1].AddRange(subwordTokens[i]);
            }
        }

        return (words, wordTokens);
    }

    private static (List<string> Words, List<List<int>> Tokens) SplitOnUnicode(IReadOnlyList<int> tokens, Func<IReadOnlyList<int>, string> decode)
    {
        const char Replacement = '�';
        string full = decode(tokens);
        var words = new List<string>();
        var wordTokens = new List<List<int>>();
        var current = new List<int>();
        int offset = 0;
        foreach (int token in tokens)
        {
            current.Add(token);
            string decoded = decode(current);
            int bad = decoded.IndexOf(Replacement, StringComparison.Ordinal);
            if (bad < 0 || (offset + bad < full.Length && full[offset + bad] == Replacement))
            {
                words.Add(decoded);
                wordTokens.Add(current);
                current = [];
                offset += decoded.Length;
            }
        }

        return (words, wordTokens);
    }

    // merge_punctuations: leading punctuation joins the next word, trailing punctuation the previous one.
    private static void MergePunctuation(List<Word> alignment)
    {
        int i = alignment.Count - 2;
        int j = alignment.Count - 1;
        while (i >= 0)
        {
            var previous = alignment[i];
            var following = alignment[j];
            if (previous.Text.StartsWith(' ') && Prepended.Contains(previous.Text.Trim(), StringComparison.Ordinal))
            {
                following.Text = previous.Text + following.Text;
                following.Tokens = [.. previous.Tokens, .. following.Tokens];
                previous.Text = "";
                previous.Tokens = [];
            }
            else
            {
                j = i;
            }

            i--;
        }

        i = 0;
        j = 1;
        while (j < alignment.Count)
        {
            var previous = alignment[i];
            var following = alignment[j];
            if (!previous.Text.EndsWith(' ') && Appended.Contains(following.Text, StringComparison.Ordinal))
            {
                previous.Text += following.Text;
                previous.Tokens = [.. previous.Tokens, .. following.Tokens];
                following.Text = "";
                following.Tokens = [];
            }
            else
            {
                i = j;
            }

            j++;
        }
    }

    private static void Softmax(ReadOnlySpan<float> x, Span<float> y)
    {
        float max = float.NegativeInfinity;
        foreach (float v in x)
        {
            max = Math.Max(max, v);
        }

        float sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            y[i] = MathF.Exp(x[i] - max);
            sum += y[i];
        }

        for (int i = 0; i < y.Length; i++)
        {
            y[i] /= sum;
        }
    }

    // (w - mean) / std over the rows of each column (population standard deviation). Row by row, so the memory is read in order; each column
    // still sums its rows in the same order.
    private static void Standardize(Span<float> w, int rows, int cols)
    {
        var mean = new double[cols];
        for (int t = 0; t < rows; t++)
        {
            var row = w.Slice(t * cols, cols);
            for (int j = 0; j < cols; j++)
            {
                mean[j] += row[j];
            }
        }

        for (int j = 0; j < cols; j++)
        {
            mean[j] /= rows;
        }

        var variance = new double[cols];
        for (int t = 0; t < rows; t++)
        {
            var row = w.Slice(t * cols, cols);
            for (int j = 0; j < cols; j++)
            {
                double d = row[j] - mean[j];
                variance[j] += d * d;
            }
        }

        var std = new float[cols];
        for (int j = 0; j < cols; j++)
        {
            std[j] = (float)Math.Sqrt(variance[j] / rows);
        }

        for (int t = 0; t < rows; t++)
        {
            var row = w.Slice(t * cols, cols);
            for (int j = 0; j < cols; j++)
            {
                row[j] = (float)((row[j] - mean[j]) / std[j]);
            }
        }
    }

    // Median over a window of MedianWidth with reflected edges; rows not longer than half the width stay as they are.
    private static void MedianFilter(Span<float> row)
    {
        int pad = MedianWidth / 2;
        if (row.Length <= pad)
        {
            return;
        }

        var padded = new float[row.Length + (2 * pad)];
        for (int p = 0; p < padded.Length; p++)
        {
            int k = p - pad;
            k = k < 0 ? -k : k >= row.Length ? (2 * (row.Length - 1)) - k : k;
            padded[p] = row[Math.Clamp(k, 0, row.Length - 1)];
        }

        // The median of the 7 values (MedianWidth) around each position by a sorting network (16 compare-exchanges), Vector<float>.Count positions at a time
        // (#2888: the filter was most of the alignment's host time). The same median as sorting the window, for values that are not NaN.
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            for (; i + Vector<float>.Count <= row.Length; i += Vector<float>.Count)
            {
                var v0 = new Vector<float>(padded, i);
                var v1 = new Vector<float>(padded, i + 1);
                var v2 = new Vector<float>(padded, i + 2);
                var v3 = new Vector<float>(padded, i + 3);
                var v4 = new Vector<float>(padded, i + 4);
                var v5 = new Vector<float>(padded, i + 5);
                var v6 = new Vector<float>(padded, i + 6);
                Exchange(ref v0, ref v6);
                Exchange(ref v2, ref v3);
                Exchange(ref v4, ref v5);
                Exchange(ref v0, ref v2);
                Exchange(ref v1, ref v4);
                Exchange(ref v3, ref v6);
                Exchange(ref v0, ref v1);
                Exchange(ref v2, ref v5);
                Exchange(ref v3, ref v4);
                Exchange(ref v1, ref v2);
                Exchange(ref v4, ref v6);
                Exchange(ref v2, ref v3);
                Exchange(ref v4, ref v5);
                Exchange(ref v1, ref v2);
                Exchange(ref v3, ref v4);
                v3.CopyTo(row[i..]);
            }
        }

        Span<float> window = stackalloc float[MedianWidth];
        for (; i < row.Length; i++)
        {
            padded.AsSpan(i, MedianWidth).CopyTo(window);
            window.Sort();
            row[i] = window[pad];
        }
    }

    // One compare-exchange of the sorting network: the smaller values to a, the larger to b.
    private static void Exchange(ref Vector<float> a, ref Vector<float> b)
    {
        var low = Vector.Min(a, b);
        b = Vector.Max(a, b);
        a = low;
    }

    /// <summary>Dynamic time warping of a cost matrix [n, m] (the reference's <c>dtw_cpu</c> with f32 costs): the path's row and column indices.</summary>
    internal static (int[] TextIndices, int[] TimeIndices) Dtw(double[] x, int n, int m)
    {
        var cost = new float[(n + 1) * (m + 1)];
        var trace = new sbyte[(n + 1) * (m + 1)];
        Array.Fill(cost, float.PositiveInfinity);
        Array.Fill(trace, (sbyte)-1);
        cost[0] = 0;
        int stride = m + 1;
        for (int j = 1; j <= m; j++)
        {
            for (int i = 1; i <= n; i++)
            {
                float c0 = cost[((i - 1) * stride) + j - 1];
                float c1 = cost[((i - 1) * stride) + j];
                float c2 = cost[(i * stride) + j - 1];
                float c;
                sbyte t;
                if (c0 < c1 && c0 < c2)
                {
                    (c, t) = (c0, 0);
                }
                else if (c1 < c0 && c1 < c2)
                {
                    (c, t) = (c1, 1);
                }
                else
                {
                    (c, t) = (c2, 2);
                }

                cost[(i * stride) + j] = (float)(x[((i - 1) * m) + j - 1] + c);
                trace[(i * stride) + j] = t;
            }
        }

        // Backtrace from the corner; the first row only moves left, the first column only up.
        for (int j = 0; j <= m; j++)
        {
            trace[j] = 2;
        }

        for (int i = 0; i <= n; i++)
        {
            trace[i * stride] = 1;
        }

        var path = new List<(int I, int J)>();
        int a = n;
        int b = m;
        while (a > 0 || b > 0)
        {
            path.Add((a - 1, b - 1));
            switch (trace[(a * stride) + b])
            {
                case 0:
                    a--;
                    b--;
                    break;
                case 1:
                    a--;
                    break;
                case 2:
                    b--;
                    break;
                default:
                    throw new InvalidOperationException("Unexpected DTW trace.");
            }
        }

        path.Reverse();
        return ([.. path.Select(p => p.I)], [.. path.Select(p => p.J)]);
    }

    private static double Median(double[] values)
    {
        var sorted = values.Order().ToArray();
        int mid = sorted.Length / 2;
        return sorted.Length % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    }

    // Python's round(x, 2).
    private static double Round2(double x) => Math.Round(x, 2, MidpointRounding.ToEven);
}
