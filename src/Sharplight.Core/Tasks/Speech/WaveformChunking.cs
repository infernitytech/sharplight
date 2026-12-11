using Sharplight.Models;
using Sharplight.Tokenizers;

namespace Sharplight.Speech;

/// <summary>
/// Splits a long recording on the waveform before feature extraction (<see cref="SpeechKeys.ChunkSeconds"/>): chunks of at most the chunk
/// length, each cut at the start of the quietest RMS window in the last <see cref="SpeechKeys.ChunkSearchSeconds"/> before the limit (NeMo's
/// and Cohere Transcribe's energy split). With an overlap (<see cref="SpeechKeys.ChunkOverlapSeconds"/>, #1461) each chunk also hears that much
/// audio past its cut and the next one starts up to that much before it (each at the quietest point of the outer half there), so a word at the cut is heard whole by both (the recognizer joins their
/// texts with <see cref="OverlapTextMerge"/>); a chunk with its overlaps is still at most the chunk length. Recordings up to the chunk length
/// stay whole. Immutable.
/// </summary>
internal sealed class WaveformChunking
{
    private readonly int _chunkSamples;
    private readonly int _searchSamples;
    private readonly int _energyWindow;
    private readonly HashSet<string> _unspaced;

    private WaveformChunking(int chunkSamples, int searchSamples, int energyWindow, int overlapSamples, IEnumerable<string> unspaced)
    {
        _chunkSamples = Math.Max(1, chunkSamples);
        // At most a quarter of the chunk, so every chunk advances by at least half its length.
        OverlapSamples = Math.Clamp(overlapSamples, 0, _chunkSamples / 4);
        _searchSamples = Math.Max(1, searchSamples);
        _energyWindow = Math.Max(1, energyWindow);
        _unspaced = new HashSet<string>(unspaced, StringComparer.OrdinalIgnoreCase);
    }

    /// <summary>The chunking a model's metadata asks for, or null when it has no <see cref="SpeechKeys.ChunkSeconds"/>.</summary>
    /// <param name="metadata">The decoder's metadata.</param>
    /// <param name="sampleRate">The model's sample rate.</param>
    public static WaveformChunking? From(IReadOnlyDictionary<string, object> metadata, int sampleRate)
    {
        if (!metadata.TryGetValue(SpeechKeys.ChunkSeconds, out var chunk))
        {
            return null;
        }

        double seconds = ValueConverter.Convert<double>(chunk, "Metadata", SpeechKeys.ChunkSeconds);
        double search = metadata.TryGetValue(SpeechKeys.ChunkSearchSeconds, out var value) ? ValueConverter.Convert<double>(value, "Metadata", SpeechKeys.ChunkSearchSeconds) : 0;
        int window = TokenizerMetadataReader.GetInt(metadata, SpeechKeys.ChunkEnergyWindow) ?? 1600;
        double overlap = metadata.TryGetValue(SpeechKeys.ChunkOverlapSeconds, out var shared) ? ValueConverter.Convert<double>(shared, "Metadata", SpeechKeys.ChunkOverlapSeconds) : 0;
        string[] unspaced = TokenizerMetadataReader.GetStringArray(metadata, SpeechKeys.UnspacedLanguages) ?? [];
        return new WaveformChunking((int)Math.Round(seconds * sampleRate), (int)Math.Round(search * sampleRate), window, (int)Math.Round(overlap * sampleRate),
            unspaced);
    }

    /// <summary>
    /// The chunking of a recognizer without timestamp tokens whose metadata sets none (#1461): chunks of the encoder's window, cut at the quietest
    /// 0.1 s of their last sixth, with <see cref="DefaultOverlapSeconds"/> of overlap; Japanese and Chinese (and the metadata's
    /// <see cref="SpeechKeys.UnspacedLanguages"/>) join without a space.
    /// </summary>
    /// <param name="metadata">The decoder's metadata.</param>
    /// <param name="windowSeconds">The longest audio the encoder takes at once, in seconds.</param>
    /// <param name="sampleRate">The model's sample rate.</param>
    public static WaveformChunking ForWindow(IReadOnlyDictionary<string, object> metadata, double windowSeconds, int sampleRate)
    {
        string[] unspaced = TokenizerMetadataReader.GetStringArray(metadata, SpeechKeys.UnspacedLanguages) ?? ["ja", "zh"];
        return new WaveformChunking((int)(windowSeconds * sampleRate), (int)(windowSeconds / 6 * sampleRate), sampleRate / 10,
            (int)Math.Round(DefaultOverlapSeconds * sampleRate), unspaced);
    }

    /// <summary>The overlap of <see cref="ForWindow"/> and of the Canary mappings, in seconds.</summary>
    public const double DefaultOverlapSeconds = 1;

    /// <summary>The audio each chunk hears past its cut, and the next one before it, in samples (0: chunks do not overlap).</summary>
    public int OverlapSamples { get; }

    /// <summary>True when texts in <paramref name="language"/> (ISO 639-1, or null) are written without spaces.</summary>
    /// <param name="language">The transcription's language.</param>
    public bool IsUnspaced(string? language) => language is not null && _unspaced.Contains(language);

    /// <summary>The text between two chunks of a transcription in <paramref name="language"/> (ISO 639-1, or null): a space or nothing.</summary>
    /// <param name="language">The transcription's language.</param>
    public string Separator(string? language) => IsUnspaced(language) ? "" : " ";

    /// <summary>
    /// The chunks of <paramref name="samples"/> as [start, end) sample ranges, in order and without gaps; with an overlap each range but the
    /// last reaches a half to a whole <see cref="OverlapSamples"/> past its cut and each but the first starts as far before it, both in the
    /// middle of the quietest energy window there (the cut lies between <c>chunks[i].Start</c> and <c>chunks[i - 1].End</c>).
    /// </summary>
    /// <param name="samples">The recording.</param>
    public IReadOnlyList<(int Start, int End)> Split(ReadOnlySpan<float> samples)
    {
        int total = samples.Length;
        if (total <= _chunkSamples)
        {
            return [(0, total)];
        }

        int overlap = OverlapSamples;
        var chunks = new List<(int Start, int End)>();
        int from = 0;
        int start = 0;
        while (true)
        {
            if (from + _chunkSamples >= total)
            {
                chunks.Add((from, total));
                break;
            }

            // The cut leaves room for the overlap past it within the chunk length.
            int limit = from + _chunkSamples - overlap;
            int searchStart = Math.Max(start, limit - _searchSamples);
            int searchEnd = Math.Min(limit, total);
            int split = searchEnd <= searchStart ? limit : QuietestPoint(samples, searchStart, searchEnd, _energyWindow);
            split = Math.Max(start + 1, Math.Min(split, total));
            if (overlap == 0)
            {
                chunks.Add((from, split));
                (from, start) = (split, split);
                continue;
            }

            // The chunk ends, and the next one starts, at the quietest point of the outer half of the overlap on its side of the cut: the chunks
            // share at least the overlap (a cut inside a word is heard whole by both), and neither starts or ends in a word where a pause is near
            // (a chunk that starts in a word can derail the decoder).
            int end = QuietMiddle(samples, Math.Min(total, split + (overlap / 2)), Math.Min(total, split + overlap));
            int next = QuietMiddle(samples, Math.Max(from + 1, split - overlap), Math.Max(from + 1, split - (overlap / 2)));
            chunks.Add((from, end));
            (from, start) = (next, split);
        }

        return chunks;
    }

    // The middle of the quietest energy window of [start, end).
    private int QuietMiddle(ReadOnlySpan<float> samples, int start, int end)
    {
        int window = Math.Min(_energyWindow, Math.Max(1, (end - start) / 4));
        // QuietestPoint leaves out the last whole window of its range; the range reaches one window further so every window of [start, end) counts.
        int stop = Math.Min(samples.Length, end + window);
        return Math.Clamp(QuietestPoint(samples, start, stop, window) + (window / 2), start, end);
    }

    /// <summary>
    /// The seconds of [<paramref name="start"/>, <paramref name="end"/>) that are not quiet (#2266): the <paramref name="energyWindow"/>-sample
    /// windows whose RMS is at least <see cref="LoudLevel"/> (-50 dBFS) and 12 dB above the quietest window of the stretch (its noise floor).
    /// </summary>
    /// <param name="samples">The recording.</param>
    /// <param name="start">The first sample of the stretch.</param>
    /// <param name="end">The end (exclusive) of the stretch.</param>
    /// <param name="energyWindow">The samples of each RMS window.</param>
    /// <param name="sampleRate">The recording's sample rate.</param>
    public static double LoudSeconds(ReadOnlySpan<float> samples, int start, int end, int energyWindow, int sampleRate)
        => LoudSeconds(samples, start, start, end, energyWindow, sampleRate);

    /// <summary>
    /// The seconds of [<paramref name="start"/>, <paramref name="end"/>) that are not quiet, with the noise floor taken over the longer stretch
    /// [<paramref name="floorStart"/>, <paramref name="end"/>) (#2888: a short stretch of speech alone has no quiet window to measure the floor in).
    /// The RMS windows start at <paramref name="floorStart"/>; those starting at or after <paramref name="start"/> count.
    /// </summary>
    /// <param name="samples">The recording.</param>
    /// <param name="floorStart">The first sample of the stretch the noise floor is measured over; at most <paramref name="start"/>.</param>
    /// <param name="start">The first sample of the stretch measured.</param>
    /// <param name="end">The end (exclusive) of both stretches.</param>
    /// <param name="energyWindow">The samples of each RMS window.</param>
    /// <param name="sampleRate">The recording's sample rate.</param>
    public static double LoudSeconds(ReadOnlySpan<float> samples, int floorStart, int start, int end, int energyWindow, int sampleRate)
    {
        energyWindow = Math.Max(1, energyWindow);
        int windows = (end - floorStart) / energyWindow;
        int first = Math.Max(0, (start - floorStart + energyWindow - 1) / energyWindow);
        if (windows <= first)
        {
            return 0;
        }

        var levels = new double[windows];
        double floor = double.PositiveInfinity;
        for (int w = 0; w < windows; w++)
        {
            double sum = 0;
            foreach (float sample in samples.Slice(floorStart + (w * energyWindow), energyWindow))
            {
                sum += (double)sample * sample;
            }

            levels[w] = Math.Sqrt(sum / energyWindow);
            floor = Math.Min(floor, levels[w]);
        }

        double threshold = Math.Max(LoudLevel, 4 * floor);
        return (double)levels.Skip(first).Count(level => level >= threshold) * energyWindow / sampleRate;
    }

    /// <summary>The least RMS of a window <see cref="LoudSeconds(ReadOnlySpan{float}, int, int, int, int)"/> counts (-50 dBFS).</summary>
    public const double LoudLevel = 0.00316;

    /// <summary>
    /// The start of the <paramref name="energyWindow"/>-sample window of [<paramref name="start"/>, <paramref name="end"/>) with the lowest RMS (the
    /// first of equal ones); the middle of a stretch no longer than a window.
    /// </summary>
    /// <param name="samples">The recording.</param>
    /// <param name="start">The first sample of the stretch searched.</param>
    /// <param name="end">The end (exclusive) of the stretch searched.</param>
    /// <param name="energyWindow">The samples of each RMS window.</param>
    public static int QuietestPoint(ReadOnlySpan<float> samples, int start, int end, int energyWindow)
    {
        int length = end - start;
        if (length <= energyWindow)
        {
            return (start + end) / 2;
        }

        double lowest = double.PositiveInfinity;
        int quietest = start;
        for (int offset = 0; offset < length - energyWindow; offset += energyWindow)
        {
            double sum = 0;
            foreach (float sample in samples.Slice(start + offset, energyWindow))
            {
                sum += (double)sample * sample;
            }

            double energy = Math.Sqrt(sum / energyWindow);
            if (energy < lowest)
            {
                lowest = energy;
                quietest = start + offset;
            }
        }

        return quietest;
    }
}
