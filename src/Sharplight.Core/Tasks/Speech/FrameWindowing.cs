namespace Sharplight.Speech;

/// <summary>
/// Plans the encoder windows of a frame-aligned recognizer over a recording longer than the encoder's bound (NeMo's buffered inference with a
/// quiet-point cut): each cut between two windows lies at the quietest <see cref="EnergyWindowSeconds"/> (lowest RMS,
/// <see cref="WaveformChunking.QuietestPoint"/>) of the last <see cref="SearchSeconds"/> before the window's end less
/// <see cref="ContextSeconds"/>. A window encodes up to <see cref="ContextSeconds"/> past its cut, so the words before the cut are
/// recognized with what follows them (no sentence end is forced at the window's edge, a word across the cut stays whole), and the next window
/// starts <see cref="LeadSeconds"/> before the cut (by default at the cut, in the pause: parakeet-tdt-0.6b-v3 — in transformers too — skips
/// whole sentences of windows that start in the middle of speech). The recognizer keeps each word in one window by where it starts
/// (<see cref="FrameWordMerge"/>): the words up to <see cref="OverlapSeconds"/> past the cut come from the earlier window, which heard them
/// whole and with context, not from the next one, which hears them at its very start (a word on the cut was lost there, #1257). A
/// recording within the bound stays one window. Immutable.
/// </summary>
internal sealed class FrameWindowing
{
    /// <summary>
    /// The default windowing (3 s context after the cut, none before it, 4 s search, 0.1 s energy windows), chosen by WER on joined
    /// LibriSpeech chapters (docs/model-support.md, #941).
    /// </summary>
    public static readonly FrameWindowing Default = new();

    /// <summary>The audio a window encodes past its cut (at most an eighth of the window).</summary>
    public double ContextSeconds { get; init; } = 3;

    /// <summary>
    /// How far past its cut a window keeps the words that start there (at most half the context; the next window keeps the later ones): a word
    /// at or just after the cut is taken from the window that encoded it with the context after it, the next window's words are taken once it
    /// has heard this much of its own audio.
    /// </summary>
    public double OverlapSeconds { get; init; } = 1;

    /// <summary>The audio before a cut the next window starts with (at most an eighth of the window; 0 starts it at the cut).</summary>
    public double LeadSeconds { get; init; }

    /// <summary>How far before the latest possible cut the quietest point is searched (at most a quarter of the window; 0 cuts at the latest point).</summary>
    public double SearchSeconds { get; init; } = 4;

    /// <summary>The length of the RMS windows the cut is searched with.</summary>
    public double EnergyWindowSeconds { get; init; } = 0.1;

    /// <summary>The windows over the first <paramref name="content"/> frames of <paramref name="samples"/>, in order.</summary>
    /// <param name="samples">The recording at the model's sample rate.</param>
    /// <param name="sampleRate">The sample rate.</param>
    /// <param name="hopLength">The samples per feature frame.</param>
    /// <param name="content">The frames to cover (at most <c>samples.Length / hopLength</c>).</param>
    /// <param name="maxFrames">The most frames one window encodes.</param>
    public IReadOnlyList<FrameWindow> Plan(ReadOnlySpan<float> samples, int sampleRate, int hopLength, int content, int maxFrames)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxFrames, 1);
        if (content <= maxFrames)
        {
            return [new FrameWindow(0, content, int.MaxValue, int.MaxValue)];
        }

        double framesPerSecond = (double)sampleRate / hopLength;
        int context = Math.Clamp((int)Math.Round(ContextSeconds * framesPerSecond), 0, maxFrames / 8);
        int lead = Math.Clamp((int)Math.Round(LeadSeconds * framesPerSecond), 0, maxFrames / 8);
        int overlap = Math.Clamp((int)Math.Round(OverlapSeconds * framesPerSecond), 0, context / 2);
        int search = Math.Clamp((int)Math.Round(SearchSeconds * framesPerSecond), 0, maxFrames / 4);
        int energy = Math.Max(1, (int)Math.Round(EnergyWindowSeconds * sampleRate));
        var windows = new List<FrameWindow>();
        int start = 0;
        while (start + maxFrames < content)
        {
            int latest = start + maxFrames - context;
            int earliest = Math.Max(start + lead + 1, latest - search);
            int cut = latest;
            if (earliest < latest)
            {
                int quietest = WaveformChunking.QuietestPoint(samples, earliest * hopLength, Math.Min(latest * hopLength, samples.Length), energy);
                cut = Math.Clamp((quietest + (energy / 2)) / hopLength, earliest, latest);
            }

            windows.Add(new FrameWindow(start, maxFrames, cut, cut + overlap));
            start = Math.Max(start + 1, cut - lead);
        }

        windows.Add(new FrameWindow(start, content - start, int.MaxValue, int.MaxValue));
        return windows;
    }
}
