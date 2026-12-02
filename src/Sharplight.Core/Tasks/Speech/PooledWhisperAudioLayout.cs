namespace Sharplight.Speech;

/// <summary>
/// The host-side inputs of MiniCPM-o's audio tower (<see cref="Architectures.PooledWhisperAudioTowerGraph"/>) for one window of at most
/// <see cref="WindowFrames"/> log-mel frames, following openbmb's <c>get_audio_embedding</c> with <c>chunk_length</c> 1 s
/// (<c>subsequent_chunk_mask</c>: every row sees its own and all earlier chunks of <see cref="ChunkRows"/> rows).
/// </summary>
/// <remarks>
/// A recording of one window is encoded over its real frames alone. A longer recording is one batch of 30-s windows in the reference, every window
/// zero-padded to the longest (a full window) and its keys masked from the window's <em>mel frame</em> count on, not its row count, so the real rows of a
/// shorter last window also attend to rows computed from the zero padding. <c>batched</c> mirrors that: the frames are padded far enough for those rows,
/// the first convolution keeps its rows past the real frames and the spans end at the frame count.
/// </remarks>
/// <param name="WindowFrames">The frames of a full window (3000 = 30 s at a 10 ms hop).</param>
/// <param name="PoolStep">Rows averaged into one.</param>
/// <param name="ChunkRows">Rows per attention chunk (0: full attention).</param>
/// <param name="MelBins">Mel bins per frame.</param>
internal sealed record PooledWhisperAudioLayout(int WindowFrames, int PoolStep, int ChunkRows, int MelBins)
{
    /// <summary>The rows after the stride-2 convolution of <paramref name="frames"/> frames.</summary>
    /// <param name="frames">Log-mel frames.</param>
    public static int ConvRows(int frames) => frames <= 0 ? 0 : ((frames - 1) / 2) + 1;

    /// <summary>The embedding rows of a window of <paramref name="frames"/> real frames (the reference's <c>_get_feat_extract_output_lengths</c>).</summary>
    /// <param name="frames">The window's real frames.</param>
    public int OutputRows(int frames) => Math.Max(0, ((ConvRows(frames) - PoolStep) / PoolStep) + 1);

    /// <summary>The frames the graph runs for a window: a multiple of 2 · <see cref="PoolStep"/> holding every row a real row attends to.</summary>
    /// <param name="frames">The window's real frames.</param>
    /// <param name="batched">The recording spans several windows.</param>
    public int PaddedFrames(int frames, bool batched)
    {
        int needed = frames;
        if (batched)
        {
            needed = Math.Max(needed, 2 * KeyEnd(ConvRows(frames) - 1, frames, batched: true));
        }

        int unit = 2 * PoolStep;
        return Math.Min(RoundUp(needed, unit), RoundDown(WindowFrames, unit));
    }

    /// <summary>The features [padded, mel bins] time-major: the window's frames, zeros after them.</summary>
    /// <param name="values">The features [mel bins, <paramref name="stride"/>] channel-major.</param>
    /// <param name="stride">Frames per mel bin in <paramref name="values"/>.</param>
    /// <param name="frames">The window's real frames (the first ones of <paramref name="values"/>).</param>
    /// <param name="padded">The padded frame count.</param>
    public float[] FeatureMap(ReadOnlySpan<float> values, int stride, int frames, int padded)
    {
        var map = new float[(long)padded * MelBins];
        for (int t = 0; t < frames; t++)
        {
            for (int m = 0; m < MelBins; m++)
            {
                map[((long)t * MelBins) + m] = values[(m * stride) + t];
            }
        }

        return map;
    }

    /// <summary>The f32 [padded, 1] mask of the first convolution's rows: zero past the real frames unless <paramref name="batched"/>.</summary>
    /// <param name="frames">The window's real frames.</param>
    /// <param name="padded">The padded frame count.</param>
    /// <param name="batched">The recording spans several windows.</param>
    public static float[] ConvMask(int frames, int padded, bool batched)
    {
        var mask = new float[padded];
        mask.AsSpan(0, batched ? padded : Math.Min(frames, padded)).Fill(1f);
        return mask;
    }

    /// <summary>The position-table rows of the rows: 0, 1, ….</summary>
    /// <param name="padded">The padded frame count.</param>
    public static int[] Positions(int padded)
    {
        var positions = new int[ConvRows(padded)];
        for (int i = 0; i < positions.Length; i++)
        {
            positions[i] = i;
        }

        return positions;
    }

    /// <summary>The attention span (first, count) of every row [rows, 2]: from row 0 to the end of the row's chunk, cut at the real keys.</summary>
    /// <param name="frames">The window's real frames.</param>
    /// <param name="padded">The padded frame count.</param>
    /// <param name="batched">The recording spans several windows.</param>
    public int[] Spans(int frames, int padded, bool batched)
    {
        int rows = ConvRows(padded);
        var spans = new int[2 * rows];
        for (int i = 0; i < rows; i++)
        {
            spans[(2 * i) + 1] = Math.Min(KeyEnd(i, frames, batched), rows);
        }

        return spans;
    }

    /// <summary>
    /// The processor's placeholder layout (<c>get_audio_placeholder</c> with <c>chunk_input</c>): the embedding rows of a recording in groups of the
    /// rows of one 1-s chunk, each group written as <c>&lt;|audio_start|&gt;</c> + one placeholder per row + <c>&lt;|audio_end|&gt;</c>.
    /// </summary>
    /// <param name="rows">The recording's embedding rows (the sum over its windows; it equals the processor's count from the sample count).</param>
    /// <param name="framesPerSecond">Log-mel frames per second (100 at a 10 ms hop).</param>
    public int[] PlaceholderGroups(int rows, int framesPerSecond = 100)
    {
        int perChunk = OutputRows(framesPerSecond);
        var groups = new List<int>();
        for (int at = 0; at < rows; at += perChunk)
        {
            groups.Add(Math.Min(perChunk, rows - at));
        }

        return [.. groups];
    }

    private int KeyEnd(int row, int frames, bool batched)
    {
        int real = batched ? frames : ConvRows(frames);
        return ChunkRows > 0 ? Math.Min(((row / ChunkRows) + 1) * ChunkRows, real) : real;
    }

    private static int RoundUp(int value, int unit) => (value + unit - 1) / unit * unit;

    private static int RoundDown(int value, int unit) => value / unit * unit;
}
