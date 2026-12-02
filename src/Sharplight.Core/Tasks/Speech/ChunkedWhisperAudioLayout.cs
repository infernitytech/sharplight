namespace Sharplight.Speech;

/// <summary>
/// The host-side inputs of Qwen2.5-Omni's audio tower (<see cref="Architectures.ChunkedWhisperAudioTowerGraph"/>) for one pass over consecutive chunks of a
/// recording, following transformers' <c>Qwen2_5OmniAudioEncoder</c>: the log-mel frames cut into chunks of <see cref="ChunkFrames"/> frames (the last one
/// shorter), each chunk convolved, positioned and attended on its own, the rows of all chunks then averaged in pairs. Every chunk sits in a slot of
/// <see cref="SlotFrames"/> frames: its frames first, zeros after them.
/// </summary>
/// <param name="ChunkFrames">Frames per chunk (<c>n_window</c> · 2).</param>
/// <param name="SlotFrames">Frames per slot (a multiple of four above <see cref="ChunkFrames"/>).</param>
/// <param name="MelBins">Mel bins per frame.</param>
internal sealed record ChunkedWhisperAudioLayout(int ChunkFrames, int SlotFrames, int MelBins)
{
    /// <summary>Rows per slot after the stride-2 convolution.</summary>
    public int SlotRows => SlotFrames / 2;

    /// <summary>Embedding rows per slot (after the pool of two rows).</summary>
    public int SlotOutputRows => SlotFrames / 4;

    /// <summary>The rows after the stride-2 convolution of <paramref name="frames"/> frames.</summary>
    /// <param name="frames">Log-mel frames.</param>
    public static int ConvRows(int frames) => frames <= 0 ? 0 : ((frames - 1) / 2) + 1;

    /// <summary>
    /// The embedding rows of <paramref name="frames"/> frames (the processor's <c>_get_feat_extract_output_lengths</c>): the pairs of convolution rows. Every
    /// chunk but the last has an even row count, so the pairs never cross a chunk boundary.
    /// </summary>
    /// <param name="frames">Log-mel frames of a recording (or of whole chunks and the recording's last one).</param>
    public static int OutputRows(int frames) => ConvRows(frames) / 2;

    /// <summary>The frames of each chunk of a recording of <paramref name="frames"/> frames.</summary>
    /// <param name="frames">The recording's log-mel frames.</param>
    public int[] Chunks(int frames)
    {
        var chunks = new int[(frames + ChunkFrames - 1) / ChunkFrames];
        for (int c = 0; c < chunks.Length; c++)
        {
            chunks[c] = Math.Min(ChunkFrames, frames - (c * ChunkFrames));
        }

        return chunks;
    }

    /// <summary>The features [slots · <see cref="SlotFrames"/>, mel bins] time-major of a pass: each chunk's frames at the start of its slot, zeros elsewhere.</summary>
    /// <param name="values">The features [mel bins, <paramref name="stride"/>] channel-major.</param>
    /// <param name="stride">Frames per mel bin in <paramref name="values"/>.</param>
    /// <param name="firstFrame">The frame of <paramref name="values"/> the pass starts at (its first chunk's first frame).</param>
    /// <param name="chunks">The frames of the pass's chunks.</param>
    public float[] FeatureMap(ReadOnlySpan<float> values, int stride, int firstFrame, ReadOnlySpan<int> chunks)
    {
        var map = new float[(long)chunks.Length * SlotFrames * MelBins];
        int at = firstFrame;
        for (int c = 0; c < chunks.Length; c++)
        {
            for (int t = 0; t < chunks[c]; t++)
            {
                long row = ((long)c * SlotFrames) + t;
                for (int m = 0; m < MelBins; m++)
                {
                    map[(row * MelBins) + m] = values[(m * stride) + at + t];
                }
            }

            at += chunks[c];
        }

        return map;
    }

    /// <summary>The f32 [slots · <see cref="SlotFrames"/>, 1] mask of the first convolution's rows: one on each chunk's frames.</summary>
    /// <param name="chunks">The frames of the pass's chunks.</param>
    public float[] ConvMask(ReadOnlySpan<int> chunks)
    {
        var mask = new float[chunks.Length * SlotFrames];
        for (int c = 0; c < chunks.Length; c++)
        {
            mask.AsSpan(c * SlotFrames, chunks[c]).Fill(1f);
        }

        return mask;
    }

    /// <summary>The position-table rows of the convolution rows: 0, 1, … from every slot's start.</summary>
    /// <param name="slots">The pass's chunk count.</param>
    public int[] Positions(int slots)
    {
        var positions = new int[slots * SlotRows];
        for (int i = 0; i < positions.Length; i++)
        {
            positions[i] = i % SlotRows;
        }

        return positions;
    }

    /// <summary>
    /// The attention span (first, count) of every convolution row [rows, 2]: the real rows of its chunk; a row past them (computed from the zeros of the slot)
    /// sees itself alone and is dropped after the pool.
    /// </summary>
    /// <param name="chunks">The frames of the pass's chunks.</param>
    public int[] Spans(ReadOnlySpan<int> chunks)
    {
        var spans = new int[2 * chunks.Length * SlotRows];
        for (int c = 0; c < chunks.Length; c++)
        {
            int first = c * SlotRows;
            int real = ConvRows(chunks[c]);
            for (int i = 0; i < SlotRows; i++)
            {
                bool inside = i < real;
                spans[2 * (first + i)] = inside ? first : first + i;
                spans[(2 * (first + i)) + 1] = inside ? real : 1;
            }
        }

        return spans;
    }
}
