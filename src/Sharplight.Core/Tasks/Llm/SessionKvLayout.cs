using Sharplight.Graph;

namespace Sharplight.Llm;

/// <summary>
/// Window-sized KV caches for a single-sequence session (<see cref="Runtime.DeviceFeatures.WindowKv"/>): the session's graph is the
/// one-slot paged form of the decode graph (<see cref="MultiSequence.Transform(ComputeGraph, int, int, int, int, int, int)"/>), so the
/// caches only sliding-window attention reads (<see cref="MultiSequence.WindowedCaches"/>) keep a ring of <see cref="WindowRows"/>
/// rows instead of a row per position. Both block tables are fixed: the full caches map position p to row p (identity), the window
/// caches map block b to block b mod (<see cref="WindowRows"/> / <see cref="BlockSize"/>), so a window row is reused once every query
/// that can see it has run. The ring holds every position one pass can see (the window before its first row and its own rows), so a
/// session that appends computes exactly what full-length caches compute; the paged kernels are the ones the serving decoder runs.
/// Dropping the end of a context (<see cref="InferenceSession.Truncate"/>) is exact only while the ring still holds the window before the
/// cut: position q's row is overwritten when position q + <see cref="WindowRows"/> is written.
/// </summary>
internal sealed class SessionKvLayout
{
    /// <summary>Rows per block of both tables.</summary>
    public int BlockSize { get; }

    /// <summary>Columns of each block table (the context in blocks).</summary>
    public int BlocksPerSlot { get; }

    /// <summary>Keys a window layer's query sees.</summary>
    public int Window { get; }

    /// <summary>Rows of each window-sized cache (whole blocks); 0 when every cache has a row per position.</summary>
    public int WindowRows { get; }

    /// <summary>Rows of each full cache (the context rounded up to whole blocks).</summary>
    public long CacheRows => (long)BlocksPerSlot * BlockSize;

    /// <summary>
    /// Whether every state of the graph is a window-sized cache (no full cache, no recurrent state): positions <c>p</c> and <c>p − k ·</c>
    /// <see cref="WindowRows"/> then address the same rows, so a session may move its cache positions back by whole rings and run without end
    /// (<see cref="InferenceSession.WrapsCachePositions"/>).
    /// </summary>
    public bool WindowOnly { get; }

    private SessionKvLayout(int blockSize, int blocksPerSlot, int window, int windowRows, bool windowOnly = false)
    {
        BlockSize = blockSize;
        BlocksPerSlot = blocksPerSlot;
        Window = window;
        WindowRows = windowRows;
        WindowOnly = windowOnly && windowRows > 0;
    }

    /// <summary>
    /// The layout of a session over <paramref name="graph"/> with a context of <paramref name="contextLength"/> rows and passes of up to
    /// <paramref name="maxTokens"/> rows, or null when the graph has no window-sized caches, a ring would hold more than half the context,
    /// or the graph has no multi-sequence form.
    /// </summary>
    public static SessionKvLayout? For(ComputeGraph graph, int contextLength, int maxTokens, int blockSize)
    {
        if (blockSize <= 0 || contextLength <= 0 || !MultiSequence.IsSupported(graph, out _))
        {
            return null;
        }

        var (window, caches) = MultiSequence.WindowedCaches(graph);
        if (caches.Count == 0)
        {
            return null;
        }

        int blocksPerSlot = (contextLength + blockSize - 1) / blockSize;
        int ringBlocks = RingBlocks(window, Math.Min(maxTokens, contextLength), blockSize);
        // The one-slot paged form costs ~2 % of a decode step on CUDA (Gemma 4 31B: 26.13 → 26.68 GPU ms at 512 positions), so it is
        // used where the ring at most halves the window layers' caches.
        bool windowOnly = graph.States.All(v => caches.Contains(v.State!));
        return ringBlocks * 2 <= blocksPerSlot ? new SessionKvLayout(blockSize, blocksPerSlot, window, ringBlocks * blockSize, windowOnly) : null;
    }

    /// <summary>
    /// The one-slot paged form of a session over a context of <paramref name="contextLength"/> rows with a row per position in every cache
    /// (no ring): the reference the window-sized layout is checked against (same kernels, so the same results bit for bit).
    /// </summary>
    internal static SessionKvLayout FullLength(int contextLength, int blockSize) => new(blockSize, (contextLength + blockSize - 1) / blockSize, 0, 0);

    /// <summary>
    /// Blocks of a ring that holds every position one pass of <paramref name="rows"/> rows reads or writes: a pass starting at position p
    /// touches positions [p − window + 1, p + rows − 1], window + rows − 1 positions over at most one partial block at each end.
    /// </summary>
    internal static int RingBlocks(int window, int rows, int blockSize) => (window + rows - 1 + blockSize - 1) / blockSize + 1;

    /// <summary>The full caches' block table [1, <see cref="BlocksPerSlot"/>]: block b is row block b.</summary>
    public int[] BlockTable() => [.. Enumerable.Range(0, BlocksPerSlot)];

    /// <summary>The window caches' block table [1, <see cref="BlocksPerSlot"/>]: block b is ring block b mod (window rows / block size).</summary>
    public int[] WindowBlockTable()
    {
        int ring = WindowRows / BlockSize;
        return [.. Enumerable.Range(0, BlocksPerSlot).Select(b => b % ring)];
    }

    /// <summary>Transforms <paramref name="graph"/> into the session's one-slot paged form with window-sized caches.</summary>
    public MultiSequence.Result Transform(ComputeGraph graph) => MultiSequence.Transform(graph, 1, BlockSize, BlocksPerSlot, 0, 0, WindowRows);
}
