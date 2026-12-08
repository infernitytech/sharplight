using Sharplight.Graph;

namespace Sharplight.Llm.Serving;

/// <summary>
/// The layout of a paged KV cache as the multi-sequence graph (<see cref="MultiSequence"/>) and the paged attention kernels see it: blocks of
/// <see cref="DefaultBlockSize"/> rows, and for models with sliding-window layers a separate pool of window-sized caches that holds only the
/// blocks a slot's window reaches. These are the sizing rules shared by the planner (<see cref="LlmModel.PlanBatchDecoder"/>, footprint
/// estimates) and the decoders that manage the blocks at run time (Sharplight Server's multi-sequence decoder).
/// </summary>
public static class PagedKvLayout
{
    /// <summary>Default rows per block of a paged cache (a multiple of the attention kernels' key tiles' granularity).</summary>
    public const int DefaultBlockSize = 16;

    /// <summary>
    /// Positions a window-sized cache keeps before a slot's window, so the slot can still be cut back by this many rows below its length at the
    /// start of its last step: a draft head that chains its draft steps rolls back over several steps. Rejected drafts of the step just run
    /// need no margin (the step's window blocks are only trimmed at the next step).
    /// </summary>
    public const int WindowMargin = 64;

    /// <summary>
    /// The window margin of a target decoder (<see cref="WindowMargin"/> when it verifies drafts, else 0): without drafts, a cut below the
    /// window (a new prompt that diverges from the slot's context before its last step) starts the slot over, which attaches the cached
    /// blocks again (#247).
    /// </summary>
    /// <param name="draftTokens">Draft tokens per sequence and step the decoder verifies (0: none).</param>
    public static int WindowMarginFor(int draftTokens) => draftTokens > 0 ? WindowMargin : 0;

    /// <summary>
    /// Rows of each window-sized cache of a paged decoder compiled from <paramref name="graph"/> (<see cref="MultiSequence.WindowedCaches"/>):
    /// enough window blocks for every slot, or for <paramref name="windowSlots"/> of them (<see cref="WindowPoolBlocks"/>), plus the kept window
    /// of a one-slot decoder (<see cref="KeptWindowsFor"/>), or 0 when the graph has no window-sized caches or they would not be smaller than
    /// the pool of <paramref name="kvBlocks"/> blocks.
    /// </summary>
    /// <param name="graph">The single-sequence decoder graph.</param>
    /// <param name="slots">Slots of the decoder.</param>
    /// <param name="maxBatchTokens">Rows per step.</param>
    /// <param name="kvBlocks">Blocks of the main pool.</param>
    /// <param name="blockSize">Rows per block.</param>
    /// <param name="margin">Positions kept before a slot's window (<see cref="WindowMarginFor"/>).</param>
    /// <param name="windowSlots">Slots the window pool is sized for (null: all).</param>
    public static int WindowCacheRows(ComputeGraph graph, int slots, int maxBatchTokens, long kvBlocks, int blockSize = DefaultBlockSize,
        int margin = WindowMargin, int? windowSlots = null)
    {
        ArgumentNullException.ThrowIfNull(graph);
        int windows = WindowPoolSlots(slots, windowSlots) + KeptWindowsFor(slots);
        var (window, caches) = MultiSequence.WindowedCaches(graph);
        if (caches.Count == 0 || blockSize <= 0)
        {
            return 0;
        }

        long blocks = WindowPoolBlocks(windows, blockSize, window, margin, maxBatchTokens);
        return blocks < kvBlocks ? checked((int)blocks * blockSize) : 0;
    }

    /// <summary>
    /// Slots a window pool is sized for: <paramref name="windowSlots"/> within 1 .. <paramref name="slots"/>, or every slot when null or
    /// not positive.
    /// </summary>
    /// <param name="slots">Slots of the decoder.</param>
    /// <param name="windowSlots">Slots asked for, or null.</param>
    public static int WindowPoolSlots(int slots, int? windowSlots) => windowSlots is > 0 ? Math.Min(slots, windowSlots.Value) : slots;

    /// <summary>
    /// Blocks a window pool needs so that it never runs out for <paramref name="slots"/> slots with steps of up to <paramref name="batchTokens"/>
    /// rows: every slot's window and margin, its partly filled block and a copy-on-write block (<see cref="WindowSlotBlocks"/>), plus the new
    /// rows of one step. A pool sized for fewer slots than the decoder has runs out when more sequences than that hold full windows: the
    /// scheduler then admits, schedules and preempts by the free window blocks too (<see cref="IBatchDecoder.KvWindowBlocksFree"/>).
    /// </summary>
    /// <param name="slots">Slots the pool is sized for.</param>
    /// <param name="blockSize">Rows per block.</param>
    /// <param name="window">Keys per query of the window layers.</param>
    /// <param name="margin">Positions kept before a slot's window.</param>
    /// <param name="batchTokens">Rows per step.</param>
    public static int WindowPoolBlocks(int slots, int blockSize, int window, int margin, int batchTokens)
        => slots * WindowSlotBlocks(blockSize, window, margin) + (batchTokens + blockSize - 1) / blockSize;

    /// <summary>
    /// Windows a pool reserves beyond the live windows of <paramref name="decoderSlots"/> slots for kept window blocks: one for a one-slot
    /// decoder (#745), none otherwise. A one-slot pool sized for its live window alone has only one step's rows to spare, so once a reply
    /// longer than the window plus those rows moves the live window past a shared prefix's end, the kept blocks of that end are evicted and
    /// every later prompt sharing the prefix recomputes it. Pools of several slots keep blocks in the windows of idle slots; a pool sized
    /// below its slots stays as asked.
    /// </summary>
    /// <param name="decoderSlots">Slots of the decoder.</param>
    public static int KeptWindowsFor(int decoderSlots) => decoderSlots == 1 ? 1 : 0;

    /// <summary>
    /// Window blocks one slot holds at most between steps (its window and margin, its partly filled block and a copy-on-write block): a pool
    /// sized for <c>n</c> slots (<see cref="WindowPoolBlocks"/>) is <c>n</c> of these plus one step's new rows.
    /// </summary>
    /// <param name="blockSize">Rows per block.</param>
    /// <param name="window">Keys per query of the window layers.</param>
    /// <param name="margin">Positions kept before a slot's window.</param>
    public static int WindowSlotBlocks(int blockSize, int window, int margin) => (window + margin + blockSize - 1) / blockSize + 3;
}
