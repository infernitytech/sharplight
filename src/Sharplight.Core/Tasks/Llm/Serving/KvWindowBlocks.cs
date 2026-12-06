namespace Sharplight.Llm.Serving;

/// <summary>
/// The window part of a <see cref="KvBlockCache"/>: the blocks of the KV caches that only sliding-window attention reads
/// (<see cref="Graph.MultiSequence.Result.WindowStates"/>), kept in a pool of their own and only while a slot's window still reaches
/// them. Logical block j of a slot holds positions [j · block size, (j + 1) · block size) as in the main table; a query at position p
/// reads keys from p − window + 1 on, so blocks wholly before that (less a margin for truncation, e.g. rejected drafts) go back to the
/// pool. A full block is published under the same content hash as the main block at its index, so when it leaves the window it stays
/// cached (evictable) and a later prompt with the same prefix can attach it, like the main blocks. Not thread-safe.
/// </summary>
/// <remarks>Batching engine (<see cref="InferenceEngine"/>): moves to Sharplight Server with it (open-core split, #1946); the open sequential engine does not use it.</remarks>
internal sealed class KvWindowBlocks
{
    private const int None = -1;
    private readonly KvBlockPool _pool;
    private readonly List<int>[] _blocks;
    private readonly int[] _trimmed;   // per slot: logical blocks before this index are known to be dropped
    private readonly int _blocksPerSlot;
    private readonly Func<int, int, int, bool>? _copyKv;

    /// <param name="slots">Slots (rows of the block table).</param>
    /// <param name="blockSize">Tokens per block.</param>
    /// <param name="blocks">Blocks in the window pool.</param>
    /// <param name="blocksPerSlot">Block table columns.</param>
    /// <param name="window">Keys each query sees (its last <paramref name="window"/> positions, itself included).</param>
    /// <param name="margin">Positions kept before the window so a slot can be truncated by this many rows (rejected drafts).</param>
    /// <param name="copyKv">Copies rows of every window cache (first source row, first destination row, rows); null when the device cannot.</param>
    public KvWindowBlocks(int slots, int blockSize, int blocks, int blocksPerSlot, int window, int margin, Func<int, int, int, bool>? copyKv)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(window, 1);
        BlockSize = blockSize;
        Window = window;
        Margin = Math.Max(0, margin);
        _blocksPerSlot = blocksPerSlot;
        _copyKv = copyKv;
        _pool = new KvBlockPool(blocks);
        _blocks = [.. Enumerable.Range(0, slots).Select(_ => new List<int>())];
        _trimmed = new int[slots];
        Table = new int[slots * blocksPerSlot];
        TableDirty = true;
    }

    /// <summary>Tokens per block.</summary>
    public int BlockSize { get; }
    /// <summary>Keys each query sees.</summary>
    public int Window { get; }
    /// <summary>Positions kept before the window (truncation margin).</summary>
    public int Margin { get; }
    /// <summary>Blocks in the window pool.</summary>
    public int Total => _pool.Total;
    /// <summary>Blocks no slot holds (cached ones included).</summary>
    public int Free => _pool.Free;
    /// <summary>The window block table [slots, blocks per slot]; entries outside a slot's window name block 0.</summary>
    public int[] Table { get; }
    /// <summary>Set when <see cref="Table"/> changed; the owner clears it after uploading.</summary>
    public bool TableDirty { get; set; }
    /// <summary>Whether blocks can be copied (copy-on-write of a shared tail, forks).</summary>
    public bool CanCopy => _copyKv is not null;

    /// <summary>
    /// Blocks a window pool needs so that it never runs out for <paramref name="slots"/> slots with steps of up to <paramref name="batchTokens"/>
    /// rows: every slot's window and margin, its partly filled block and a copy-on-write block (<see cref="SlotBlocks"/>), plus the new rows
    /// of one step. A pool sized for fewer slots than the decoder has runs out when more sequences than that hold full windows: the engine
    /// then admits, schedules and preempts by the free window blocks too (<see cref="IBatchDecoder.KvWindowBlocksFree"/>).
    /// </summary>
    public static int PoolBlocks(int slots, int blockSize, int window, int margin, int batchTokens)
        => slots * SlotBlocksFor(blockSize, window, margin) + (batchTokens + blockSize - 1) / blockSize;

    /// <summary>
    /// Windows a pool reserves beyond the live windows of <paramref name="decoderSlots"/> slots for kept window blocks (<see cref="Keep"/>):
    /// one for a one-slot decoder (#745), none otherwise. A one-slot pool sized for its live window alone has only one step's rows to spare,
    /// so once a reply longer than the window plus those rows moves the live window past a shared prefix's end, the kept blocks of that end
    /// are evicted and every later prompt sharing the prefix recomputes it. Pools of several slots keep blocks in the windows of idle slots;
    /// a pool sized below its slots (<c>windowSlots</c>) stays as asked.
    /// </summary>
    public static int KeptWindowsFor(int decoderSlots) => decoderSlots == 1 ? 1 : 0;

    /// <summary>
    /// Window blocks one slot holds at most between steps (its window and margin, its partly filled block and a copy-on-write block): a
    /// pool sized for <c>n</c> slots (<see cref="PoolBlocks"/>) is <c>n</c> of these plus one step's new rows.
    /// </summary>
    public int SlotBlocks => SlotBlocksFor(BlockSize, Window, Margin);

    /// <summary><see cref="SlotBlocks"/> of a pool with these parameters.</summary>
    public static int SlotBlocksFor(int blockSize, int window, int margin) => (window + margin + blockSize - 1) / blockSize + 3;

    /// <summary>
    /// Window blocks a slot of <paramref name="length"/> tokens (already trimmed to its window, <see cref="Trim"/>) must newly take to append
    /// <paramref name="tokens"/>, including the copy of a partly filled block it shares with another slot (<see cref="Unshare"/>).
    /// </summary>
    public int Needed(int slot, long length, int tokens)
        => Math.Max(0, BlocksFor(length + tokens) - _blocks[slot].Count) + (tokens > 0 && SharesTail(slot, length) ? 1 : 0);

    /// <summary>
    /// Whether the slot's context ends inside a held window block that another slot also holds or that is published (kept by a truncation
    /// into it, <see cref="KvBlockCache.Truncate"/>): the slot's next write copies it first.
    /// </summary>
    private bool SharesTail(int slot, long length)
    {
        var list = _blocks[slot];
        long k = length / BlockSize;
        return length % BlockSize != 0 && k < list.Count && list[(int)k] != None && (_pool.RefCount(list[(int)k]) > 1 || _pool.IsPublished(list[(int)k]));
    }

    /// <summary>Window blocks that become free when the slot is reset (those it holds that no other slot holds).</summary>
    public int Releasable(int slot)
    {
        int n = 0;
        foreach (int b in _blocks[slot])
        {
            n += b != None && _pool.RefCount(b) == 1 ? 1 : 0;
        }

        return n;
    }

    /// <summary>The first logical block a query at position <paramref name="position"/> reads.</summary>
    public int FirstRead(long position) => (int)(Math.Max(0, position - Window + 1) / BlockSize);

    /// <summary>The first logical block a slot of <paramref name="length"/> tokens keeps (its next query's window, less the margin).</summary>
    private int FirstKept(long length) => (int)(Math.Max(0, length - Window + 1 - Margin) / BlockSize);

    private int BlocksFor(long tokens) => (int)((tokens + BlockSize - 1) / BlockSize);

    /// <summary>Whether the slot holds every block a query at position <paramref name="length"/> reads (so it can continue from there).</summary>
    public bool Holds(int slot, long length)
    {
        var list = _blocks[slot];
        int end = Math.Min(list.Count, BlocksFor(length));
        for (int j = FirstRead(length); j < end; j++)
        {
            if (list[j] == None)
            {
                return false;
            }
        }

        return end == BlocksFor(length);
    }

    /// <summary>Takes window blocks so the slot holds <paramref name="tokens"/> tokens.</summary>
    /// <exception cref="InvalidOperationException">The window pool has no free block.</exception>
    public void Grow(int slot, long tokens)
    {
        var list = _blocks[slot];
        for (int j = list.Count, n = BlocksFor(tokens); j < n; j++)
        {
            int b = _pool.Allocate();
            list.Add(b);
            Table[slot * _blocksPerSlot + j] = b;
            TableDirty = true;
        }
    }

    /// <summary>Returns the blocks the window of a slot of <paramref name="length"/> tokens no longer reaches (cached when published).</summary>
    public void Trim(int slot, long length)
    {
        var list = _blocks[slot];
        int end = Math.Min(list.Count, FirstKept(length));
        for (int j = _trimmed[slot]; j < end; j++)
        {
            Drop(slot, list, j);
        }

        _trimmed[slot] = Math.Max(_trimmed[slot], end);
    }

    /// <summary>Releases the slot's blocks from logical index <paramref name="keep"/> on.</summary>
    public void Release(int slot, int keep)
    {
        var list = _blocks[slot];
        for (int j = list.Count - 1; j >= keep; j--)
        {
            Drop(slot, list, j);
            list.RemoveAt(j);
        }

        _trimmed[slot] = Math.Min(_trimmed[slot], list.Count);
    }

    private void Drop(int slot, List<int> list, int j)
    {
        if (list[j] == None)
        {
            return;
        }

        _pool.Release(list[j]);
        list[j] = None;
        Table[slot * _blocksPerSlot + j] = 0;
        TableDirty = true;
    }

    /// <summary>Whether an empty slot can share the first <paramref name="blocks"/> blocks of <paramref name="source"/> (their window is held).</summary>
    public bool CanShare(int source, int blocks) => Holds(source, (long)blocks * BlockSize) || blocks == 0;

    /// <summary>Shares the first <paramref name="blocks"/> logical blocks of <paramref name="source"/> that it holds with the empty <paramref name="slot"/>.</summary>
    public void Share(int slot, int source, int blocks)
    {
        var from = _blocks[source];
        var list = _blocks[slot];
        for (int j = 0; j < blocks; j++)
        {
            int b = j < from.Count ? from[j] : None;
            if (b != None)
            {
                _pool.Retain(b);
            }

            list.Add(b);
            Table[slot * _blocksPerSlot + j] = b == None ? 0 : b;
        }

        TableDirty = true;
    }

    /// <summary>Copy-on-write of the window block the slot appends to while another slot holds it (see <see cref="KvBlockCache.Unshare"/>).</summary>
    public bool Unshare(int slot, int length)
    {
        var list = _blocks[slot];
        int k = length / BlockSize;
        if (!SharesTail(slot, length))
        {
            return true;
        }

        int old = list[k];
        int copy = _pool.Allocate();
        if (_copyKv is null || !_copyKv(old * BlockSize, copy * BlockSize, length % BlockSize))
        {
            _pool.Release(copy);
            return false;
        }

        _pool.Release(old);
        list[k] = copy;
        Table[slot * _blocksPerSlot + k] = copy;
        TableDirty = true;
        return true;
    }

    /// <summary>
    /// Whether a slot that attaches cached main blocks <c>start .. start + n</c> (content hashes <paramref name="hashes"/>, from
    /// <paramref name="start"/> on) finds the window blocks its next query reads: those from <paramref name="start"/> on in the cache, the
    /// earlier ones held by <paramref name="slot"/> (assumed held for slot -1).
    /// </summary>
    public bool Reaches(int slot, int start, ReadOnlySpan<UInt128> hashes, int n)
    {
        int end = start + n;
        for (int j = FirstRead((long)end * BlockSize); j < end; j++)
        {
            if (j >= start ? !_pool.TryFind(hashes[j - start], out _) : slot >= 0 && (j >= _blocks[slot].Count || _blocks[slot][j] == None))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Attaches the cached window blocks the slot's next query reads after main blocks <c>start .. start + n</c> were attached.</summary>
    public void Attach(int slot, int start, ReadOnlySpan<UInt128> hashes, int n)
    {
        var list = _blocks[slot];
        int first = FirstRead((long)(start + n) * BlockSize);
        for (int j = start; j < start + n; j++)
        {
            int b = None;
            if (j >= first && _pool.TryFind(hashes[j - start], out b))
            {
                _pool.Retain(b);
            }
            else
            {
                b = None;
            }

            list.Add(b);
            Table[slot * _blocksPerSlot + j] = b == None ? 0 : b;
        }

        TableDirty = true;
    }

    /// <summary>
    /// Marks the slot's held window blocks that a continuation at any block boundary in [<paramref name="from"/>, <paramref name="to"/>]
    /// reads (<see cref="KvBlockPool.Keep"/>): once trimmed they stay cached after the unmarked cached window blocks (<paramref name="firm"/>:
    /// after the plainly marked ones too), so a later prompt that shares the context up to such a boundary still finds its window
    /// (<see cref="Reaches"/>) when its own context went on far beyond it.
    /// </summary>
    public void Keep(int slot, long from, long to, bool firm = true)
    {
        long first = (Math.Max(0, from) + BlockSize - 1) / BlockSize;
        long last = Math.Max(0, to) / BlockSize;
        if (first < 1)
        {
            first = 1;
        }

        if (first > last)
        {
            return;
        }

        var list = _blocks[slot];
        for (int j = FirstRead(first * BlockSize), end = (int)Math.Min(last, list.Count); j < end; j++)
        {
            if (list[j] != None)
            {
                _pool.Keep(list[j], firm);
            }
        }
    }

    /// <summary>Turns the firm marks of the cached window blocks into plain ones (<see cref="KvBlockPool.Loosen"/>).</summary>
    public void Loosen() => _pool.Loosen();

    /// <summary>Forgets all published content (see <see cref="KvBlockCache.DropPublished"/>).</summary>
    public void DropPublished() => _pool.UnpublishAll();

    /// <summary>Publishes the slot's held window blocks <paramref name="first"/> .. under the main blocks' hashes.</summary>
    public void Publish(int slot, int first, ReadOnlySpan<UInt128> hashes)
    {
        var list = _blocks[slot];
        for (int j = 0; j < hashes.Length && first + j < list.Count; j++)
        {
            if (list[first + j] != None)
            {
                _pool.Publish(list[first + j], hashes[j]);
            }
        }
    }
}
