namespace Sharplight.Llm.Serving;

/// <summary>
/// The physical blocks of a paged KV cache with a reference count per block and a content index for prefix caching. A block no
/// sequence holds is free; a free block that still carries a content hash (see <see cref="Publish"/>) is <em>cached</em>: it
/// keeps its rows and can be taken back by <see cref="Retain"/> until <see cref="Allocate"/> reuses it. Free blocks form one
/// queue ordered for eviction: blocks without content first, then cached blocks least recently released first, so releasing a
/// sequence's blocks from its last to its first (as <see cref="KvBlockCache"/> does) evicts its tail before its prefix. Cached blocks
/// marked by <see cref="Keep"/> wait in queues of their own that are evicted only once the lower ones are empty: plainly kept blocks (the
/// window blocks of the prompts, #1259) before firmly kept ones (the window blocks of prompt ends and shared prefixes, #714). Not thread-safe.
/// </summary>
/// <remarks>Batching engine (<see cref="InferenceEngine"/>): moves to Sharplight Server with it (open-core split, #1946); the open sequential engine does not use it.</remarks>
internal sealed class KvBlockPool
{
    private const int None = -1;
    /// <summary>Eviction tier of a free block without a <see cref="Keep"/> mark.</summary>
    private const byte Plain = 0;
    /// <summary>Eviction tier of plainly kept blocks: evicted after the plain ones.</summary>
    private const byte Kept = 1;
    /// <summary>Eviction tier of firmly kept blocks: evicted last.</summary>
    private const byte Firm = 2;
    private readonly int[] _refs;
    private readonly int[] _prev, _next;   // the free queues (doubly linked), head = evicted first
    private readonly bool[] _hashed;
    private readonly byte[] _keep;     // KeepLevel of a published block: its free queue (Keep)
    private readonly byte[] _queue;    // the free queue the block is linked into (a free block only)
    private readonly UInt128[] _hash;
    private readonly Dictionary<UInt128, int> _byHash = [];
    private readonly int[] _heads = [None, None, None], _tails = [None, None, None];   // per KeepLevel
    private int _free, _cached;

    /// <param name="blocks">Number of blocks in the cache.</param>
    public KvBlockPool(int blocks)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(blocks, 1);
        _refs = new int[blocks];
        _prev = new int[blocks];
        _next = new int[blocks];
        _hashed = new bool[blocks];
        _keep = new byte[blocks];
        _queue = new byte[blocks];
        _hash = new UInt128[blocks];
        for (int b = 0; b < blocks; b++)
        {
            Append(b);
        }
    }

    /// <summary>Called with the content hash of a cached block when <see cref="Allocate"/> reuses it.</summary>
    public Action<UInt128>? Evicted { get; set; }

    /// <summary>Blocks in the cache.</summary>
    public int Total => _refs.Length;

    /// <summary>Blocks not held by any sequence (including cached ones).</summary>
    public int Free => _free;

    /// <summary>Free blocks that still hold content found by <see cref="TryFind"/>.</summary>
    public int Cached => _cached;

    /// <summary>Blocks, held or cached, that carry a content hash.</summary>
    public int Indexed => _byHash.Count;

    /// <summary>Cached blocks whose content was dropped to reuse the block.</summary>
    public long Evictions { get; private set; }

    /// <summary>Number of block tables holding <paramref name="block"/>.</summary>
    public int RefCount(int block) => _refs[block];

    /// <summary>Whether <paramref name="block"/> carries a content hash (its full rows must never be rewritten).</summary>
    public bool IsPublished(int block) => _hashed[block];

    /// <summary>The block holding the content <paramref name="hash"/>, held or cached.</summary>
    public bool TryFind(UInt128 hash, out int block) => _byHash.TryGetValue(hash, out block);

    /// <summary>Whether <paramref name="block"/> is marked by <see cref="Keep"/>.</summary>
    public bool IsKept(int block) => _keep[block] != Plain;

    /// <summary>Whether <paramref name="block"/> is marked firmly (<see cref="Keep"/> with <c>firm</c>, not loosened since).</summary>
    public bool IsKeptFirmly(int block) => _keep[block] == Firm;

    /// <summary>
    /// Marks a published block to stay cached long: once free, it is evicted only after every free block without the mark (least recently
    /// released first among the marked ones), and a <paramref name="firm"/> mark only after every plainly marked one too. A mark never
    /// weakens here (see <see cref="Loosen"/>); it lasts until the block's content is dropped. Ignored for unpublished blocks.
    /// </summary>
    public void Keep(int block, bool firm = true)
    {
        byte level = firm ? Firm : Kept;
        if (!_hashed[block] || _keep[block] >= level)
        {
            return;
        }

        _keep[block] = level;
        if (_refs[block] == 0)
        {
            Unlink(block);
            Append(block, level);
        }
    }

    /// <summary>
    /// Turns the firm marks of the free blocks into plain ones, least recently released first, behind the plainly kept blocks that are free
    /// now: the windows an earlier request marked firmly then rank below those of the prompts that run from now on (#1259), and still above
    /// every unmarked block. Blocks sequences hold keep their mark.
    /// </summary>
    public void Loosen()
    {
        while (_heads[Firm] != None)
        {
            int b = _heads[Firm];
            Unlink(b);
            _keep[b] = Kept;
            Append(b, Kept);
        }
    }

    /// <summary>
    /// Takes a free block (reference count 1): one without content first, else the least recently released cached one, blocks marked by
    /// <see cref="Keep"/> last.
    /// </summary>
    /// <exception cref="InvalidOperationException">No block is free.</exception>
    public int Allocate()
    {
        int block = _heads[Plain] != None ? _heads[Plain] : _heads[Kept] != None ? _heads[Kept] : _heads[Firm];
        if (block == None)
        {
            throw new InvalidOperationException("The KV cache has no free block.");
        }

        Unlink(block);
        if (_hashed[block])
        {
            var h = _hash[block];
            _cached--;
            Unpublish(block);
            Evictions++;
            Evicted?.Invoke(h);
        }

        _refs[block] = 1;
        return block;
    }

    /// <summary>Adds a reference to a held block (sharing it with another sequence) or takes back a cached one.</summary>
    /// <exception cref="InvalidOperationException">The block is free and holds no content.</exception>
    public void Retain(int block)
    {
        if (_refs[block] == 0)
        {
            if (!_hashed[block])
            {
                throw new InvalidOperationException($"KV block {block} is not allocated.");
            }

            Unlink(block);
            _cached--;
        }

        _refs[block]++;
    }

    /// <summary>Drops a reference; when none is left the block becomes free (cached, at the back of the queue, if it holds content).</summary>
    /// <exception cref="InvalidOperationException">The block is not held.</exception>
    public void Release(int block)
    {
        if (_refs[block] <= 0)
        {
            throw new InvalidOperationException($"KV block {block} is not allocated.");
        }

        if (--_refs[block] > 0)
        {
            return;
        }

        if (_hashed[block])
        {
            Append(block, _keep[block]);
            _cached++;
        }
        else
        {
            Prepend(block);
        }
    }

    /// <summary>
    /// Names a held, full block by its content hash so later sequences with the same content can share it. A hash already naming
    /// another block keeps that block (the duplicate stays private); a block already named keeps its name.
    /// </summary>
    /// <exception cref="InvalidOperationException">The block is not held.</exception>
    public void Publish(int block, UInt128 hash)
    {
        if (_refs[block] <= 0)
        {
            throw new InvalidOperationException($"KV block {block} is not allocated.");
        }

        if (_hashed[block] || !_byHash.TryAdd(hash, block))
        {
            return;
        }

        _hashed[block] = true;
        _hash[block] = hash;
    }

    /// <summary>Drops a held block's content hash (its rows are about to change).</summary>
    public void Unpublish(int block)
    {
        if (!_hashed[block])
        {
            return;
        }

        _byHash.Remove(_hash[block]);
        _hashed[block] = false;
        _keep[block] = Plain;
    }

    /// <summary>Drops the content hash of every block, held or cached (cached blocks become plain free ones).</summary>
    public void UnpublishAll()
    {
        Array.Clear(_hashed);
        Array.Clear(_keep);
        _byHash.Clear();
        _cached = 0;
        foreach (byte level in (ReadOnlySpan<byte>)[Kept, Firm])
        {
            while (_heads[level] != None)
            {
                int b = _heads[level];
                Unlink(b);
                Prepend(b);
            }
        }
    }

    private void Append(int block, byte level = Plain)
    {
        _queue[block] = level;
        _prev[block] = _tails[level];
        _next[block] = None;
        if (_tails[level] == None)
        {
            _heads[level] = block;
        }
        else
        {
            _next[_tails[level]] = block;
        }

        _tails[level] = block;
        _free++;
    }

    private void Prepend(int block)
    {
        _queue[block] = Plain;
        _next[block] = _heads[Plain];
        _prev[block] = None;
        if (_heads[Plain] == None)
        {
            _tails[Plain] = block;
        }
        else
        {
            _prev[_heads[Plain]] = block;
        }

        _heads[Plain] = block;
        _free++;
    }

    private void Unlink(int block)
    {
        int p = _prev[block], n = _next[block];
        byte level = _queue[block];
        if (p == None)
        {
            _heads[level] = n;
        }
        else
        {
            _next[p] = n;
        }

        if (n == None)
        {
            _tails[level] = p;
        }
        else
        {
            _prev[n] = p;
        }

        _free--;
    }
}
