using System.Runtime.InteropServices;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// Cache slots of one size (<see cref="DiskExpertTensor.SlotBytes"/>) in one page-aligned allocation. Eviction takes only slots that no pass
/// holds and no read fills. By default it is frequency-aware (<see cref="ExpertCachePolicy.Frequency"/>): the expert with the fewest uses goes
/// first, counted over every pass (also before it was last read, <see cref="DiskExpertTensor.Frequency"/>) and halved every
/// <see cref="AgeFactor"/> x <see cref="Count"/> uses, the least recently used among equals; an expert routing picks rarely is then the next to
/// go after it was read, which is how a newcomer is kept from displacing the experts decode keeps reusing (on a Qwen3.6-35B-A3B text trace with
/// 8 % of the experts cached: 58 % hits against the segmented LRU's 51 %, benchmarks section 138). <see cref="ExpertCachePolicy.SegmentedLru"/>
/// (<c>SHARPLIGHT_EXPERT_CACHE_POLICY=slru</c>) keeps round 6's segmented LRU: experts used at least twice since they were read are protected
/// (up to <see cref="ProtectedShare"/> of the slots), the least recently used of the others goes first. Not thread-safe: the
/// <see cref="ExpertStore"/> lock guards it.
/// </summary>
internal sealed unsafe class ExpertSlotPool : IDisposable
{
    /// <summary>Most of the slots the protected segment may hold before its least recently used expert is evicted instead.</summary>
    private const double ProtectedShare = 0.8;

    /// <summary>Uses per slot after which every frequency of the pool's experts is halved (4 was best of 2-64 in the trace replays).</summary>
    private const int AgeFactor = 4;

    private readonly List<DiskExpertTensor> _tensors = [];
    private long _usesSinceAging;
    private readonly Slot[] _slots;
    private readonly Stack<int> _free = new();

    /// <summary>The state of one slot.</summary>
    internal struct Slot
    {
        /// <summary>The tensor whose expert the slot holds, or null.</summary>
        public DiskExpertTensor? Tensor;
        /// <summary>The expert.</summary>
        public int Expert;
        /// <summary>Passes holding the slot (<see cref="ExpertStore.Acquire"/> until <see cref="ExpertStore.Release"/>).</summary>
        public int Pins;
        /// <summary>The store's clock at the last use.</summary>
        public long LastUse;
        /// <summary>Passes that used the expert since it was read (0 for a prefetch nobody used yet).</summary>
        public int Uses;
        /// <summary>The batch filling the slot, or null once it is filled.</summary>
        public ExpertReadBatch? Loading;
        /// <summary>
        /// Whether a next-layer prediction read the expert (<see cref="ExpertStore.Predict"/>) for a pass that has not run yet: the slot is
        /// not evicted until the predicted layer's next pass of this weight, which uses it or lets it go.
        /// </summary>
        public bool Predicted;
    }

    public ExpertSlotPool(long slotBytes, int count, ExpertCachePolicy policy = ExpertCachePolicy.Frequency)
    {
        Policy = policy;
        SlotBytes = slotBytes;
        Count = count;
        Arena = (byte*)NativeMemory.AlignedAlloc((nuint)(slotBytes * count), ExpertFileHandle.DirectAlignment);
        Commit();
        _slots = new Slot[count];
        for (int i = count - 1; i >= 0; i--)
        {
            _free.Push(i);
        }
    }

    /// <summary>
    /// Touches every page of the arena once, on all cores: the memory is committed at load (a host that cannot hold the cache fails there, not
    /// in a pass), and direct reads into it later do not stop for page faults (first reads into fresh pages ran at ~1 GB/s instead of the disk's 7).
    /// </summary>
    private void Commit()
    {
        const long Chunk = 64L << 20;
        long bytes = SlotBytes * Count;
        byte* arena = Arena;
        Parallel.For(0, (bytes + Chunk - 1) / Chunk, i => new Span<byte>(arena + i * Chunk, (int)Math.Min(Chunk, bytes - i * Chunk)).Clear());
    }

    /// <summary>How the pool picks the expert to evict.</summary>
    public ExpertCachePolicy Policy { get; }

    /// <summary>Makes a tensor's experts part of the pool's aging (<see cref="CountUse"/>).</summary>
    public void Track(DiskExpertTensor tensor)
    {
        if (!_tensors.Contains(tensor))
        {
            _tensors.Add(tensor);
        }
    }

    /// <summary>
    /// Counts one pass's use of an expert (a pass that holds it, or a read ahead for one): its frequency grows by one, and every
    /// <see cref="AgeFactor"/> x <see cref="Count"/> uses all frequencies of the pool's experts are halved, so that the counts follow what
    /// routing picks now rather than what it picked long ago.
    /// </summary>
    public void CountUse(DiskExpertTensor tensor, int expert)
    {
        ref int frequency = ref tensor.Frequency[expert];
        frequency = frequency == int.MaxValue ? frequency : frequency + 1;
        if (++_usesSinceAging < (long)AgeFactor * Count)
        {
            return;
        }

        _usesSinceAging = 0;
        foreach (var t in _tensors)
        {
            var counts = t.Frequency;
            for (int i = 0; i < counts.Length; i++)
            {
                counts[i] >>= 1;
            }
        }
    }

    /// <summary>Bytes per slot.</summary>
    public long SlotBytes { get; }

    /// <summary>Slots in the pool.</summary>
    public int Count { get; }

    /// <summary>The first slot's memory.</summary>
    public byte* Arena { get; private set; }

    /// <summary>Bytes held.</summary>
    public long Bytes => SlotBytes * Count;

    /// <summary>The slot's state.</summary>
    public ref Slot this[int slot] => ref _slots[slot];

    /// <summary>The first byte of a slot.</summary>
    public byte* Address(int slot) => Arena + slot * SlotBytes;

    /// <summary>
    /// A slot to fill: a free one, else the least frequently (or recently) used one that is neither held nor being filled nor waiting for its
    /// predicted pass (its expert forgotten), or -1 when every slot is.
    /// </summary>
    /// <param name="evicted">Whether a cached expert was evicted.</param>
    public int Take(out bool evicted)
    {
        evicted = false;
        if (_free.Count > 0)
        {
            return _free.Pop();
        }

        int best = -1;
        long oldest = long.MaxValue;
        int bestProbation = -1;
        long oldestProbation = long.MaxValue;
        int bestProtected = -1;
        long oldestProtected = long.MaxValue;
        int protectedCount = 0;
        for (int i = 0; i < _slots.Length; i++)
        {
            ref var s = ref _slots[i];
            if (s.Loading is { IsCompleted: true } done)
            {
                // A prefetch that no pass waited for: filled, or failed (then its expert is forgotten and the slot is the first to take).
                s.Loading = null;
                if (done.IsFaulted && s.Pins == 0)
                {
                    if (s.Tensor is { } failed)
                    {
                        failed.SlotOf[s.Expert] = -1;
                    }

                    s = default;
                    s.LastUse = long.MinValue;
                }
            }

            bool protectedSlot = s.Uses >= 2;
            protectedCount += protectedSlot ? 1 : 0;
            if (s.Pins != 0 || s.Loading is not null || s.Predicted)
            {
                continue;
            }

            if (s.LastUse < oldest)
            {
                oldest = s.LastUse;
                best = i;
            }

            if (protectedSlot && s.LastUse < oldestProtected)
            {
                oldestProtected = s.LastUse;
                bestProtected = i;
            }
            else if (!protectedSlot && s.LastUse < oldestProbation)
            {
                oldestProbation = s.LastUse;
                bestProbation = i;
            }
        }

        if (best >= 0 && Policy == ExpertCachePolicy.SegmentedLru)
        {
            bool overfull = protectedCount > ProtectedShare * _slots.Length;
            best = overfull && bestProtected >= 0 ? bestProtected : bestProbation >= 0 ? bestProbation : best;
        }
        else if (best >= 0)
        {
            best = LeastFrequent();
        }

        if (best >= 0)
        {
            ref var victim = ref _slots[best];
            if (victim.Tensor is { } tensor)
            {
                tensor.SlotOf[victim.Expert] = -1;
                evicted = true;
            }

            victim = default;
        }

        return best;
    }

    /// <summary>
    /// Slots <see cref="Take"/> could hand out now: free ones and those that no pass holds, no read still fills and no prediction waits for.
    /// </summary>
    public int Takeable()
    {
        int count = 0;
        foreach (ref var s in _slots.AsSpan())
        {
            count += s.Tensor is null || (s.Pins == 0 && !s.Predicted && s.Loading is null or { IsCompleted: true }) ? 1 : 0;
        }

        return count;
    }

    /// <summary>What holds the slots, for an error message: held, being read and waiting for a predicted pass, per weight.</summary>
    public string Describe()
    {
        var held = new Dictionary<string, (int Pinned, int Loading, int Predicted)>(StringComparer.Ordinal);
        foreach (var s in _slots)
        {
            if (s.Tensor is not { } t)
            {
                continue;
            }

            var (pinned, loading, predicted) = held.GetValueOrDefault(t.Name);
            held[t.Name] = (pinned + (s.Pins > 0 ? 1 : 0), loading + (s.Loading is { IsCompleted: false } ? 1 : 0), predicted + (s.Predicted ? 1 : 0));
        }

        return string.Join(", ", held.Where(h => h.Value != default)
            .Select(h => $"{h.Key}: {h.Value.Pinned} held, {h.Value.Loading} being read, {h.Value.Predicted} predicted"));
    }

    /// <summary>The slot no pass holds and no read fills whose expert has the lowest frequency, the least recently used among equals.</summary>
    private int LeastFrequent()
    {
        int best = -1;
        int fewest = int.MaxValue;
        long oldest = long.MaxValue;
        for (int i = 0; i < _slots.Length; i++)
        {
            ref var s = ref _slots[i];
            if (s.Pins != 0 || s.Loading is not null || s.Predicted)
            {
                continue;
            }

            int frequency = s.Tensor is { } t ? t.Frequency[s.Expert] : -1;
            if (frequency < fewest || (frequency == fewest && s.LastUse < oldest))
            {
                best = i;
                fewest = frequency;
                oldest = s.LastUse;
            }
        }

        return best;
    }

    /// <summary>Forgets a slot's expert (a failed read) and returns the slot to the free list.</summary>
    public void Forget(int slot)
    {
        ref var s = ref _slots[slot];
        if (s.Tensor is { } tensor)
        {
            tensor.SlotOf[s.Expert] = -1;
        }

        s = default;
        _free.Push(slot);
    }

    /// <summary>Waits for every read still filling a slot (before the pool is freed).</summary>
    public void WaitForReads()
    {
        foreach (var s in _slots)
        {
            if (s.Loading is { } batch)
            {
                try
                {
                    batch.Wait();
                }
                catch (IOException)
                {
                    // The pool goes away; its contents do not matter any more.
                }
            }
        }
    }

    /// <summary>Whether a pass holds a slot.</summary>
    public bool AnyPinned => _slots.Any(s => s.Pins > 0);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Arena != null)
        {
            NativeMemory.AlignedFree(Arena);
            Arena = null;
        }
    }
}
