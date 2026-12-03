namespace Sharplight.Llm.Serving;

/// <summary>Scheduler view of one decoder slot: the tokens its context holds and the sequence using it.</summary>
internal sealed class EngineSlot(int index)
{
    /// <summary>Decoder slot index.</summary>
    public int Index { get; } = index;
    /// <summary>The tokens in the slot's context (kept after a request ends, for prefix reuse).</summary>
    public List<int> Tokens { get; } = [];
    /// <summary>Logical time of the last release (least recently used slots are evicted first).</summary>
    public long LastUsed { get; set; }
    /// <summary>The <see cref="GenerationRequestBase.CachePartition"/> of the request whose context the slot holds.</summary>
    public string? Partition { get; set; }
    /// <summary>The <see cref="GenerationRequestBase.CacheSalt"/> of that request.</summary>
    public string? Salt { get; set; }
    /// <summary>The <see cref="GenerationRequest.PromptContent"/> of that request.</summary>
    public IReadOnlyList<PromptContentKey> Content { get; set; } = [];
    /// <summary>Start of the block hash chain of that request's cache namespace.</summary>
    public UInt128 Seed { get; set; }
    /// <summary>Paged cache with prefix caching: content hashes of the full blocks of <see cref="Tokens"/>, published to the decoder.</summary>
    public List<UInt128> BlockHashes { get; } = [];
    /// <summary>The decoder failed to reset the slot: it must be reset before the next request takes it.</summary>
    public bool NeedsReset { get; set; }
    /// <summary>The sequence running in the slot, or null when idle.</summary>
    public EngineSequence? Active { get; set; }
}
