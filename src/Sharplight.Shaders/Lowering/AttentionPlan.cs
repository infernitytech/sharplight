using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>Operands, dimensions and kernel macros of one Attention / CachedAttention node being lowered.</summary>
internal sealed class AttentionPlan
{
    /// <summary>The attention node.</summary>
    public required Node Node { get; init; }

    /// <summary>True for bidirectional "Attention" over plain K/V tensors; false for attention over a KV cache.</summary>
    public required bool Full { get; init; }

    /// <summary>Queries [rows, HQ, D] with a contiguous innermost axis.</summary>
    public required TensorRef Q { get; init; }

    /// <summary>Keys [positions, HKV, D].</summary>
    public required TensorRef K { get; init; }

    /// <summary>Values [positions, HKV, DV].</summary>
    public required TensorRef V { get; init; }

    /// <summary>The attention output [rows, HQ, DV].</summary>
    public required TensorRef Output { get; init; }

    /// <summary>Optional per-head attention sinks [HQ] (f32).</summary>
    public TensorRef? Sinks { get; init; }

    /// <summary>Multi-sequence form: cache row of each sequence slot.</summary>
    public TensorRef? Seq { get; init; }

    /// <summary>Multi-sequence form: runs table of (first row, count) per sequence.</summary>
    public TensorRef? Runs { get; init; }
    /// <summary>Paged cache: the block table [slots, blocks per slot] (null for a contiguous cache).</summary>
    public TensorRef? Pages { get; init; }

    /// <summary>Query-conditioned relative position bias [T, HQ, E] (attribute <c>relative_bias</c> = E), or null.</summary>
    public TensorRef? RelativeBias { get; init; }

    /// <summary>Learned relative position bias by distance, f32 [HQ · (2R + 1)] (attribute <c>position_bias</c>, a constant buffer), or null.</summary>
    public TensorRef? PositionBias { get; init; }

    /// <summary>
    /// "Attention" with a disentangled relative bias (DeBERTa, see <see cref="DisentangledAttention"/>): f32 [T, HQ, 2W] c2p | p2c rows, or null.
    /// </summary>
    public TensorRef? Disentangled { get; init; }

    /// <summary>The column table of <see cref="Disentangled"/> per clamped distance, i32 [2R + 1] (a constant buffer), or null.</summary>
    public TensorRef? DisentangledIndex { get; init; }

    /// <summary>Sparse attention: the key positions each query row attends, i32 [rows, K] (entries below 0 are skipped).</summary>
    public TensorRef? Selection { get; init; }

    /// <summary>Compressed cache of a compressed attention (entries of pooled windows joining the softmax); null otherwise.</summary>
    public TensorRef? Compressed { get; init; }

    /// <summary>
    /// Cached attention with attribute <c>lookahead</c>: i32 [A], rows of the pass each query row also sees after its own (A = 1: none); the
    /// kernels with <c>LOOKAHEAD</c> (the per-(head, query) kernel, <c>fa</c>, <c>fe</c>, the native CUDA prefill kernel) read it.
    /// </summary>
    public TensorRef? Lookahead { get; init; }

    /// <summary>"Attention" with i32 spans: the key range each query may see.</summary>
    public TensorRef? Spans { get; init; }

    /// <summary>"Attention" with an additive f32 score mask ([rows, key rows], or [key rows] for every query).</summary>
    public TensorRef? Mask { get; init; }

    /// <summary>Batched "Attention": query rows per sequence (0 when not batched).</summary>
    public long SequenceRows { get; init; }

    /// <summary>"Attention" over the keys of another sequence (cross-attention): the key row count is a kernel parameter.</summary>
    public bool Cross { get; init; }

    /// <summary>
    /// Byte offset of <c>fm</c>'s f16 query copy (<see cref="Frag8TensorQueries.DeviceF16"/>) in the launch's scratch, behind the split partials
    /// that share it; set by <c>GraphLowerer.Frag8FlashQueryScratch</c> before the kernel variants are built.
    /// </summary>
    public long Frag8QueryOffset { get; set; }

    /// <summary>Byte offsets of <c>fm</c>'s f16 copy of a quantized cache (K rows, then V rows) in the launch's scratch; set by <c>GraphLowerer.Frag8FlashKvScratch</c>.</summary>
    public long Frag8KvOffset { get; set; }

    /// <inheritdoc cref="Frag8KvOffset"/>
    public long Frag8ValueOffset { get; set; }

    /// <summary>Query heads.</summary>
    public required long HQ { get; init; }

    /// <summary>Key/value heads.</summary>
    public required long HKV { get; init; }

    /// <summary>Query/key head size.</summary>
    public required long D { get; init; }

    /// <summary>Value head size.</summary>
    public required long DV { get; init; }

    /// <summary>Kernel macros shared by every attention kernel.</summary>
    public required Dictionary<string, string> Macros { get; init; }

    /// <summary>
    /// Causal attention with split-K decoding: rows of a step from which flash attention takes the launch (<c>GraphLowerer.FlashRowsFor</c>);
    /// 0 = its general rule (<c>GraphLowerer.FlashWhen</c>).
    /// </summary>
    public long FlashRows { get; set; }

    /// <summary>
    /// A copy of this sparse plan as dense causal attention: no selection, <paramref name="macros"/> in place of its own (#2849, steps whose
    /// selections hold every visible position).
    /// </summary>
    /// <param name="macros">The copy's kernel macros (without a selection).</param>
    public AttentionPlan WithoutSelection(Dictionary<string, string> macros) => new()
    {
        Node = Node, Full = Full, Q = Q, K = K, V = V, Output = Output, Sinks = Sinks, Seq = Seq, Runs = Runs, Pages = Pages,
        RelativeBias = RelativeBias, PositionBias = PositionBias, Disentangled = Disentangled, DisentangledIndex = DisentangledIndex,
        Selection = null, Compressed = Compressed, Lookahead = Lookahead, Spans = Spans, Mask = Mask, SequenceRows = SequenceRows,
        Cross = Cross, HQ = HQ, HKV = HKV, D = D, DV = DV, Macros = macros,
    };

    /// <summary>
    /// A copy of this plan with <paramref name="lookahead"/> and <paramref name="macros"/> in place of its own (the per-launch scratch offsets
    /// and <see cref="FlashRows"/> start over).
    /// </summary>
    /// <param name="lookahead">The lookahead input of the copy, or null for a plan whose passes have no rows that look ahead.</param>
    /// <param name="macros">The copy's kernel macros.</param>
    public AttentionPlan With(TensorRef? lookahead, Dictionary<string, string> macros) => new()
    {
        Node = Node, Full = Full, Q = Q, K = K, V = V, Output = Output, Sinks = Sinks, Seq = Seq, Runs = Runs, Pages = Pages,
        RelativeBias = RelativeBias, PositionBias = PositionBias, Disentangled = Disentangled, DisentangledIndex = DisentangledIndex,
        Selection = Selection, Compressed = Compressed, Lookahead = lookahead, Spans = Spans, Mask = Mask, SequenceRows = SequenceRows,
        Cross = Cross, HQ = HQ, HKV = HKV, D = D, DV = DV, Macros = macros,
    };

    /// <summary>A copy of this plan reading its queries from <paramref name="q"/> with <paramref name="macros"/> (<see cref="FlashRows"/> kept).</summary>
    /// <param name="q">The queries of the copy.</param>
    /// <param name="macros">The copy's kernel macros.</param>
    public AttentionPlan WithQuery(TensorRef q, Dictionary<string, string> macros) => new()
    {
        Node = Node, Full = Full, Q = q, K = K, V = V, Output = Output, Sinks = Sinks, Seq = Seq, Runs = Runs, Pages = Pages,
        RelativeBias = RelativeBias, PositionBias = PositionBias, Disentangled = Disentangled, DisentangledIndex = DisentangledIndex,
        Selection = Selection, Compressed = Compressed, Lookahead = Lookahead, Spans = Spans, Mask = Mask, SequenceRows = SequenceRows,
        Cross = Cross, HQ = HQ, HKV = HKV, D = D, DV = DV, Macros = macros, FlashRows = FlashRows,
    };
}
