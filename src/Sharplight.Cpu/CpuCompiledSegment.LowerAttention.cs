using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

// Transformer ops: rotary embedding, KV-cache writes and attention.
internal sealed unsafe partial class CpuCompiledSegment
{
    private void LowerRope(Node n)
    {
        var a = n.Attributes;
        var ins = n.Inputs;
        var x = RowContig(RefF32(ins[0]));
        var positions = Ref(ins[1]);
        TRef? frequencyFactors = ins.Length > 2 ? RefF32(ins[2]) : null;
        var y = NewDense(n.Output);
        var rope = new RopeOp(
            x, positions, frequencyFactors, y, a.Get("dims", 0), a.Get("base", 10000f), a.Get("style", "neox"),
            IntArray(a, "sections"), a.Get("interleaved", false), a.Get("sections_per_element", false), a.Get("freq_scale", 1f), a.Get("attn_factor", 1f));
        AddStep(rope, Touched(x, positions, frequencyFactors, y));
        _refs[n.Output] = y;
    }

    /// <summary>Writes new K/V rows into the cache state; produces no value (the cache is a state tensor).</summary>
    private void LowerCacheWrite(Node n)
    {
        var a = n.Attributes;
        var ins = n.Inputs;
        var cache = Ref(ins[0]);
        var x = RowContig(RefF32(ins[1]));
        if (ins.Length > 2)
        {
            var rows = Dense(Ref(ins[2]));
            var table = ins.Length > 3 ? Dense(Ref(ins[3])) : null;
            var pages = table is null ? null : new KvPages(table, a.Get("block_size", 0L));
            AddStep(new CacheWriteOp(cache, x, a.Get("offset", WellKnown.PastScalar), rows, (int)a.Get("slots", 1L), pages, a.Get("compression", 1L),
                ins[0].State?.KvScale ?? 1f), Touched(cache, x, rows, table));
            return;
        }

        AddStep(new CacheWriteOp(cache, x, a.Get("offset", WellKnown.PastScalar), compression: a.Get("compression", 1L), kvScale: ins[0].State?.KvScale ?? 1f),
            cache, x);
    }

    private void LowerCachedAttention(Node n)
    {
        var a = n.Attributes;
        var ins = n.Inputs;
        var q = RowContig(Ref(ins[0]));
        var k = Ref(ins[1]);
        var v = Ref(ins[2]);
        var y = NewDense(n.Output);
        bool hasSinks = a.Get("sinks", false);
        bool hasSelection = a.Get("selection", false);
        long compression = a.Get("compression", 1L);
        TRef? sinks = hasSinks ? Ref(ins[3]) : null;
        TRef? compressed = a.Has("compression") ? Ref(ins[3 + (hasSinks ? 1 : 0)]) : null;
        int relativeExtent = a.Get("relative_bias", 0);
        // inputs: q, k, v, [sinks], [compressed cache], [selection], [relative bias], [lookahead], [rows, runs, [block table]]
        int extra = (hasSinks ? 1 : 0) + (compressed is null ? 0 : 1) + (hasSelection ? 1 : 0);
        TRef? selection = hasSelection ? Dense(Ref(ins[2 + extra])) : null;
        TRef? relativeBias = null;
        if (relativeExtent > 0)
        {
            extra++;
            relativeBias = Dense(RefF32(ins[2 + extra]));
        }

        TRef? lookahead = null;
        if (a.Get("lookahead", false))
        {
            extra++;
            lookahead = Dense(Ref(ins[2 + extra]));
        }

        TRef? rows = ins.Length > 3 + extra ? Dense(Ref(ins[3 + extra])) : null;
        TRef? table = ins.Length > 5 + extra ? Dense(Ref(ins[5 + extra])) : null;
        bool rowWindow = a.Get(StandardOps.RowWindowAttribute, false);
        TRef? runs = rowWindow && rows is not null ? Dense(Ref(ins[4 + extra])) : null;
        var attention = new AttentionOp(
            q, k, v, null, y, a.Get("scale", 1f), a.Get("offset", WellKnown.PastScalar), a.Get("causal", true), a.Get("window", 0), a.Get("softcap", 0f),
            rows, (int)a.Get("slots", 1L), sinks, valueDims: (int)a.Get("v_dims", 0L), chunk: a.Get("chunk", 0),
            alibiSlopes: a.Get<float[]?>("alibi_slopes", null), pages: table is null ? null : new KvPages(table, a.Get("block_size", 0L)),
            positionBias: a.Get<float[]?>("position_bias", null), positionBiasRange: a.Get("position_bias_range", 0), selection: selection,
            compressed: compressed is null ? null : new CompressedKv(compressed, compression), relativeBias: relativeBias, relativeExtent: relativeExtent,
            lookahead: lookahead, lookaheadBlock: a.Get("lookahead_block", false), runs: runs, rowWindow: rowWindow,
            keyScale: ins[1].State?.KvScale ?? 1f, valueScale: ins[2].State?.KvScale ?? 1f);
        AddStep(attention, Touched(q, k, v, sinks, compressed, selection, relativeBias, lookahead, rows, runs, table, y));
        _refs[n.Output] = y;
    }

    /// <summary>Lightning-indexer key selection: q, key cache, [head weights], [position gate], [pool norm], [rows, runs, [block table]].</summary>
    private void LowerIndexerTopK(Node n)
    {
        var a = n.Attributes;
        var ins = n.Inputs;
        var selection = IndexerSelection.From(a);
        var q = RowContig(Ref(ins[0]));
        var keys = Ref(ins[1]);
        TRef? weights = selection.PerHead ? null : RowContig(Ref(ins[2]));
        TRef? poolGate = selection.Pooled ? RowContig(RefF32(ins[selection.PoolGateInput])) : null;
        TRef? poolNorm = selection.CompleteGroups && selection.PoolNormEps > 0f ? RowContig(RefF32(ins[selection.PoolNormInput])) : null;
        TRef? candidates = selection.CandidateGroup > 0 ? Ref(ins[selection.CandidateInput]) : null;
        TRef? positions = selection.PoolRopePositions ? Ref(ins[selection.PositionInput]) : null;
        var y = NewDense(n.Output);
        int tables = selection.TableInput;
        TRef? rows = ins.Length > tables ? Dense(Ref(ins[tables])) : null;
        TRef? table = ins.Length > tables + 2 ? Dense(Ref(ins[tables + 2])) : null;
        long compression = a.Get("compression", 1L);
        var select = new IndexerTopKOp(q, keys, weights, poolGate, poolNorm, y, selection, a.Get("offset", WellKnown.PastScalar), rows, (int)a.Get("slots", 1L),
            table is null ? null : new KvPages(table, a.Get("block_size", 0L), compression), compression, candidates, positions);
        AddStep(select, Touched(q, keys, weights, poolGate, poolNorm, candidates, positions, rows, table, y));
        _refs[n.Output] = y;
    }

    /// <summary>
    /// Attention over full K/V; the optional fourth input is either an f32 mask ([T, S] or one row for all queries) or i32 per-row
    /// [start, end) spans. <c>sequence_rows</c> / <c>sequence_keys</c> select the batched form. With <c>disentangled_index</c> the last input is
    /// the disentangled relative bias (DeBERTa's c2p / p2c terms).
    /// </summary>
    private void LowerAttention(Node n)
    {
        var a = n.Attributes;
        var ins = n.Inputs;
        var q = RowContig(Ref(ins[0]));
        var k = RowContig(Ref(ins[1]));
        var v = RowContig(Ref(ins[2]));
        int[]? disentangledIndex = DisentangledAttention.Index(n) is { } index ? [.. index.Select(c => (int)c)] : null;
        int optional = DisentangledAttention.LeadingInputs(n);   // inputs before the disentangled bias
        TRef? disentangled = disentangledIndex is null ? null : Dense(RefF32(ins[^1]));
        bool hasSpans = optional > 3 && ins[3].Type == DataType.I32;
        TRef? extra = optional > 3 ? hasSpans ? Dense(Ref(ins[3])) : Ref(ins[3]) : null;
        var y = NewDense(n.Output);
        var attention = new AttentionOp(
            q, k, v, hasSpans ? null : extra, y, a.Get("scale", 1f), null, a.Get("causal", false), a.Get("window", 0), a.Get("softcap", 0f),
            spans: hasSpans ? extra : null, alibiSlopes: a.Get<float[]?>("alibi_slopes", null),
            positionBias: a.Get<float[]?>("position_bias", null), positionBiasRange: a.Get("position_bias_range", 0),
            sequenceRows: BatchedAttention.SequenceRows(n), sequenceKeys: BatchedAttention.SequenceKeys(n),
            disentangled: disentangled, disentangledIndex: disentangledIndex);
        AddStep(attention, Touched(q, k, v, extra, disentangled, y));
        _refs[n.Output] = y;
    }
}
