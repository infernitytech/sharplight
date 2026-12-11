using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>DeepSeek sparse attention: the lightning-indexer selection (<c>IndexerTopK</c>) and attention over selected positions, Vulkan vs the CPU oracle.</summary>
public sealed class SparseAttentionTests
{
    /// <summary>Prefill chunks and decode rows; rows that see at most k positions list all of them, the others the k best (exact positions).</summary>
    [Theory]
    [InlineData("f32", 4, 16, 8)]
    [InlineData("f16", 16, 64, 8)]
    [InlineData("f32", 64, 128, 32)]
    public void IndexerTopKAcrossSteps(string cacheType, int heads, int dims, int k)
    {
        Gpu.Require();
        int[] chunks = [5, 3, 1, 1, 40, 1, 7];
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, heads, dims);
        var ki = tg.InF("k", T, 1, dims);
        var wi = tg.InF("w", T, heads);
        var keys = tg.State("keys", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), 1, dims);
        tg.B.CacheWrite(keys, ki);
        tg.B.RuntimeScalar("n_past");
        tg.B.Output("selection", tg.B.Emit1("IndexerTopK", [qi, keys, wi], Attributes.From(("k", (long)k), ("offset", "n_past"))));
        var q = Rnd.F(total * heads * dims, 1);
        var key = Rnd.F(total * dims, 2);
        var w = Rnd.F(total * heads, 3);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * heads * dims)..((past + c) * heads * dims)]), (ki, key[(past * dims)..((past + c) * dims)]),
                (wi, w[(past * heads)..((past + c) * heads)])));
            past += c;
        }

        Diff.Check("IndexerTopK", tg.B.Build(), steps, maxTokens: chunks.Max(), ctx: 128, what: $"{cacheType} H={heads} D={dims} k={k}");
    }

    /// <summary>
    /// Group selection: per-head block selection by the best position score with forced local blocks (MiniMax), and pooled groups whose keys are
    /// softmax-gated averages, with the incomplete group's positions appended (GLM-5.3 k-pool), and mean groups, RMS-normed and rotated at their
    /// first position ("mean", Qwen QSA) or plain ("mean-plain"), and pooled groups whose pooled keys are RMS-normed and rotated at their first
    /// position, with the query's own group always listed ("pooled-own": the last channels in interleaved pairs, Hunyuan v4 Flash;
    /// "pooled-own-neox": the first channels in neox pairs); exact positions against the CPU oracle.
    /// </summary>
    [Theory]
    [InlineData("f32", 2, 16, 4, 12, "max", 1, false, true)]
    [InlineData("f16", 4, 32, 8, 24, "max", 2, false, true)]
    [InlineData("f32", 4, 16, 4, 8, "pooled", 0, true, false)]
    [InlineData("f16", 8, 32, 8, 16, "pooled", 0, true, false)]
    [InlineData("f32", 4, 16, 4, 8, "max", 0, false, false)]
    [InlineData("f32", 4, 32, 4, 8, "mean", 0, true, false)]
    [InlineData("f16", 4, 128, 4, 8, "mean", 0, true, false)]
    [InlineData("f32", 2, 16, 4, 12, "mean-plain", 0, true, false)]
    [InlineData("f32", 2, 16, 4, 8, "pooled-own", 0, true, false)]
    [InlineData("f16", 4, 32, 4, 12, "pooled-own", 0, true, false)]
    [InlineData("f32", 4, 32, 8, 16, "pooled-own-neox", 0, true, false)]
    public void IndexerTopKGroupsAcrossSteps(string cacheType, int heads, int dims, int group, int k, string score, int local, bool tail, bool perHead)
    {
        Gpu.Require();
        int[] chunks = [5, 3, 1, 1, 40, 1, 7, 1];
        int total = chunks.Sum();
        bool own = score.StartsWith("pooled-own", StringComparison.Ordinal);
        bool pooled = score == "pooled" || own;
        int rowValues = pooled ? 2 * dims : dims;
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, heads, dims);
        var ki = tg.InF("k", T, 1, rowValues);
        var wi = perHead ? null : tg.InF("w", T, heads);
        var keys = tg.State("keys", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), 1, rowValues);
        tg.B.CacheWrite(keys, ki);
        tg.B.RuntimeScalar("n_past");
        List<Value> inputs = [qi, keys];
        if (wi is not null)
        {
            inputs.Add(wi);
        }

        if (pooled)
        {
            inputs.Add(tg.WF("gate", Rnd.F(group * dims, 11), group, dims));
        }

        var attributes = Attributes.From(("k", (long)k), ("offset", "n_past"), ("group", (long)group),
            ("group_score", score == "mean-plain" ? "mean" : pooled ? "pooled" : score),
            ("local", (long)local), ("tail", tail), ("per_head", perHead));
        if (score == "mean")
        {
            inputs.Add(tg.WF("norm", Rnd.F(dims, 12), dims));
            attributes = attributes.With("pool_norm_eps", 1e-6f).With("pool_rope_dims", (long)dims / 4).With("pool_rope_base", 1e7f);
        }

        if (own)
        {
            inputs.Add(tg.WF("norm", Rnd.F(dims, 12), dims));
            attributes = attributes.With("pool_norm_eps", 1e-5f).With("pool_rope_dims", (long)dims / 2).With("pool_rope_base", 1e4f).With("own_group", true)
                .With("pool_rope_style", score == "pooled-own" ? "gptj" : "neox").With("pool_rope_last", score == "pooled-own");
        }

        tg.B.Output("selection", tg.B.Emit1("IndexerTopK", inputs, attributes));
        var q = Rnd.F(total * heads * dims, 1);
        var key = Rnd.F(total * rowValues, 2);
        var w = Rnd.F(total * heads, 3);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            var feeds = new List<(Value, Array)> { (qi, q[(past * heads * dims)..((past + c) * heads * dims)]), (ki, key[(past * rowValues)..((past + c) * rowValues)]) };
            if (wi is not null)
            {
                feeds.Add((wi, w[(past * heads)..((past + c) * heads)]));
            }

            steps.Add(new Step(c, past, [.. feeds]));
            past += c;
        }

        Diff.Check("IndexerTopK.groups", tg.B.Build(), steps, maxTokens: chunks.Max(), ctx: 128,
            what: $"{cacheType} H={heads} D={dims} G={group} k={k} {score} local={local} tail={tail} per_head={perHead}");
    }

    /// <summary>
    /// Hunyuan v4 Flash after an image (#478): pooled keys rotated at the M-RoPE positions [time, row, column, extra] of their first cache row,
    /// read from a position cache written next to the key cache ("pooled-own" form: RMS-normed, the last channels in interleaved pairs, the own
    /// pool attended), with interleaved (IMROPE) or plain sections; image-like rows whose time stays while row / column move, and text rows whose
    /// time runs ahead of the cache row. Single sequence, multi-sequence (equal slot ranges) and paged (shuffled blocks, a slot that starts over);
    /// exact positions against the CPU oracle.
    /// </summary>
    [Theory]
    [InlineData("f32", true, "single")]
    [InlineData("f16", false, "single")]
    [InlineData("f16", true, "multi")]
    [InlineData("f32", true, "paged")]
    [InlineData("f16", false, "paged")]
    public void IndexerTopKMRopePooledKeys(string cacheType, bool interleaved, string mode)
    {
        Gpu.Require();
        var graph = MRopePooledGraph(cacheType, interleaved, true);
        var steps = mode == "single" ? MRopeSingleSteps(graph, MRopePositions) : MRopeMultiSteps(ref graph, mode == "paged");
        long ctx = mode switch { "single" => MRopeSlotContext, "multi" => MRopeSlots * MRopeSlotContext, _ => MRopePoolBlocks * MRopeBlockSize };
        Diff.Check("IndexerTopK.mrope", graph, steps, maxTokens: 96, ctx: ctx, what: $"{cacheType} interleaved={interleaved} {mode}");
    }

    /// <summary>
    /// Mean groups (Qwen QSA form: RMS-normed, the first channels rotated in neox pairs, here at M-RoPE positions) through the block keys computed
    /// once per launch (#2660): the mean keys sit at their first member's cache row / group, so contiguous slots and shuffled pages each read
    /// their own; exact positions against the CPU oracle. With 128 channels the steps whose rows are each alone in their run (single rows,
    /// or as many runs as rows) take index_scores_row's fused mean keys instead (#2689).
    /// </summary>
    [Theory]
    [InlineData("f32", "single", MRopeDims)]
    [InlineData("f16", "multi", MRopeDims)]
    [InlineData("f32", "paged", MRopeDims)]
    [InlineData("f16", "paged", MRopeDims)]
    [InlineData("f16", "single", 128)]
    [InlineData("f32", "multi", 128)]
    [InlineData("f16", "paged", 128)]
    public void IndexerTopKMeanGroupsAcrossSequences(string cacheType, string mode, int dims)
    {
        Gpu.Require();
        var graph = MRopePooledGraph(cacheType, true, true, mean: true, dims: dims);
        var steps = mode == "single" ? MRopeSingleSteps(graph, MRopePositions) : MRopeMultiSteps(ref graph, mode == "paged");
        long ctx = mode switch { "single" => MRopeSlotContext, "multi" => MRopeSlots * MRopeSlotContext, _ => MRopePoolBlocks * MRopeBlockSize };
        Diff.Check("IndexerTopK.mean", graph, steps, maxTokens: 96, ctx: ctx, what: $"{cacheType} mean {mode} D={dims}");
    }

    /// <summary>
    /// With every axis of a row at its cache row the M-RoPE pooled keys rotate as the plain form's (at the pool's first position), on the CPU;
    /// with an image's positions the selections differ (so the positions are read).
    /// </summary>
    [Fact]
    public void IndexerTopKMRopeAtRowPositionsMatchesPlainRotation()
    {
        var mrope = MRopePooledGraph("f32", true, true);
        var plain = MRopePooledGraph("f32", true, false);
        var rowPositions = MRopeSingleSteps(mrope, (row, axis) => row);
        var expected = Diff.RunCpu(plain, MRopeSingleSteps(plain, (row, axis) => row), maxTokens: 96, ctx: MRopeSlotContext);
        Assert.Equal(expected, Diff.RunCpu(mrope, rowPositions, maxTokens: 96, ctx: MRopeSlotContext));
        Assert.NotEqual(expected, Diff.RunCpu(mrope, MRopeSingleSteps(mrope, MRopePositions), maxTokens: 96, ctx: MRopeSlotContext));
    }

    private const int MRopeHeads = 4;
    private const int MRopeDims = 32;
    private const int MRopeGroup = 4;
    private const int MRopeBudget = 12;
    private const int MRopeSlots = 3;
    private const int MRopeSlotContext = 128;
    private const int MRopeBlockSize = 16;
    private const int MRopePoolBlocks = 24;

    // q, k (value | gate rows), w and the rows' M-RoPE positions "pos" [T, 4] into a pooled-own IndexerTopK (rope over the last 16 channels in
    // gptj pairs: 8 pairs over sections [2, 3, 3, 0]); without mrope the pooled keys rotate at their first cache row (and "pos" goes unread).
    // mean: mean groups of the k rows' first MRopeDims channels (normed, the first 16 channels rotated in neox pairs) instead.
    private static ComputeGraph MRopePooledGraph(string cacheType, bool interleaved, bool mrope, bool mean = false, int dims = MRopeDims)
    {
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, MRopeHeads, dims);
        var ki = tg.InF("k", T, 1, 2 * dims);
        var wi = tg.InF("w", T, MRopeHeads);
        var pos = tg.In("pos", DataType.I32, T, 4);
        int rowValues = mean ? dims : 2 * dims;
        var keys = tg.State("keys", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), 1, rowValues);
        tg.B.CacheWrite(keys, mean ? tg.B.Slice(ki, 2, 0, dims) : ki);
        tg.B.RuntimeScalar("n_past");
        List<Value> inputs = mean
            ? [qi, keys, wi, tg.WF("norm", Rnd.F(dims, 12), dims)]
            : [qi, keys, wi, tg.WF("gate", Rnd.F(MRopeGroup * dims, 11), MRopeGroup, dims), tg.WF("norm", Rnd.F(dims, 12), dims)];
        var attributes = mean
            ? Attributes.From(("k", (long)MRopeBudget), ("offset", "n_past"), ("group", (long)MRopeGroup), ("group_score", "mean"), ("tail", true),
                ("pool_norm_eps", 1e-6f), ("pool_rope_dims", (long)Math.Min(dims, 64) / 2), ("pool_rope_base", 1e7f))
            : Attributes.From(("k", (long)MRopeBudget), ("offset", "n_past"), ("group", (long)MRopeGroup), ("group_score", "pooled"), ("tail", true),
                ("own_group", true), ("pool_norm_eps", 1e-5f), ("pool_rope_dims", (long)MRopeDims / 2), ("pool_rope_base", 1e4f), ("pool_rope_style", "gptj"),
                ("pool_rope_last", true));
        if (mrope)
        {
            var positions = tg.State("positions", DataType.F32, StateKind.KeyCache, Dim.Sym("ctx"), 1, 4);
            tg.B.CacheWrite(positions, tg.B.Reshape(tg.B.Emit1("Cast", [pos], Attributes.From(("type", "f32"))), 0, 1, 4));
            inputs.Add(positions);
            attributes = attributes.With("pool_rope_sections", new[] { 2, 3, 3, 0 }).With("pool_rope_interleaved", interleaved);
        }

        var selection = tg.B.Emit1("IndexerTopK", inputs, attributes);
        tg.B.Output("selection", selection);
        tg.B.Output("selection_f32", tg.B.Emit1("Cast", [selection], Attributes.From(("type", "f32"))));   // what Diff.RunCpu returns
        return tg.B.Build();
    }

    // Positions of cache row `row` on an axis: rows 8-31 an 6 x 4 image at time 8 (row / column on axes 1 / 2), later text at time row - 18
    // (the image's time span is max(rows, columns) = 6), the extra axis at time.
    private static int MRopePositions(int row, int axis)
    {
        if (row < 8)
        {
            return row;
        }

        if (row < 32)
        {
            int i = row - 8;
            return axis switch { 1 => 8 + i / 4, 2 => 8 + i % 4, _ => 8 };
        }

        return row - 18;
    }

    private static int[] MRopeRows(IEnumerable<int> rows, Func<int, int, int> positions)
        => [.. rows.SelectMany(row => Enumerable.Range(0, 4).Select(axis => positions(row, axis)))];

    private static List<(Value, Array)> MRopeFeeds(ComputeGraph g, int rows, int[] positions, ref int seed)
    {
        Value In(string name) => g.Inputs.Single(v => v.Name == name);
        long dims = In("q").Shape[2].Fixed;
        return
        [
            (In("q"), Rnd.F(rows * MRopeHeads * dims, seed++)),
            (In("k"), Rnd.F(rows * 2 * dims, seed++)),
            (In("w"), Rnd.F((long)rows * MRopeHeads, seed++)),
            (In("pos"), positions),
        ];
    }

    private static List<Step> MRopeSingleSteps(ComputeGraph g, Func<int, int, int> positions)
    {
        int[] chunks = [5, 3, 1, 1, 40, 1, 7, 9, 1, 2];
        var steps = new List<Step>();
        int past = 0, seed = 20;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, [.. MRopeFeeds(g, c, MRopeRows(Enumerable.Range(past, c), positions), ref seed)]));
            past += c;
        }

        return steps;
    }

    // Steps of several sequences in one batch; paged: blocks from a shuffled free list, slot 0 starts over at step 4.
    private static List<Step> MRopeMultiSteps(ref ComputeGraph g, bool paged)
    {
        int blocksPerSlot = MRopeSlotContext / MRopeBlockSize;
        g = paged ? MultiSequence.Transform(g, MRopeSlots, MRopeBlockSize, blocksPerSlot).Graph : MultiSequence.Transform(g, MRopeSlots).Graph;
        var graph = g;
        Value In(string name) => graph.Inputs.Single(v => v.Name == name);
        (int Slot, int Tokens)[][] script =
        [
            [(0, 70), (1, 5)],
            [(0, 1), (1, 1), (2, 40)],
            [(0, 1), (1, 3), (2, 1)],
            [(0, 2), (1, 50), (2, 1)],
            [(0, 33), (2, 1)],
            [(0, 1), (1, 1), (2, 7)],
            [(0, 1), (1, 1), (2, 1)],
            [(1, 1), (2, 1)],
        ];
        const int ResetStep = 4;
        var free = new Stack<int>(Enumerable.Range(0, MRopePoolBlocks).OrderBy(b => (b * 7) % MRopePoolBlocks));
        var owned = Enumerable.Range(0, MRopeSlots).Select(_ => new List<int>()).ToArray();
        var length = new int[MRopeSlots];
        var steps = new List<Step>();
        int seed = 20;
        foreach (var (step, si) in script.Select((x, i) => (x, i)))
        {
            if (si == ResetStep)
            {
                owned[0].ForEach(free.Push);
                owned[0].Clear();
                length[0] = 0;
            }

            int rows = step.Sum(x => x.Tokens);
            var seqRows = new int[rows * 4];
            var runs = new int[step.Length * 4];
            var cacheRows = new List<int>();
            int r = 0;
            for (int u = 0; u < step.Length; u++)
            {
                var (slot, n) = step[u];
                while (paged && owned[slot].Count * MRopeBlockSize < length[slot] + n)
                {
                    owned[slot].Add(free.Pop());
                }

                for (int i = 0; i < n; i++, r++)
                {
                    cacheRows.Add(length[slot] + i);
                    seqRows[r * 4] = slot;
                    seqRows[r * 4 + 1] = length[slot] + i;
                    seqRows[r * 4 + 2] = n;
                    seqRows[r * 4 + 3] = u;
                }

                runs[u * 4] = slot;
                runs[u * 4 + 1] = r - n;
                runs[u * 4 + 2] = n;
                runs[u * 4 + 3] = length[slot];
                length[slot] += n;
            }

            var inputs = MRopeFeeds(g, rows, MRopeRows(cacheRows, MRopePositions), ref seed);
            inputs.Add((In(MultiSequence.RowsInput), seqRows));
            inputs.Add((In("sequence_runs"), runs));
            if (paged)
            {
                var table = new int[MRopeSlots * blocksPerSlot];
                Array.Fill(table, -1);
                for (int s = 0; s < MRopeSlots; s++)
                {
                    for (int j = 0; j < owned[s].Count; j++)
                    {
                        table[s * blocksPerSlot + j] = owned[s][j];
                    }
                }

                inputs.Add((In(MultiSequence.BlockTableInput), table));
            }

            steps.Add(new Step(rows, 0, [.. inputs]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        return steps;
    }

    /// <summary>
    /// Kolibri 1.1's key indexer: a pool of the best mean blocks of NVFP4 key rows ([rounded | raw], the mean of the raw half rounded), then the
    /// selection with sink and latest positions among the pool's positions (or, without a pool, all positions); exact positions against the CPU
    /// oracle, with rows below and above both budgets.
    /// </summary>
    [Theory]
    [InlineData("f32", 2, 16, 4, 16, 10, 2, 4, true)]
    [InlineData("f16", 4, 32, 4, 16, 12, 3, 5, true)]
    [InlineData("f32", 2, 16, 4, 16, 10, 2, 4, false)]
    [InlineData("f16", 12, 128, 16, 32, 24, 8, 16, true)]
    public void IndexerTopKPoolAndForcedAcrossSteps(string cacheType, int heads, int dims, int block, int poolK, int k, int sink, int local, bool pooled)
    {
        Gpu.Require();
        int[] chunks = [5, 3, 1, 1, 40, 1, 7, 1, 30, 1];
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, heads, dims);
        var ki = tg.InF("k", T, 1, 2 * dims);
        var wi = tg.InF("w", T, heads);
        var keys = tg.State("keys", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), 1, 2 * dims);
        tg.B.CacheWrite(keys, ki);
        tg.B.RuntimeScalar("n_past");
        var attributes = Attributes.From(("k", (long)k), ("offset", "n_past"), ("sink", (long)sink), ("local", (long)local), ("nvfp4", true));
        Value[] inputs = [qi, keys, wi];
        if (pooled)
        {
            var pool = tg.B.Emit1("IndexerTopK", [qi, keys, wi], Attributes.From(("k", (long)poolK), ("offset", "n_past"), ("group", (long)block),
                ("group_score", "mean"), ("nvfp4", true)));
            tg.B.Output("pool", pool);
            inputs = [.. inputs, pool];
            attributes = attributes.With("candidate_group", (long)block);
        }

        tg.B.Output("selection", tg.B.Emit1("IndexerTopK", inputs, attributes));
        var q = Rnd.F(total * heads * dims, 1);
        var key = Rnd.F(total * 2 * dims, 2);
        var w = Rnd.F(total * heads, 3);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * heads * dims)..((past + c) * heads * dims)]), (ki, key[(past * 2 * dims)..((past + c) * 2 * dims)]),
                (wi, w[(past * heads)..((past + c) * heads)])));
            past += c;
        }

        Diff.Check("IndexerTopK.kolibri", tg.B.Build(), steps, maxTokens: chunks.Max(), ctx: 128,
            what: $"{cacheType} H={heads} D={dims} block={block} pool={poolK} k={k} sink={sink} local={local} pooled={pooled}");
    }

    /// <summary>
    /// Attention over given key positions (with skipped entries: below 0 or beyond the row's position), on a latent-attention-like shared K/V cache
    /// with many heads and on a GQA cache with sinks.
    /// </summary>
    [Theory]
    [InlineData("f16", 40, 32, 8, 1, false, false, 8)]
    [InlineData("f32", 64, 64, 4, 2, true, false, 8)]
    [InlineData("f32", 64, 64, 8, 2, false, true, 8)]
    [InlineData("f16", 32, 32, 4, 4, true, true, 8)]
    // Selections wider than one 128-entry chunk: few-row passes split the entries over workgroups and combine them, f16 caches take the
    // tensor-core kernel `fsel` for longer passes (#2659).
    [InlineData("f16", 64, 64, 8, 2, false, false, 300)]
    [InlineData("f32", 32, 32, 4, 4, true, true, 257)]
    [InlineData("f16", 128, 128, 16, 2, true, true, 200)]
    [InlineData("q8_0", 64, 64, 4, 1, false, false, 150)]
    // Decode-sized passes past the row-invariant rows run fsel's split form over the listed valid entries (#2773): 6 and 30 rows of a
    // 600-entry selection take 16 and 8 splits per (row, KV head), 120 rows 2.
    [InlineData("f16", 128, 128, 16, 2, false, false, 600)]
    public void CachedAttentionWithSelection(string cacheType, int D, int Dv, int Hq, int Hkv, bool sinks, bool perHead, int width)
    {
        Gpu.Require();
        int[] chunks = width > 8 ? [6, 3, 1, 30, 1, 120, 1, 2, 1] : [6, 3, 1, 30, 1];
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, Dv);
        int selectionHeads = perHead ? Hkv : 1;
        var si = perHead ? tg.In("sel", DataType.I32, T, Hkv, width) : tg.In("sel", DataType.I32, T, width);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, Dv);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.RuntimeScalar("n_past");
        var attributes = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"), ("selection", true));
        Value[] inputs = [qi, kc, vc, si];
        if (sinks)
        {
            inputs = [qi, kc, vc, tg.WF("sinks", Rnd.F(Hq, 9), Hq), si];
            attributes = attributes.With("sinks", true);
        }

        tg.B.Output("o", tg.B.Emit1("CachedAttention", inputs, attributes));
        var q = Rnd.F(total * Hq * D, 1).Select(x => x * 4).ToArray();
        var k = Rnd.F(total * Hkv * D, 2);
        var v = Rnd.F(total * Hkv * Dv, 3);
        var random = new Random(5);
        int rowWidth = selectionHeads * width;
        var selection = new int[total * rowWidth];
        for (int t = 0; t < total; t++)
        {
            for (int i = 0; i < rowWidth; i++)
            {
                // Mostly visible positions, some skipped entries (-1, or beyond the row's position).
                int r = random.Next(10);
                selection[t * rowWidth + i] = r == 0 ? -1 : r == 1 ? t + 1 + random.Next(5) : random.Next(t + 1);
            }
        }

        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]),
                (vi, v[(past * Hkv * Dv)..((past + c) * Hkv * Dv)]), (si, selection[(past * rowWidth)..((past + c) * rowWidth)])));
            past += c;
        }

        // f16 / q8_0 caches: passes of more than a few rows run fsel, which multiplies f16 queries like fa (#2659), here 4x the usual scale.
        var (atol, rtol) = cacheType == "f32" ? (3e-4, 3e-3) : (1.5e-3, 1e-2);
        Diff.Check("CachedAttention.selection", tg.B.Build(), steps, atol: atol, rtol: rtol, maxTokens: chunks.Max(), ctx: total + 8, what: $"{cacheType} D={D} Hq={Hq} Hkv={Hkv} per_head={perHead} width={width}");
    }

    /// <summary>
    /// #2849: multi-sequence sparse attention over an IndexerTopK selection of 2,048 positions (<c>WellKnown.ShortContextRows</c>). Steps bound
    /// <c>short_context</c> 1, whose rows all see fewer positions, run the dense causal twin (and skip the indexer, whose selection then holds
    /// every visible position); bound 0 they run the selection kernels. Both against the CPU oracle, which attends the selection, with prompt
    /// chunks, decode rows and mixed steps of three sequences, contiguous and paged.
    /// </summary>
    [Theory]
    [InlineData("f16", false)]
    [InlineData("f16", true)]
    [InlineData("q8_0", true)]
    public void ShortContextStepsRunTheDenseTwinOfAFullSelection(string cacheType, bool paged)
    {
        Gpu.Require();
        const int Hq = 8, Hkv = 2, D = 128, IndexHeads = 2, IndexDims = 32, Slots = 3, SlotContext = 256, BlockSize = 16;
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var iq = tg.InF("iq", T, IndexHeads, IndexDims);
        var ik = tg.InF("ik", T, 1, IndexDims);
        var iw = tg.InF("iw", T, IndexHeads);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        var keys = tg.State("ikc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), 1, IndexDims);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.CacheWrite(keys, ik);
        tg.B.RuntimeScalar("n_past");
        var selection = tg.B.Emit1("IndexerTopK", [iq, keys, iw], Attributes.From(("k", (long)WellKnown.ShortContextRows), ("offset", "n_past")));
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc, selection],
            Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"), ("selection", true))));
        int blocksPerSlot = SlotContext / BlockSize;
        var graph = paged ? MultiSequence.Transform(tg.B.Build(), Slots, BlockSize, blocksPerSlot).Graph : MultiSequence.Transform(tg.B.Build(), Slots).Graph;
        Value In(string name) => graph.Inputs.Single(v => v.Name == name);
        (int Slot, int Tokens)[][] script =
        [
            [(0, 70), (1, 5)],
            [(0, 1), (1, 1), (2, 40)],
            [(0, 2), (1, 50), (2, 1)],
            [(0, 33), (2, 1)],
            [(0, 1), (1, 1), (2, 7)],
        ];
        foreach (long shortContext in (long[])[1, 0])
        {
            var free = new Stack<int>(Enumerable.Range(0, Slots * blocksPerSlot).OrderBy(b => (b * 7) % (Slots * blocksPerSlot)));
            var owned = Enumerable.Range(0, Slots).Select(_ => new List<int>()).ToArray();
            var length = new int[Slots];
            var steps = new List<Step>();
            int seed = 40;
            foreach (var step in script)
            {
                int rows = step.Sum(x => x.Tokens);
                var seqRows = new int[rows * 4];
                var runs = new int[step.Length * 4];
                int r = 0;
                for (int u = 0; u < step.Length; u++)
                {
                    var (slot, n) = step[u];
                    while (paged && owned[slot].Count * BlockSize < length[slot] + n)
                    {
                        owned[slot].Add(free.Pop());
                    }

                    for (int i = 0; i < n; i++, r++)
                    {
                        seqRows[r * 4] = slot;
                        seqRows[r * 4 + 1] = length[slot] + i;
                        seqRows[r * 4 + 2] = n;
                        seqRows[r * 4 + 3] = u;
                    }

                    runs[u * 4] = slot;
                    runs[u * 4 + 1] = r - n;
                    runs[u * 4 + 2] = n;
                    runs[u * 4 + 3] = length[slot];
                    length[slot] += n;
                }

                List<(Value, Array)> inputs =
                [
                    (In("q"), Rnd.F(rows * Hq * D, seed++).Select(x => x * 4).ToArray()), (In("k"), Rnd.F(rows * Hkv * D, seed++)),
                    (In("v"), Rnd.F(rows * Hkv * D, seed++)), (In("iq"), Rnd.F(rows * IndexHeads * IndexDims, seed++)),
                    (In("ik"), Rnd.F(rows * IndexDims, seed++)), (In("iw"), Rnd.F(rows * IndexHeads, seed++)),
                    (In(MultiSequence.RowsInput), seqRows), (In("sequence_runs"), runs),
                ];
                if (paged)
                {
                    var table = new int[Slots * blocksPerSlot];
                    Array.Fill(table, -1);
                    for (int sl = 0; sl < Slots; sl++)
                    {
                        for (int j = 0; j < owned[sl].Count; j++)
                        {
                            table[sl * blocksPerSlot + j] = owned[sl][j];
                        }
                    }

                    inputs.Add((In(MultiSequence.BlockTableInput), table));
                }

                steps.Add(new Step(rows, 0, [.. inputs])
                {
                    Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length, [WellKnown.ShortContextStepSymbol] = shortContext },
                });
            }

            var (atol, rtol) = cacheType == "q8_0" ? (3e-3, 2e-2) : (1.5e-3, 1e-2);
            Diff.Check("CachedAttention.short_context", graph, steps, atol: atol, rtol: rtol, maxTokens: 96, ctx: paged ? Slots * blocksPerSlot * BlockSize : Slots * SlotContext,
                what: $"{cacheType} paged={paged} short_context={shortContext}");
        }
    }

    /// <summary>
    /// #2886: passes of more rows than fsel's split forms take (here more than 192) run its rows form over an IndexerTopK selection: one
    /// workgroup per block of consecutive rows (16 MMA rows: G = 8 heads x 2 rows, G = 4 x 4; 32: G = 4 x 8) and KV head attends the
    /// union of the rows' selections. Positions past the budget (64 of groups of 4, or single positions) differ from row to row; blocks
    /// straddle sequences (mixed steps with decode rows of other slots) and the union window (8,192 positions: here one window, see the
    /// FSR_WORDS note in attention.slang). One sequence (n_past), several, and paged; against the CPU oracle.
    /// </summary>
    [Theory]
    [InlineData("f16", "single", 16, 1, false)]
    [InlineData("f16", "multi", 16, 4, true)]
    [InlineData("f16", "paged", 8, 4, false)]
    [InlineData("q8_0", "paged", 16, 4, false)]
    [InlineData("f16", "multi", 8, 1, true)]
    public void PromptRowsShareTheUnionOfTheirSelections(string cacheType, string mode, int Hq, int group, bool sinks)
    {
        Gpu.Require();
        const int Hkv = 2, D = 128, IndexHeads = 2, IndexDims = 32, Slots = 3, SlotContext = 768, BlockSize = 16, Budget = 64;
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var iq = tg.InF("iq", T, IndexHeads, IndexDims);
        var ik = tg.InF("ik", T, 1, IndexDims);
        var iw = tg.InF("iw", T, IndexHeads);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        var keys = tg.State("ikc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), 1, IndexDims);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.CacheWrite(keys, ik);
        tg.B.RuntimeScalar("n_past");
        var selection = tg.B.Emit1("IndexerTopK", [iq, keys, iw], Attributes.From(("k", (long)Budget), ("offset", "n_past"), ("group", (long)group)));
        var attributes = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"), ("selection", true));
        Value[] inputs = [qi, kc, vc, selection];
        if (sinks)
        {
            inputs = [qi, kc, vc, tg.WF("sinks", Rnd.F(Hq, 9), Hq), selection];
            attributes = attributes.With("sinks", true);
        }

        tg.B.Output("o", tg.B.Emit1("CachedAttention", inputs, attributes));
        var (atol, rtol) = cacheType == "q8_0" ? (3e-3, 2e-2) : (1.5e-3, 1e-2);
        string what = $"{cacheType} {mode} Hq={Hq} group={group} sinks={sinks}";
        int seed = 60;
        List<(Value, Array)> Rows(Func<string, Value> input, int rows) =>
        [
            (input("q"), Rnd.F(rows * Hq * D, seed++).Select(x => x * 4).ToArray()), (input("k"), Rnd.F(rows * Hkv * D, seed++)),
            (input("v"), Rnd.F(rows * Hkv * D, seed++)), (input("iq"), Rnd.F(rows * IndexHeads * IndexDims, seed++)),
            (input("ik"), Rnd.F(rows * IndexDims, seed++)), (input("iw"), Rnd.F(rows * IndexHeads, seed++)),
        ];
        if (mode == "single")
        {
            var g1 = tg.B.Build();
            Value In1(string name) => g1.Inputs.Single(v => v.Name == name);
            var single = new List<Step>();
            int past = 0;
            foreach (int c in (int[])[250, 1, 300, 3, 210])
            {
                single.Add(new Step(c, past, [.. Rows(In1, c)]));
                past += c;
            }

            Diff.Check("CachedAttention.fsel_rows", g1, single, atol: atol, rtol: rtol, maxTokens: 320, ctx: past + 8, what: what);
            return;
        }

        bool paged = mode == "paged";
        int blocksPerSlot = SlotContext / BlockSize;
        var graph = paged ? MultiSequence.Transform(tg.B.Build(), Slots, BlockSize, blocksPerSlot).Graph : MultiSequence.Transform(tg.B.Build(), Slots).Graph;
        Value In(string name) => graph.Inputs.Single(v => v.Name == name);
        (int Slot, int Tokens)[][] script =
        [
            [(0, 250)],
            [(0, 1), (1, 230), (2, 3)],
            [(0, 300), (1, 1), (2, 200)],
            [(1, 1), (2, 1), (0, 1), (1, 205), (2, 1)],
        ];
        var free = new Stack<int>(Enumerable.Range(0, Slots * blocksPerSlot).OrderBy(b => (b * 7) % (Slots * blocksPerSlot)));
        var owned = Enumerable.Range(0, Slots).Select(_ => new List<int>()).ToArray();
        var length = new int[Slots];
        var steps = new List<Step>();
        foreach (var step in script)
        {
            int rows = step.Sum(x => x.Tokens);
            var seqRows = new int[rows * 4];
            var runs = new int[step.Length * 4];
            int r = 0;
            for (int u = 0; u < step.Length; u++)
            {
                var (slot, n) = step[u];
                while (paged && owned[slot].Count * BlockSize < length[slot] + n)
                {
                    owned[slot].Add(free.Pop());
                }

                for (int i = 0; i < n; i++, r++)
                {
                    seqRows[r * 4] = slot;
                    seqRows[r * 4 + 1] = length[slot] + i;
                    seqRows[r * 4 + 2] = n;
                    seqRows[r * 4 + 3] = u;
                }

                runs[u * 4] = slot;
                runs[u * 4 + 1] = r - n;
                runs[u * 4 + 2] = n;
                runs[u * 4 + 3] = length[slot];
                length[slot] += n;
            }

            var stepInputs = Rows(In, rows);
            stepInputs.Add((In(MultiSequence.RowsInput), seqRows));
            stepInputs.Add((In("sequence_runs"), runs));
            if (paged)
            {
                var table = new int[Slots * blocksPerSlot];
                Array.Fill(table, -1);
                for (int sl = 0; sl < Slots; sl++)
                {
                    for (int j = 0; j < owned[sl].Count; j++)
                    {
                        table[sl * blocksPerSlot + j] = owned[sl][j];
                    }
                }

                stepInputs.Add((In(MultiSequence.BlockTableInput), table));
            }

            steps.Add(new Step(rows, 0, [.. stepInputs]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        Diff.Check("CachedAttention.fsel_rows", graph, steps, atol: atol, rtol: rtol, maxTokens: 512, ctx: paged ? Slots * blocksPerSlot * BlockSize : Slots * SlotContext,
            what: what);
    }

    /// <summary>
    /// Batch-invariant compiles (#2659): a row of sparse attention comes out bit for bit the same whether its pass has one row (the split
    /// decode form in other compiles), a few or many (fsel), so the step's other rows never change it.
    /// </summary>
    [Theory]
    [InlineData("f16", 300)]
    [InlineData("f32", 300)]
    public void SelectionRowsAreBatchInvariant(string cacheType, int width)
    {
        Gpu.Require();
        const int D = 64, Hq = 8, Hkv = 2;
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var si = tg.In("sel", DataType.I32, T, width);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.RuntimeScalar("n_past");
        var attributes = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"), ("selection", true));
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc, si], attributes));
        var g = tg.B.Build();

        const int total = 80;
        var q = Rnd.F(total * Hq * D, 1);
        var k = Rnd.F(total * Hkv * D, 2);
        var v = Rnd.F(total * Hkv * D, 3);
        var random = new Random(5);
        var selection = new int[total * width];
        for (int i = 0; i < selection.Length; i++)
        {
            int t = i / width;
            selection[i] = random.Next(8) == 0 ? -1 : random.Next(t + 1);
        }

        List<Step> Steps(int[] chunks)
        {
            var steps = new List<Step>();
            int past = 0;
            foreach (int c in chunks)
            {
                steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]),
                    (vi, v[(past * Hkv * D)..((past + c) * Hkv * D)]), (si, selection[(past * width)..((past + c) * width)])));
                past += c;
            }

            return steps;
        }

        // The same rows in passes of 1, 3 and 70 rows (past the split form's 64), and as single rows.
        int[] mixed = [1, 3, 70, 1, 1, 1, 1, 1, 1];
        int[] single = [.. Enumerable.Repeat(1, total)];
        var a = Diff.RunVulkan(g, Steps(mixed), maxTokens: 70, ctx: total + 8, batchInvariant: true).SelectMany(x => x).ToArray();
        var b = Diff.RunVulkan(g, Steps(single), maxTokens: 70, ctx: total + 8, batchInvariant: true).SelectMany(x => x).ToArray();
        Assert.Equal(b.Length, a.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{cacheType}: output {i} (row {i / (Hq * D)}): {a[i]} vs {b[i]}");
        }
    }
}
