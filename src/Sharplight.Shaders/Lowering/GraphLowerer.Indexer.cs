using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>Lightning-indexer key selection (IndexerTopK, kernels in indexer.slang) and the NVFP4 rounding of sparse-attention keys (RoundNvfp4).</summary>
internal sealed partial class GraphLowerer
{
    /// <summary>Threads per workgroup of the indexer kernels (one key position per thread when scoring; the radix selection needs 256).</summary>
    private const int IndexerWorkgroup = 256;

    /// <summary>Largest score scratch of one launch; longer batches are split into launches of fewer rows.</summary>
    private const long IndexerScratchBytes = 64L << 20;

    /// <summary>Most groups one row selects on the device (the selection workgroup keeps them in shared memory).</summary>
    private const int MaxIndexerGroups = 4096;

    /// <summary>
    /// Most words of the shared bitmap of listed candidate groups (candidates with always picked sink / latest positions, see indexer.slang
    /// CAND_FORCED).
    /// </summary>
    private const long MaxIndexerCandidateWords = 2048;

    /// <summary>Groups per workgroup of the block-key score kernel (indexer.slang <c>TILE_G</c>).</summary>
    private const int IndexerTileGroups = 64;

    /// <summary>Most threads per workgroup of <c>index_select</c>'s subgroup form.</summary>
    private const int IndexerSelectWorkgroupMax = 1024;

    private BufferDecl? _indexerScratch;
    private BufferDecl? _indexerBlockKeys;

    /// <summary>
    /// Whether an IndexerTopK scores its mean groups through keys computed once per launch (indexer.slang <c>BLOCK_KEYS</c>: index_block_keys,
    /// then a tiled product of the query heads with them, #2660) instead of recomputing each group's normed, rotated mean key per query row:
    /// mean groups of raw keys (not NVFP4, no compressed cache, no candidates row), 1 / 2 / 4 / 8 heads, D a multiple of 16 that divides the
    /// workgroup, and slot ranges / pages that start at multiples of the group (the mean keys sit at their first member's cache row / group).
    /// </summary>
    private static bool IndexerBlockKeys(IndexerSelection selection, long heads, long dims, long compression, bool candidates, TensorRef? seq,
        TensorRef? pages, long blockSize, long slotContext)
        => DiagnosticSwitches.IndexerBlockKeys && selection.Mean && !selection.Nvfp4 && compression == 1 && !candidates
            && heads is 1 or 2 or 4 or 8 && dims % 16 == 0 && IndexerWorkgroup % dims == 0
            && (pages is not null ? blockSize % selection.Group == 0 : seq is null || slotContext % selection.Group == 0);

    /// <summary>
    /// Scores every candidate group of each query row (and selection head) into a scratch row of the per-sequence context, then selects the best
    /// groups per row. Batches whose score rows exceed <see cref="IndexerScratchBytes"/> run in several launches of fewer rows (skipped when the
    /// batch is shorter).
    /// </summary>
    private void LowerIndexerTopK(Node n)
    {
        var selection = IndexerSelection.From(n.Attributes);
        var q = EnsureDense(AsF32(Ref(n.Inputs[0]), "indexer-q"), "indexer-q");
        var keys = Ref(n.Inputs[1]);
        var weights = selection.PerHead ? null : EnsureDense(AsF32(Ref(n.Inputs[2]), "indexer-w"), "indexer-w");
        // The position gate (pooled) or, for mean groups, the norm weight in the gate slot; a pooled key's norm weight in its own.
        bool normed = selection.CompleteGroups && selection.PoolNormEps > 0f;
        int gateInput = selection.Pooled ? selection.PoolGateInput : selection.PoolNormInput;
        var gate = selection.Pooled || normed ? EnsureDense(AsF32(Ref(n.Inputs[gateInput]), "indexer-gate"), "indexer-gate") : null;
        var poolNorm = selection.Pooled && normed ? EnsureDense(AsF32(Ref(n.Inputs[selection.PoolNormInput]), "indexer-pool-norm"), "indexer-pool-norm") : null;
        var candidates = selection.CandidateGroup > 0 ? DenseInput(n.Inputs[selection.CandidateInput], "indexer-candidates") : null;
        var positions = selection.PoolRopePositions ? Ref(n.Inputs[selection.PositionInput]) : null;
        int[] sections = selection.PoolRopeSections ?? [0, 0, 0, 0];
        var output = Produce(n.Output);
        int tableInput = selection.TableInput;
        var seq = n.Inputs.Length > tableInput ? DenseInput(n.Inputs[tableInput], "seq-rows") : null;
        var pages = PageTable(n, tableInput + 2);
        long heads = q.Shape[1];
        long dims = q.Shape[2];
        long selectionHeads = selection.PerHead ? heads : 1;
        long compression = n.Attributes.Get("compression", 1L);
        long blockSize = n.Attributes.Get("block_size", 0L);
        long context = pages is not null ? pages.Shape[1] * ((blockSize + compression - 1) / compression) : seq is not null ? SlotContext(n, keys) : keys.Shape[0];
        long groups = (context + selection.Group - 1) / selection.Group;
        if (candidates is not null && selection.Forced && (context + selection.CandidateGroup * 32L - 1) / (selection.CandidateGroup * 32L) > MaxIndexerCandidateWords)
        {
            throw new NotSupportedException($"IndexerTopK: a context of {context} positions has more than {MaxIndexerCandidateWords * 32} candidate groups.");
        }

        long rowBytes = selectionHeads * groups * 4;
        long maxRows = q.Symbol is null ? q.Shape[0] : Bound(Dim.Sym(q.Symbol));
        long sliceRows = Math.Clamp(IndexerScratchBytes / rowBytes, 1, maxRows);

        _indexerScratch ??= NewBuffer(BufferKind.Activations, "indexer-scores", 0);
        _indexerScratch.Bytes = Math.Max(_indexerScratch.Bytes, sliceRows * rowBytes);
        var scores = new TensorRef(_indexerScratch, 0, DataType.F32, [sliceRows * rowBytes / 4], [1], null);
        bool blockKeys = IndexerBlockKeys(selection, heads, dims, compression, candidates is not null, seq, pages, blockSize, seq is null ? 0 : SlotContext(n, keys));
        TensorRef? blocks = null;
        long tileRows = 16 * (heads >= 8 ? 1 : 8 / heads);
        if (blockKeys)
        {
            long blockBytes = (keys.Shape[0] + selection.Group - 1) / selection.Group * dims * 4;
            _indexerBlockKeys ??= NewBuffer(BufferKind.Activations, "indexer-block-keys", 0);
            _indexerBlockKeys.Bytes = Math.Max(_indexerBlockKeys.Bytes, blockBytes);
            blocks = new TensorRef(_indexerBlockKeys, 0, DataType.F32, [blockBytes / 4], [1], null);
        }

        // index_block_keys over the runs table (one grid row per run, #2897) when the node has one.
        var runs = seq is not null && n.Inputs.Length > tableInput + 1 ? Ref(n.Inputs[tableInput + 1]) : null;
        bool runGrid = blockKeys && runs is not null && DiagnosticSwitches.IndexerBlockKeysRunGrid;
        var macros = Macros([.. PageMacros(n, pages), ("BK_RUNS", runGrid), ("MULTI_SEQ", seq is not null), ("SLOT_CTX", seq is null ? 0 : SlotContext(n, keys)),
            ("H", heads), ("D", dims), ("BUDGET", selection.Budget), ("GROUP", selection.Group), ("GROUP_POOLED", selection.Pooled),
            ("GROUP_MEAN", selection.Mean), ("POOL_NORM", selection.PoolNormEps > 0f), ("POOL_EPS", selection.PoolNormEps), ("POOL_ROPE", selection.PoolRopeDims),
            ("POOL_BASE", selection.PoolRopeBase), ("POOL_GPTJ", selection.PoolRopeGptj), ("POOL_LAST", selection.PoolRopeLast), ("OWN_GROUP", selection.OwnGroup),
            ("POOL_MROPE", positions is not null), ("PSEC0", (long)sections[0]), ("PSEC1", (long)sections[1]), ("PSEC2", (long)sections[2]),
            ("PSEC3", (long)sections[3]), ("PIMROPE", selection.PoolRopeInterleaved),
            ("LOCAL", selection.Local), ("SINK", selection.Sink), ("KEY_NVFP4", selection.Nvfp4), ("TAIL", selection.Tail), ("PER_HEAD", selection.PerHead), ("WIDTH", selection.Width), ("CTX", context),
            ("KEY_F16", keys.Type == DataType.F16), ("WG", IndexerWorkgroup), ("RT_N_PAST", seq is null ? Slot(n) : 0),
            ("KV_COMP", compression), ("COMP_SLOT_CTX", seq is null || compression == 1 ? 0 : SlotContext(n, keys)),
            .. candidates is null ? [] : (IEnumerable<(string, object)>)[("CAND_GROUP", (long)selection.CandidateGroup), ("CAND_M", candidates.Shape[^1])],
            .. blockKeys ? (IEnumerable<(string, object)>)[("BLOCK_KEYS", true), ("BK_KC", dims % 32 == 0 ? 32L : 16L), ("SLICE_ROWS", sliceRows)] : []]);
        var scoreKernel = Lib("indexer.slang", "index_scores", macros);
        // Rows alone in their runs (decode): index_scores_row instead of index_block_keys + the tiled product, when every row of the step is
        // (as many runs as rows). It scores any row correctly (each row reads its own slot), but rereads the keys per row: runs of several
        // rows share the block keys.
        int rowLanes = blockKeys && (seq is null || runs is not null) ? IndexerRowScoreLanes(dims, selection.PoolRopeDims) : 0;
        var rowKernel = rowLanes > 0
            ? Lib("indexer.slang", "index_scores_row", new Dictionary<string, string>(macros, StringComparer.Ordinal) { ["RS_LANES"] = rowLanes.ToString(CultureInfo.InvariantCulture) })
            : null;
        Func<Bindings, bool> lone = rowKernel is null ? _ => false : runs is null ? b => Rows(b, q) == 1 : b => Rows(b, runs) == Rows(b, q);
        var selectKernel = Lib("indexer.slang", "index_select", IndexerSelectMacros(macros, groups, selection.Budget / selection.Group, candidates is not null));
        TensorRef[] tables = PresentTables(seq, pages);
        TensorRef[] keyInputs = [keys, .. gate is null ? [] : (TensorRef[])[gate], .. poolNorm is null ? [] : (TensorRef[])[poolNorm],
            .. candidates is null ? [] : (TensorRef[])[candidates], .. positions is null ? [] : (TensorRef[])[positions]];
        KernelArg[] Args(long first) => [Pointer(q), Pointer(keys), Pointer(weights ?? q), Pointer(gate ?? q), Pointer(poolNorm ?? q), Pointer(candidates ?? q),
            Pointer(positions ?? q), Pointer(scores), Pointer(blocks ?? scores), Pointer(output), new PointerArg(_runtime, 0), .. SeqArgs(seq, pages), .. runGrid ? (KernelArg[])[Pointer(runs!)] : [], TokenArg(q),
            new UIntArg((uint)first)];
        if (blocks is not null)
        {
            // The mean keys of every group the batch sees, once for all row slices: one grid row per run (BK_RUNS), per query row without
            // a runs table (only each run's last row works), one for a single sequence.
            var blockKernel = Lib("indexer.slang", "index_block_keys", macros);
            Func<Bindings, uint> gridRows = runGrid ? b => (uint)Rows(b, runs!) : seq is null ? _ => 1u : b => (uint)Rows(b, q);
            Emit($"indexer block keys {n.Output.Name}", [n],
                [new KernelVariant(b => Rows(b, q) > 0 && !lone(b), blockKernel, b => new Grid(Grid.Div(groups, IndexerWorkgroup / dims), gridRows(b)))],
                Args(0), [.. keyInputs, .. tables, .. runGrid ? (TensorRef[])[runs!] : []], [blocks]);
        }

        for (long firstRow = 0; firstRow < maxRows; firstRow += sliceRows)
        {
            long first = firstRow;
            KernelArg[] args = Args(first);
            TensorRef[] inputs = [q, .. blocks is null || rowKernel is not null ? keyInputs : [], .. blocks is null ? [] : (TensorRef[])[blocks],
                .. weights is null ? [] : (TensorRef[])[weights], .. tables];
            Func<Bindings, long> rows = b => Math.Min(sliceRows, Rows(b, q) - first);
            Func<Bindings, Grid> grid = blocks is null
                ? b => new Grid(Grid.Div(groups, IndexerWorkgroup), (uint)rows(b))
                : b => new Grid(Grid.Div(groups, IndexerTileGroups), Grid.Div(rows(b), tileRows));
            KernelVariant[] scoreVariants = rowKernel is null
                ? [new KernelVariant(b => Rows(b, q) > first, scoreKernel, grid)]
                : [new KernelVariant(b => Rows(b, q) > first && lone(b), rowKernel, b => new Grid(Grid.Div(groups, IndexerWorkgroup / rowLanes), (uint)rows(b))),
                    new KernelVariant(b => Rows(b, q) > first, scoreKernel, grid)];
            Emit($"indexer scores {n.Output.Name}", [n], scoreVariants, args, inputs, [scores]);
            Emit($"indexer select {n.Output.Name}", [n],
                [new KernelVariant(b => Rows(b, q) > first, selectKernel, b => new Grid((uint)(rows(b) * selectionHeads)))],
                args, [scores, .. candidates is null ? [] : (TensorRef[])[candidates], .. tables], [output]);
        }
    }

    /// <summary>
    /// Lanes per group of <c>index_scores_row</c> (#2689; 0 = not available): 16 (8 when <paramref name="dims"/> is not a multiple of 128),
    /// so that a lane holds a multiple of 8 channels, the neox partners of the <paramref name="ropeDims"/> rotated channels sit whole lanes
    /// apart and every lane computes the same number of the group's rotation angles; subgroup operations on subgroups of whole groups.
    /// </summary>
    private int IndexerRowScoreLanes(long dims, long ropeDims)
    {
        int sg = _opt.SubgroupSize;
        if (!DiagnosticSwitches.IndexerRowScores || !_opt.Has(DeviceFeatures.SubgroupOps) || sg < 8 || (sg & (sg - 1)) != 0 || sg > IndexerWorkgroup)
        {
            return 0;
        }

        foreach (int lanes in (int[])[16, 8])
        {
            long perLane = dims / lanes;
            bool rope = ropeDims == 0 || (ropeDims <= dims && ropeDims / 2 % perLane == 0 && ropeDims / 2 % lanes == 0 && perLane % (ropeDims / 2 / lanes) == 0);
            if (dims % (8 * lanes) == 0 && lanes <= sg && rope)
            {
                return lanes;
            }
        }

        return 0;
    }

    /// <summary>
    /// The macros of <c>index_select</c>: with subgroup operations (and no candidates row) its subgroup form (<c>SELECT_SG</c>, #2689) on a
    /// workgroup of 256 threads, doubled up to <see cref="IndexerSelectWorkgroupMax"/> (Metal: 256, #569; the device's
    /// <see cref="LoweringOptions.MaxWorkgroupThreads"/>) while a thread keeps more than 8 of the row's <paramref name="groups"/> keys.
    /// </summary>
    private Dictionary<string, string> IndexerSelectMacros(Dictionary<string, string> macros, long groups, long kept, bool candidates)
    {
        int maxWorkgroup = Math.Min(_opt.MaxWorkgroupThreads, _opt.Target == ShaderTarget.Metal ? TopKLongWorkgroupMetal : IndexerSelectWorkgroupMax);
        int wg = IndexerWorkgroup;
        while (2 * wg <= maxWorkgroup && (groups + wg - 1) / wg > 8)
        {
            wg <<= 1;
        }

        // Two buffers of 2048 bins, two bitmaps of the groups, the picked groups and the per-subgroup sums.
        long sharedBytes = 2 * 2048 * 4 + (groups + 31) / 32 * 8 + kept * 4 + 2L * wg / Math.Max(_opt.SubgroupSize, 1) * 4 + 64;
        int sg = _opt.SubgroupSize;
        if (!DiagnosticSwitches.IndexerSelectSubgroup || candidates || !_opt.Has(DeviceFeatures.SubgroupOps) || sg < 1 || (sg & (sg - 1)) != 0
            || sg > IndexerWorkgroup || wg > (long)sg * sg || sharedBytes > _opt.MaxSharedMemory)
        {
            return macros;
        }

        long keys = (groups + wg - 1) / wg;
        return new Dictionary<string, string>(macros, StringComparer.Ordinal)
        {
            ["WG"] = wg.ToString(CultureInfo.InvariantCulture),
            ["SELECT_SG"] = "1",
            ["SS_KEYS"] = (keys > TopKRowKeysMax ? 0 : keys).ToString(CultureInfo.InvariantCulture),
        };
    }

    /// <summary>
    /// RoundNvfp4 (see <c>StandardOps.RoundNvfp4</c>, kernel in nvfp4.slang): one thread per group of 16 values of the dense f32 input; the row
    /// count may be symbolic.
    /// </summary>
    private void LowerRoundNvfp4(Node n)
    {
        var x = AsDenseF32(Ref(n.Inputs[0]), "nvfp4");
        var y = Produce(n.Output);
        var kernel = Lib("nvfp4.slang", "main", Macros());
        long inner = x.Shape.Skip(1).Aggregate(1L, (s, d) => s * d);
        var tx = x;
        Emit($"round_nvfp4 {n.Output.Name}", [n], [Always(kernel, b => new Grid(Grid.Div(Rows(b, tx) * inner / 16, 128)))],
            [Pointer(x), Pointer(y), CountArg(x, inner)], [x], [y]);
    }
}
