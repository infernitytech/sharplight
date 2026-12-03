using Sharplight.Graph;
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

    private BufferDecl? _indexerScratch;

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

        var macros = Macros([.. PageMacros(n, pages), ("MULTI_SEQ", seq is not null), ("SLOT_CTX", seq is null ? 0 : SlotContext(n, keys)),
            ("H", heads), ("D", dims), ("BUDGET", selection.Budget), ("GROUP", selection.Group), ("GROUP_POOLED", selection.Pooled),
            ("GROUP_MEAN", selection.Mean), ("POOL_NORM", selection.PoolNormEps > 0f), ("POOL_EPS", selection.PoolNormEps), ("POOL_ROPE", selection.PoolRopeDims),
            ("POOL_BASE", selection.PoolRopeBase), ("POOL_GPTJ", selection.PoolRopeGptj), ("POOL_LAST", selection.PoolRopeLast), ("OWN_GROUP", selection.OwnGroup),
            ("POOL_MROPE", positions is not null), ("PSEC0", (long)sections[0]), ("PSEC1", (long)sections[1]), ("PSEC2", (long)sections[2]),
            ("PSEC3", (long)sections[3]), ("PIMROPE", selection.PoolRopeInterleaved),
            ("LOCAL", selection.Local), ("SINK", selection.Sink), ("KEY_NVFP4", selection.Nvfp4), ("TAIL", selection.Tail), ("PER_HEAD", selection.PerHead), ("WIDTH", selection.Width), ("CTX", context),
            ("KEY_F16", keys.Type == DataType.F16), ("WG", IndexerWorkgroup), ("RT_N_PAST", seq is null ? Slot(n) : 0),
            ("KV_COMP", compression), ("COMP_SLOT_CTX", seq is null || compression == 1 ? 0 : SlotContext(n, keys)),
            .. candidates is null ? [] : (IEnumerable<(string, object)>)[("CAND_GROUP", (long)selection.CandidateGroup), ("CAND_M", candidates.Shape[^1])]]);
        var scoreKernel = Lib("indexer.slang", "index_scores", macros);
        var selectKernel = Lib("indexer.slang", "index_select", macros);
        for (long firstRow = 0; firstRow < maxRows; firstRow += sliceRows)
        {
            long first = firstRow;
            KernelArg[] args = [Pointer(q), Pointer(keys), Pointer(weights ?? q), Pointer(gate ?? q), Pointer(poolNorm ?? q), Pointer(candidates ?? q), Pointer(positions ?? q), Pointer(scores), Pointer(output),
                new PointerArg(_runtime, 0), .. SeqArgs(seq, pages), TokenArg(q), new UIntArg((uint)first)];
            TensorRef[] tables = PresentTables(seq, pages);
            TensorRef[] inputs = [q, keys, .. weights is null ? [] : (TensorRef[])[weights], .. gate is null ? [] : (TensorRef[])[gate], .. poolNorm is null ? [] : (TensorRef[])[poolNorm],
                .. candidates is null ? [] : (TensorRef[])[candidates], .. positions is null ? [] : (TensorRef[])[positions], .. tables];
            Func<Bindings, long> rows = b => Math.Min(sliceRows, Rows(b, q) - first);
            Emit($"indexer scores {n.Output.Name}", [n],
                [new KernelVariant(b => Rows(b, q) > first, scoreKernel, b => new Grid(Grid.Div(groups, IndexerWorkgroup), (uint)rows(b)))],
                args, inputs, [scores]);
            Emit($"indexer select {n.Output.Name}", [n],
                [new KernelVariant(b => Rows(b, q) > first, selectKernel, b => new Grid((uint)(rows(b) * selectionHeads)))],
                args, [scores, .. candidates is null ? [] : (TensorRef[])[candidates], .. tables], [output]);
        }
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
