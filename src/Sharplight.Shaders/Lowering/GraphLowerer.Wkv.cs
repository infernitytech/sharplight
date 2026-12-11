using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Support check of the RWKV recurrences: all token inputs and <c>u</c> are f32, the state (the last of the
    /// <paramref name="inputs"/>) f32, f16 or bf16 (anything else is partitioned to the CPU provider).
    /// </summary>
    private static OpSupport SupportsWkv(Node node, int inputs)
    {
        for (int i = 0; i < inputs - 1; i++)
        {
            if (node.Inputs[i].Type != DataType.F32)
            {
                return OpSupport.No($"{node.Op.Name} needs f32 inputs, got {node.Inputs[i].Type} for {node.Inputs[i].Name}");
            }
        }

        var state = node.Inputs[inputs - 1];
        return IsRecurrentStateType(state.Type) ? OpSupport.Yes : OpSupport.No($"{node.Op.Name} state must be f32, f16 or bf16, got {state.Type}");
    }

    /// <summary>RWKV-7 recurrence: one workgroup per (head, block of state rows, run); the state is updated in place.</summary>
    private void LowerWkv7(Node n) => LowerWkv(n, "wkv7", stateInput: 6);

    /// <summary>RWKV-6 recurrence: same decomposition as <see cref="LowerWkv7"/>.</summary>
    private void LowerWkv6(Node n) => LowerWkv(n, "wkv6", stateInput: 5);

    private void LowerWkv(Node n, string entry, int stateInput)
    {
        // Token inputs first (dense [T, H, N]), then for Wkv6 the bonus u [H, N]; Wkv7 has two more token inputs (a, b) before the state.
        var tokenInputs = n.Inputs.Take(stateInput).Select((v, i) => EnsureDense(Ref(v), $"{entry}-{i}")).ToArray();
        var state = Ref(n.Inputs[stateInput]);
        var runs = RecurrentRuns(n, stateInput + 1);
        var (commits, records, rollback) = RollbackBindings(n);
        var (snaps, snapshot) = SnapshotBindings(n);
        var y = Produce(n.Output);
        long H = tokenInputs[0].Shape[1];
        long N = tokenInputs[0].Shape[2];
        int lanesPerRow = _opt.Has(DeviceFeatures.SubgroupOps) ? Math.Min(DiagnosticSwitches.WkvLanesPerRow, _opt.SubgroupSize) : 1;
        while (N % lanesPerRow != 0 && lanesPerRow > 1)
        {
            lanesPerRow /= 2;
        }

        long rowsPerBlock = Math.Min(DiagnosticSwitches.WkvRowsPerBlock, N);
        while (rowsPerBlock > 1 && (N % rowsPerBlock != 0 || rowsPerBlock * lanesPerRow > 256))
        {
            rowsPerBlock /= 2;
        }

        // Chunked form (wkv7_chunked.slang) for long runs; in the rollback form after the token-by-token kernel (which replays the
        // committed rows), for runs longer than any tentative one.
        bool chunked = entry == "wkv7" && WkvChunkable(N);
        int chunkMin = WkvChunkMinRows;
        if (records is not null)
        {
            chunkMin = Math.Max(chunkMin, (int)records.Shape[2] + 1);
        }

        if (chunked && records is null)
        {
            EmitChunkedWkv7(n, tokenInputs, state, y, runs, snaps, snapshot, chunkMin);
        }

        long timeBlock = Math.Clamp(1024 / N, 1, 16);
        var k = Lib("wkv.slang", entry, Macros([("H", H), ("N", N), ("LPR", lanesPerRow), ("RB", rowsPerBlock), ("TB", timeBlock), ("MULTI_SEQ", runs is not null),
            ("STATE_FMT", RecurrentStateFormat(state.Type)), ("SEQ_MAX_ROWS", chunked && runs is not null ? chunkMin - 1 : 0), .. rollback, .. snapshot]));

        // Wkv7: r, w, k, v, a, b; Wkv6: r, k, v, w and u. The kernel binds (r, w, k, v, a-or-u, b-or-unused).
        TensorRef[] bound = entry == "wkv7"
            ? tokenInputs
            : [tokenInputs[0], tokenInputs[3], tokenInputs[1], tokenInputs[2], tokenInputs[4], tokenInputs[4]];
        Func<Bindings, bool> when = !chunked || runs is not null ? _ => true : bd => Rows(bd, tokenInputs[0]) < chunkMin;
        Emit($"{entry} {n.Output.Name}", [n],
            [new KernelVariant(when, k, b => new Grid((uint)H, (uint)(N / rowsPerBlock), runs is null ? 1u : (uint)Rows(b, runs)))],
            [.. bound.Select(r => Pointer(r)), Pointer(state), Pointer(y), .. SeqArgs(runs, commits, records, snaps), TokenArg(tokenInputs[0])],
            [.. tokenInputs, state, .. SequenceTables(runs, commits, records, snaps)], [y, state, .. records is null ? [] : (TensorRef[])[records]]);
        if (chunked && records is not null)
        {
            EmitChunkedWkv7(n, tokenInputs, state, y, runs, snaps, snapshot, chunkMin);
        }
    }

    /// <summary>
    /// Value channels per workgroup of the chunked Wkv7 scan: 16 on CUDA (rwkv7-g1h-1.5b, RTX PRO 4500, T = 2048 / 8192: scan 198 / 800 us
    /// instead of 209 / 852 with 8, benchmarks §207), 8 on Vulkan (RTX 4090, T = 512 / 2048 /
    /// 8192: scan 28 / 104 / 440 us instead of 35 / 114 / 438 with 16, §207.1); <c>SHARPLIGHT_WKV_CHUNK_BV</c> forces one.
    /// </summary>
    private int WkvChunkColumns => DiagnosticSwitches.WkvChunkColumns > 0 ? DiagnosticSwitches.WkvChunkColumns : _opt.Target == ShaderTarget.Ptx ? 16 : 8;

    /// <summary>Rows per chunk of the chunked Wkv7 form (fixed by <c>wkv7_chunked.slang</c>).</summary>
    private const int WkvChunkRows = 32;

    /// <summary>Scratch shared by every chunked Wkv7 launch (the layers run one after another).</summary>
    private BufferDecl? _wkvChunkScratch;

    /// <summary>
    /// Rows of a run from which the chunked Wkv7 form serves it by default. Unprofiled prefill of rwkv7-g1h 1.5b / 7.2b: RTX 4090, Vulkan
    /// -4 / -2 % at 64 rows, ties at 128, gains from 256 on (benchmarks §207.1); RTX PRO 6000 Blackwell, CUDA -3.1 / -3.6 % at 64,
    /// +6.0 / +0.2 % at 128 (§207.2); kernel times alone put the crossover higher. CUDA before compute capability 9.0 (no
    /// <see cref="DeviceFeatures.TensorCopies"/>) takes <see cref="WkvChunkPreHopperMinRows"/>. <c>SHARPLIGHT_WKV_CHUNK=1</c> takes it from
    /// <see cref="DiagnosticSwitches.DeltaChunkMinRows"/> rows on.
    /// </summary>
    private const int WkvChunkDefaultMinRows = 128;

    /// <summary>
    /// <see cref="WkvChunkDefaultMinRows"/> of CUDA devices without <see cref="DeviceFeatures.TensorCopies"/> (Ada, Ampere). RTX 4090, CUDA,
    /// unprofiled prefill of rwkv7-g1h 1.5b / 7.2b, median of 9 rounds: -1.2 / -3.2 % at 128 rows (7.2b loses in 8 of 9 rounds),
    /// +0.7 / +1.1 % at 160, +2.9 / +1.7 % at 192 (benchmarks §207.3).
    /// </summary>
    private const int WkvChunkPreHopperMinRows = 160;

    /// <summary>Rows of a run from which the chunked Wkv7 form serves it.</summary>
    private int WkvChunkMinRows
    {
        get
        {
            int min = Math.Max(1, DiagnosticSwitches.DeltaChunkMinRows);
            int defaultMin = _opt.Target == ShaderTarget.Ptx && !_opt.Has(DeviceFeatures.TensorCopies) ? WkvChunkPreHopperMinRows : WkvChunkDefaultMinRows;
            return DiagnosticSwitches.WkvChunkForced ? min : Math.Max(min, defaultMin);
        }
    }

    /// <summary>
    /// Whether the chunked Wkv7 form applies: head size 64 (every RWKV-7 release), switches on, 32-wide subgroups (lane shuffles of
    /// the prep kernel) and the f32 tiles of its kernels in shared memory. Plain f32 arithmetic otherwise (no matrix units).
    /// </summary>
    private bool WkvChunkable(long n)
    {
        return DiagnosticSwitches.DeltaChunked && DiagnosticSwitches.WkvChunked && n == 64 && WkvChunkColumns is 8 or 16
               && _opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize == 32 && Wkv7ChunkSharedBytes <= _opt.MaxSharedMemory;
    }

    /// <summary>
    /// Shared memory of <c>wkv7_chunk_prep</c> (N = 64, the largest of the three kernels): four f32 [32][32] matrices and four [32][64]
    /// tiles, which also hold the five [32][64] input tiles of its first steps (48 KB, so it fits NVIDIA Vulkan's limit).
    /// </summary>
    private const long Wkv7ChunkSharedBytes = (4L * WkvChunkRows * WkvChunkRows + 4 * WkvChunkRows * 64) * 4;

    /// <summary>
    /// The three launches of the chunked Wkv7 form: the chunk-parallel prep (intra-chunk matrices, solve, Qe / Yv / Ac / Hc), the
    /// sequential scan over each run's chunks (state only) and the chunk-parallel outputs from each chunk's start state. They run when a sequence can have at least <paramref name="chunkMin"/> rows;
    /// multi-sequence batches serve the shorter runs with the token-by-token kernel in the same step.
    /// </summary>
    private void EmitChunkedWkv7(Node n, TensorRef[] t, TensorRef state, TensorRef y, TensorRef? runs, TensorRef? snaps, (string, object)[] snapshot, int chunkMin)
    {
        var r = t[0];
        long H = r.Shape[1];
        long N = r.Shape[2];
        long bv = WkvChunkColumns;
        long maxRows = r.Shape[0];
        long scratchRows = maxRows + WkvChunkRows;
        long chunks = (maxRows + WkvChunkRows - 1) / WkvChunkRows;
        // Every chunked run has at least chunkMin rows and may add a partial first (snapshot) chunk, one cut at its second snapshot and a
        // partial last chunk.
        long slots = runs is null ? chunks + 1 : chunks + 3 * ((maxRows + chunkMin - 1) / chunkMin) + 1;
        long qeBytes = Align256(scratchRows * H * N * 4);
        long acBytes = Align256(slots * H * (2 * N * N + N) * 4);
        _wkvChunkScratch ??= NewBuffer(BufferKind.Activations, "wkv-chunk", 0);
        _wkvChunkScratch.Bytes = Math.Max(_wkvChunkScratch.Bytes, qeBytes + acBytes);
        var qe = new TensorRef(_wkvChunkScratch, 0, DataType.F32, [qeBytes / 4], [1], null);
        var ac = new TensorRef(_wkvChunkScratch, qeBytes, DataType.F32, [acBytes / 4], [1], null);

        var macros = Macros([("H", H), ("N", N), ("BV", bv), ("SROWS", scratchRows), ("MULTI_SEQ", runs is not null), ("CHUNK_MIN", runs is null ? 0 : chunkMin),
            ("STATE_FMT", RecurrentStateFormat(state.Type)), .. snapshot]);
        Func<Bindings, bool> when = runs is null ? b => Rows(b, r) >= chunkMin : b => Rows(b, r) - Rows(b, runs) + 1 >= chunkMin;
        uint Runs(Bindings b) => runs is null ? 1u : (uint)Rows(b, runs);
        // A run keeping snapshots inside starts with a shorter chunk and has one cut at its second snapshot (wkv7_chunked.slang), so it
        // may span two chunks more.
        long extraRows = snaps is null ? 0 : 2 * WkvChunkRows - 1;
        KernelArg[] args = [.. t.Select(x => Pointer(x)), Pointer(state), Pointer(y), Pointer(qe), Pointer(ac), .. SeqArgs(runs, snaps), TokenArg(r)];
        TensorRef[] tables = SequenceTables(runs, null, null, snaps);

        var prep = Lib("wkv7_chunked.slang", "wkv7_chunk_prep", macros);
        Emit($"wkv7_chunk {n.Output.Name}", [n],
            [new KernelVariant(when, prep, b => new Grid((uint)H, Grid.Div(Rows(b, r) + extraRows, WkvChunkRows), Runs(b)))],
            args, [.. t, .. tables], [qe, ac, y]);
        var scan = Lib("wkv7_chunked.slang", "wkv7_chunk_scan", macros);
        Emit($"wkv7_chunk {n.Output.Name}", [n],
            [new KernelVariant(when, scan, b => new Grid((uint)H, (uint)(N / bv), Runs(b)))],
            args, [ac, state, .. tables], [ac, state]);
        var output = Lib("wkv7_chunked.slang", "wkv7_chunk_out", macros);
        Emit($"wkv7_chunk {n.Output.Name}", [n],
            [new KernelVariant(when, output, b => new Grid((uint)H, Grid.Div(Rows(b, r) + extraRows, WkvChunkRows), Runs(b)))],
            args, [qe, ac, y, .. tables], [y]);
    }
}
