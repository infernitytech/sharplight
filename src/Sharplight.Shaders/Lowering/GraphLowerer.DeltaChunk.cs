using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

public sealed partial class GraphLowerer
{
    /// <summary>Rows per chunk of the chunked delta rule (fixed by <c>chunked.slang</c>).</summary>
    private const int DeltaChunkRows = 64;

    /// <summary>Scratch shared by every chunked delta-rule launch (the layers run one after another).</summary>
    private BufferDecl? _deltaChunkScratch;

    /// <summary>
    /// Operand parts (1 = f16, 2 = f16 hi + lo), state columns per workgroup and threads per workgroup of the sequential pass
    /// of the chunked delta rule; <paramref name="LongColumns"/> / <paramref name="LongThreads"/>, when positive, the pass's plan for
    /// batches of at least <see cref="DeltaChunkLongRows"/> rows (CUDA SSD).
    /// </summary>
    private readonly record struct DeltaChunkPlan(int Parts, int Columns, int StateThreads, int LongColumns = 0, int LongThreads = 0);

    /// <summary>
    /// Rows from which CUDA's SSD state pass takes 32 columns with four subgroups instead of 64 with eight (granite-4.0-h-tiny,
    /// RTX PRO 4500, state pass µs 64 x 8 / 32 x 4: T = 2048 287 / 297, 4096 653 / 611, 8192 1331 / 1231; benchmarks §205). Two
    /// resident workgroups per multiprocessor hide the longer fragment loads of long prompts better.
    /// </summary>
    private const long DeltaChunkLongRows = 3072;

    /// <summary>
    /// The chunked (WY-form, tensor-core) gated delta rule for long runs, or null when the device or the head sizes do not
    /// allow it. Needs f16 cooperative matrices on 32-wide subgroups, head sizes that are multiples of 16 and the tiles in
    /// shared memory. Precision: f32 activations get the two-part f16 split (about 22 mantissa bits) unless reduced
    /// precision is allowed, which takes one f16 product per step. <paramref name="ssd"/>: the plan of the Mamba-2 SSD form, which on
    /// CUDA takes whole 64-column heads per workgroup where they fit.
    /// </summary>
    private DeltaChunkPlan? ChunkedDeltaPlan(long dk, long dv, bool ssd = false)
    {
        if (!DiagnosticSwitches.DeltaChunked || !_opt.Has(DeviceFeatures.MatrixF16) || !_opt.Has(DeviceFeatures.Float16)
            || !_opt.Has(DeviceFeatures.SubgroupOps) || _opt.SubgroupSize != 32 || dk % 16 != 0 || dv % 16 != 0 || dk > 256)
        {
            return null;
        }

        int parts = DiagnosticSwitches.DeltaChunkParts is 1 or 2 ? DiagnosticSwitches.DeltaChunkParts : HalfActivations ? 1 : 2;
        // SSD on CUDA: 64 columns with eight subgroups below DeltaChunkLongRows rows (the SSD pass has no step 4; benchmarks §136 /
        // §205), 32 x 4 from there. The delta rule keeps 32 columns on CUDA too: with #164's word loads 32 x 4 beats 64 x 8 there
        // (Qwen3.6-35B-A3B, T = 2048: 428 vs 455 us). Vulkan keeps 32 (not re-measured, #177).
        bool wide = ssd && _opt.Target == ShaderTarget.Ptx;
        int[] candidates = DiagnosticSwitches.DeltaChunkColumns > 0 ? [DiagnosticSwitches.DeltaChunkColumns] : wide ? [64, 32, 16] : [32, 16];
        foreach (int columns in candidates)
        {
            if (columns % 16 == 0 && dv % columns == 0 && DeltaChunkSharedBytes(dk, columns, parts) <= _opt.MaxSharedMemory
                && DeltaChunkPrepSharedBytes() <= _opt.MaxSharedMemory)
            {
                // Four subgroups for the two-part form on 32 columns: fewer registers, so two workgroups fit on a
                // multiprocessor, which outweighs the halved parallelism inside one (27B at T = 2048: 520 vs 609 us); the
                // one-part form and 16 columns are faster with eight (242 vs 290 us).
                int threads = DiagnosticSwitches.DeltaChunkThreads is 128 or 256 ? DiagnosticSwitches.DeltaChunkThreads
                    : parts == 2 && columns >= 32 && !(wide && columns == 64) ? 128 : 256;
                bool longPlan = wide && columns == 64 && DiagnosticSwitches.DeltaChunkColumns == 0 && DiagnosticSwitches.DeltaChunkThreads == 0
                                && dv % 32 == 0 && DeltaChunkSharedBytes(dk, 32, parts) <= _opt.MaxSharedMemory;
                return longPlan ? new DeltaChunkPlan(parts, columns, threads, 32, parts == 2 ? 128 : 256) : new DeltaChunkPlan(parts, columns, threads);
            }
        }

        return null;
    }

    /// <summary>
    /// Shared memory of <c>delta_chunk_state</c>: f16 state / U' planes, R / U planes, f32 staging, and G and dt (double-buffered
    /// on CUDA) with the per-chunk dt maxima.
    /// </summary>
    private static long DeltaChunkSharedBytes(long dk, int columns, int parts)
    {
        long rowStride = columns + 8;
        return parts * Math.Max(dk, DeltaChunkRows) * rowStride * 2 + parts * DeltaChunkRows * rowStride * 2
               + Math.Max(2L * DeltaChunkRows, dk) * columns * 4 + 4L * DeltaChunkRows * 4 + 16;
    }

    /// <summary>Shared memory of <c>delta_chunk_prep</c>: two f32 64x68 tiles, G and beta.</summary>
    private static long DeltaChunkPrepSharedBytes() => 2L * DeltaChunkRows * (DeltaChunkRows + 4) * 4 + 2 * DeltaChunkRows * 4;

    /// <summary>
    /// Emits the three launches of the chunked delta rule (<c>chunked.slang</c>): normalized f16 q / k planes, the per-chunk
    /// triangular solve (all chunks in parallel), and the pass over the chunks that carries the state. They run when a
    /// sequence can have at least <paramref name="chunkMin"/> rows; multi-sequence batches serve the shorter runs with the
    /// token-by-token kernel in the same step. <paramref name="rowsPerSymbol"/>: token rows per unit of q's symbolic outer
    /// dimension (LinearAttention views its [N, T, ...] operands as N·T rows); <paramref name="maxRunRows"/>, when positive, bounds
    /// every run's row count (the chunk grid of the triangular solve then covers one run instead of the whole batch).
    /// <paramref name="ssd"/>: the Mamba-2 selective scan (macro <c>SSD</c>, see <c>chunked.slang</c>): q = C, k = B, v = x, g = the raw
    /// dt, beta = the dt bias, plus A and D per head; G and dt then take two planes of the decay scratch. <paramref name="valueHeads"/>,
    /// when positive, is the value-head count HV of the launches instead of v's head count (LinearAttention's virtual heads, <c>KV_REP</c>).
    /// <paramref name="prepGroup"/>: virtual heads per <c>delta_chunk_prep</c> workgroup (<c>KV_SHARED</c>: one workgroup per key/value head).
    /// </summary>
    private void EmitChunkedDeltaRule(Node[] nodes, DeltaChunkPlan plan, Dictionary<string, string> common, int chunkMin,
        TensorRef q, TensorRef k, TensorRef v, TensorRef g, TensorRef beta, TensorRef st, TensorRef o, TensorRef? runs, TensorRef? snapshots = null,
        long rowsPerSymbol = 1, long maxRunRows = 0, (TensorRef A, TensorRef D)? ssd = null, long valueHeads = 0, long prepGroup = 1)
    {
        // A static view already counts every row.
        long perSymbol = q.Symbol is null ? 1 : rowsPerSymbol;
        long QRows(Bindings b) => Rows(b, q) * perSymbol;
        long hk = q.Shape[1];
        long dk = q.Shape[2];
        long hv = valueHeads > 0 ? valueHeads : v.Shape[1];
        long dv = v.Shape[2];
        long scratchRows = q.Shape[0] + DeltaChunkRows;
        long qkBytes = Align256(plan.Parts * 2L * scratchRows * hk * dk * 2);
        long tpBytes = Align256(plan.Parts * 2L * scratchRows * hv * DeltaChunkRows * 2);
        long gBytes = Align256((ssd is null ? 1 : 2) * scratchRows * hv * 4);
        int segments = ssd is not null && st.Type == DataType.F32 && snapshots is null && valueHeads == 0 ? SsdSegmentsFor(plan, hv, dv, dk) : 1;
        // Segmented state pass (chunked.slang SEG_PLANES): end states and log decays (f32), then the incoming states as f16 planes.
        long segBytes = segments > 1 ? Align256((segments * hv * (dv * dk + 1) + 63) / 64 * 64 * 4 + (segments - 1) * plan.Parts * dk * hv * dv * 2) : 0;
        _deltaChunkScratch ??= NewBuffer(BufferKind.Activations, "delta-chunk", 0);
        _deltaChunkScratch.Bytes = Math.Max(_deltaChunkScratch.Bytes, qkBytes + tpBytes + gBytes + segBytes);
        var qkPlanes = new TensorRef(_deltaChunkScratch, 0, DataType.F16, [qkBytes / 2], [1], null);
        var tpPlanes = new TensorRef(_deltaChunkScratch, qkBytes, DataType.F16, [tpBytes / 2], [1], null);
        var cumDecay = new TensorRef(_deltaChunkScratch, qkBytes + tpBytes, DataType.F32, [gBytes / 4], [1], null);
        var segScratch = new TensorRef(_deltaChunkScratch, qkBytes + tpBytes + gBytes, DataType.F32, [Math.Max(segBytes / 4, 1)], [1], null);

        var macros = new Dictionary<string, string>(common, StringComparer.Ordinal);
        foreach (var (key, value) in Macros(("PARTS", plan.Parts), ("BV", plan.Columns), ("STATE_THREADS", plan.StateThreads), ("SROWS", scratchRows), ("CHUNK_MIN", runs is null ? 0 : chunkMin)))
        {
            macros[key] = value;
        }

        foreach (var (key, value) in DiagnosticSwitches.DeltaChunkExtraMacros)
        {
            macros[key] = value;
        }

        // A run of chunkMin rows exists only if the batch has that many rows beyond one per other run.
        Func<Bindings, bool> when = runs is null ? b => QRows(b) >= chunkMin : b => QRows(b) - Rows(b, runs) + 1 >= chunkMin;
        uint Runs(Bindings b) => runs is null ? 1u : (uint)Rows(b, runs);
        KernelArg[] args = [Pointer(q), Pointer(k), Pointer(v), Pointer(g), Pointer(beta), Pointer(st), Pointer(o),
            Pointer(qkPlanes), Pointer(tpPlanes), Pointer(cumDecay), Pointer(segScratch), .. ssd is { } s ? [Pointer(s.A), Pointer(s.D)] : (KernelArg[])[],
            .. SeqArgs(runs, snapshots), TokenArg(q, perSymbol)];
        TensorRef[] ssdA = ssd is { } sa ? [sa.A] : [];
        TensorRef[] ssdD = ssd is { } sd ? [sd.D] : [];
        TensorRef[] runTable = SequenceTables(runs, null, null, snapshots);
        // A run keeping a snapshot inside starts with a shorter chunk (chunked.slang), so it may span one chunk more.
        long extraRows = snapshots is null ? 0 : DeltaChunkRows - 1;
        string name = nodes[^1].Outputs[0].Name;

        var qkKernel = Lib("chunked.slang", "delta_chunk_qk", macros);
        Emit($"delta_chunk {name}", nodes, [new KernelVariant(when, qkKernel, b => new Grid(Grid.Div(QRows(b) + DeltaChunkRows, 4), (uint)hk))],
            args, [q, k], [qkPlanes]);

        // SSD: one prep workgroup computes C Bᵀ once for `heads` heads of a B / C group; the variant is chosen per batch (SsdPrepHeads).
        uint PrepChunks(Bindings b) => Grid.Div((maxRunRows > 0 ? maxRunRows : QRows(b)) + extraRows, DeltaChunkRows);
        int[] headOptions = ssd is null ? [1] : SsdPrepHeadOptions(hv / hk);
        int PrepHeads(Bindings b) => SsdPrepHeads(headOptions, hv, Grid.Div(QRows(b), DeltaChunkRows));
        var prepVariants = headOptions.Select(heads =>
        {
            var prepMacros = new Dictionary<string, string>(macros, StringComparer.Ordinal);
            foreach (var (key, value) in Macros(("SSD_HPW", heads)))
            {
                prepMacros[key] = value;
            }

            var kernel = Lib("chunked.slang", "delta_chunk_prep", prepMacros);
            Func<Bindings, bool> selected = headOptions.Length == 1 ? when : b => when(b) && PrepHeads(b) == heads;
            return new KernelVariant(selected, kernel, b => new Grid((uint)(hv / heads / prepGroup), PrepChunks(b), Runs(b)));
        }).ToArray();
        Emit($"delta_chunk {name}", nodes, prepVariants,
            args, [qkPlanes, g, beta, .. ssdA, .. runTable], [tpPlanes, cumDecay]);

        var stateKernel = Lib("chunked.slang", "delta_chunk_state", macros);
        KernelVariant[] stateVariants;
        if (plan.LongColumns > 0)
        {
            // Short batches on the plan's columns, long ones on LongColumns / LongThreads (DeltaChunkLongRows).
            var longMacros = new Dictionary<string, string>(macros, StringComparer.Ordinal);
            foreach (var (key, value) in Macros(("BV", plan.LongColumns), ("STATE_THREADS", plan.LongThreads)))
            {
                longMacros[key] = value;
            }

            var longKernel = Lib("chunked.slang", "delta_chunk_state", longMacros);
            stateVariants =
            [
                new KernelVariant(b => when(b) && QRows(b) < DeltaChunkLongRows, stateKernel, b => new Grid((uint)hv, (uint)(dv / plan.Columns), Runs(b))),
                new KernelVariant(b => when(b) && QRows(b) >= DeltaChunkLongRows, longKernel, b => new Grid((uint)hv, (uint)(dv / plan.LongColumns), Runs(b))),
            ];
        }
        else
        {
            stateVariants = [new KernelVariant(when, stateKernel, b => new Grid((uint)hv, (uint)(dv / plan.Columns), Runs(b)))];
        }

        if (segments > 1)
        {
            // Long single runs: the segmented pass (SEGS) and its correction launch; other batches keep the plain variants.
            int segColumns = plan.LongColumns > 0 ? plan.LongColumns : plan.Columns;
            int segThreads = plan.LongColumns > 0 ? plan.LongThreads : plan.StateThreads;
            var segMacros = new Dictionary<string, string>(macros, StringComparer.Ordinal);
            foreach (var (key, value) in Macros(("BV", segColumns), ("STATE_THREADS", segThreads), ("SEGS", segments), ("FIX_CHUNKS", SsdFixChunks)))
            {
                segMacros[key] = value;
            }

            long segMinRows = DiagnosticSwitches.SsdSegmentMinRows > 0 ? DiagnosticSwitches.SsdSegmentMinRows : SsdSegmentMinRows;
            bool Segmented(Bindings b) => when(b) && Runs(b) == 1 && QRows(b) >= segMinRows;
            stateVariants = [.. stateVariants.Select(x => x with { When = b => x.When(b) && !Segmented(b) }),
                new KernelVariant(Segmented, Lib("chunked.slang", "delta_chunk_state", segMacros), _ => new Grid((uint)hv, (uint)(dv / segColumns), (uint)segments))];
            Emit($"delta_chunk {name}", nodes, stateVariants, args, [qkPlanes, tpPlanes, cumDecay, v, st, .. ssdD, .. runTable], [o, st, segScratch]);

            // state_passing: the incoming states of the segments after the first and the run's final state.
            Emit($"delta_chunk {name}", nodes, [new KernelVariant(Segmented, Lib("chunked.slang", "delta_chunk_segpass", segMacros),
                _ => new Grid((uint)(dk / 32), (uint)(hv * dv / 32), 1))], args, [segScratch, .. runTable], [segScratch, st]);

            // Workgroup z corrects SsdFixChunks chunks of a segment after the first.
            uint FixChunks(Bindings b)
            {
                long chunks = (QRows(b) + DeltaChunkRows - 1) / DeltaChunkRows;
                long segChunks = (chunks + segments - 1) / segments;
                return (uint)((segments - 1) * ((segChunks + SsdFixChunks - 1) / SsdFixChunks));
            }

            // Columns of the [HV * DV] output row per correction workgroup: 16 per subgroup, within the heads of one key head.
            int fixSubgroups = DiagnosticSwitches.SsdFixSubgroups is 1 or 2 or 4 or 8 ? DiagnosticSwitches.SsdFixSubgroups : 8;
            while (fixSubgroups > 1 && dv * (hv / hk) % (fixSubgroups * 16) != 0)
            {
                fixSubgroups /= 2;
            }

            var fixMacros = new Dictionary<string, string>(segMacros, StringComparer.Ordinal);
            foreach (var (key, value) in Macros(("FIX_SG", fixSubgroups)))
            {
                fixMacros[key] = value;
            }

            var fixKernel = Lib("chunked.slang", "delta_chunk_segfix", fixMacros);
            Emit($"delta_chunk {name}", nodes, [new KernelVariant(Segmented, fixKernel, b => new Grid((uint)(hv * dv / (fixSubgroups * 16)), 1, FixChunks(b)))],
                args, [qkPlanes, cumDecay, segScratch, o, .. runTable], [o]);
            return;
        }

        Emit($"delta_chunk {name}", nodes, stateVariants, args, [qkPlanes, tpPlanes, cumDecay, v, st, .. ssdD, .. runTable], [o, st]);
    }

    /// <summary>Chunks one <c>delta_chunk_segfix</c> workgroup corrects (it loads the incoming state's fragments once for them).</summary>
    private static int SsdFixChunks => DiagnosticSwitches.SsdFixChunks > 0 ? DiagnosticSwitches.SsdFixChunks : 4;

    /// <summary>Rows of a single run from which the SSD state pass runs segmented (SsdSegmentsFor; benchmarks §224).</summary>
    private const long SsdSegmentMinRows = 1024;

    /// <summary>
    /// Segments the SSD state pass cuts a long single run into (Mamba-2 chunk_state / state_passing; <c>SEGS</c> in
    /// <c>chunked.slang</c>), 1 = not segmented: the sequential pass is latency-bound, one workgroup per (head, column block), so
    /// when those leave multiprocessors idle the run's chunks are split into segments that run in parallel and a correction launch
    /// adds the incoming state's part to the outputs of the later segments (f32 states only: a 16-bit state is rounded after every
    /// chunk, which the decomposition would not reproduce).
    /// </summary>
    private int SsdSegmentsFor(DeltaChunkPlan plan, long hv, long dv, long dk)
    {
        // The planes of delta_chunk_segpass / delta_chunk_segfix: 32 x 32 tiles of the state, 16-column tiles of the output row.
        if (dk % 32 != 0 || hv * dv % 32 != 0)
        {
            return 1;
        }

        if (DiagnosticSwitches.SsdSegments > 0)
        {
            return Math.Min(DiagnosticSwitches.SsdSegments, 8);
        }

        // CUDA only by default: Vulkan has not been measured (#423).
        if (!DiagnosticSwitches.SsdSegmented || _opt.ComputeUnits <= 0 || _opt.Target != ShaderTarget.Ptx)
        {
            return 1;
        }

        // The pass takes the time of its waves of workgroups: S segments run ceil(S w / slots) waves of 1 / S of the chunks (w =
        // workgroups of one segment; slots = resident workgroups, 2 per multiprocessor with four subgroups, else 1). The
        // correction adds about a fifth of the unsegmented pass for the segments after the first (the outputs' read-modify-write).
        // granite-4.0-h-350m (48 x 1 workgroups, RTX PRO 4500, 164 slots): 3 segments; granite-4.0-h-tiny (48 x 2): 3 (benchmarks §224).
        int columns = plan.LongColumns > 0 ? plan.LongColumns : plan.Columns;
        int threads = plan.LongColumns > 0 ? plan.LongThreads : plan.StateThreads;
        long workgroups = hv * (dv / columns), slots = (long)_opt.ComputeUnits * (threads <= 128 ? 2 : 1);
        double Cost(int segs) => (double)((segs * workgroups + slots - 1) / slots) / segs + SsdSegmentCorrectionCost * (segs - 1) / segs;
        int best = 1;
        for (int segs = 2; segs <= 4; segs++)
        {
            if (Cost(segs) < Cost(best) - 0.05)
            {
                best = segs;
            }
        }

        return best;
    }

    /// <summary>Time of the segmented pass's correction over all rows, relative to the unsegmented state pass (benchmarks §224: 0.15-0.21).</summary>
    private const double SsdSegmentCorrectionCost = 0.2;

    /// <summary>Workgroups of the SSD form's <c>delta_chunk_prep</c> below which it takes fewer heads per workgroup.</summary>
    private const long SsdPrepMinWorkgroups = 64;

    /// <summary>
    /// Heads per workgroup the SSD form's <c>delta_chunk_prep</c> is compiled for (divisors of the heads per B / C group, ascending):
    /// about an eighth, half and all of a group's heads, or only <c>SHARPLIGHT_SSD_PREP_HEADS</c>.
    /// </summary>
    private static int[] SsdPrepHeadOptions(long headsPerGroup)
    {
        static int Divisor(long of, long atMost)
        {
            long d = Math.Clamp(atMost, 1, of);
            while (of % d != 0)
            {
                d--;
            }

            return (int)d;
        }

        if (DiagnosticSwitches.SsdPrepHeads > 0)
        {
            return [Divisor(headsPerGroup, DiagnosticSwitches.SsdPrepHeads)];
        }

        return new[] { Divisor(headsPerGroup, headsPerGroup / 8), Divisor(headsPerGroup, headsPerGroup / 2), (int)headsPerGroup }
            .Distinct().Order().ToArray();
    }

    /// <summary>
    /// Heads per <c>delta_chunk_prep</c> workgroup for a batch of <paramref name="chunks"/> chunks: the most heads that still leave
    /// <see cref="SsdPrepMinWorkgroups"/> workgroups. The redundant C Bᵀ per workgroup is the fixed cost, the per-head P writes the
    /// rest (granite-4.0-h-tiny, 48 heads, RTX PRO 4500: 6 heads at T = 512, 24 at 2048, 48 at 8192; benchmarks §136).
    /// </summary>
    private static int SsdPrepHeads(int[] options, long heads, long chunks)
    {
        for (int i = options.Length - 1; i > 0; i--)
        {
            if (heads / options[i] * chunks >= SsdPrepMinWorkgroups)
            {
                return options[i];
            }
        }

        return options[0];
    }

    private static long Align256(long bytes) => (bytes + 255) / 256 * 256;
}
