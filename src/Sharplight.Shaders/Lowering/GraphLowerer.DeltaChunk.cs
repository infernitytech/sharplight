using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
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
    private readonly record struct DeltaChunkPlan(int Parts, int Columns, int StateThreads, int LongColumns = 0, int LongThreads = 0)
    {
        /// <summary>The plan's columns and threads were forced by diagnostic switches: no fitting or segment-plan choice.</summary>
        public bool Forced { get; init; }
    }

    /// <summary>
    /// Columns a state pass takes, with eight subgroups, while its workgroups (heads x column blocks x runs) fit the
    /// device's compute units, narrowest first. A workgroup with a unit to itself runs its serial chunks faster the fewer columns it
    /// has and the more subgroups share them; once workgroups outnumber the units, the base plan (whose four-subgroup workgroups
    /// share units better) wins. RTX 4090, T = 2048, CUDA state pass µs at 16 x 8 / 32 x 8 / 32 x 4: 140 / 212 / 256 (granite-4.0-h-350m,
    /// 96 / 48 workgroups), 220 / 199 / 245 (granite-4.0-h-tiny, 192 / 96), 203 / 272 / 331 (Qwen3.5-0.8B; benchmarks §229; one part 16 x 8 over 32 x 8 -20 ... -38 %).
    /// RTX PRO 4500 (82 SMs, benchmarks §256), T = 2048: 350m 261 / 180 / 212 (32 x 8 fits), Qwen3.5-0.8B 302 / 285 / 350.
    /// RTX PRO 6000 (188 SMs, benchmarks §308), T = 2048, CUDA: 350m 159 / 217 / 254, tiny 320 / 218 / 256 (32 x 8 fits), Qwen3.5-0.8B 236 / 270 / 362,
    /// Qwen3.6-35B-A3B 379 / 286 / 370; Vulkan picks the same plans.
    /// </summary>
    private static readonly int[] s_deltaChunkFitColumns = [16, 32];

    /// <summary>Threads of the fitting state plans (<see cref="s_deltaChunkFitColumns"/>).</summary>
    private const int DeltaChunkFitThreads = 256;

    /// <summary>The fitting state plan's columns (<see cref="s_deltaChunkFitColumns"/>) for <paramref name="heads"/> workgroup rows
    /// (heads x runs) of <paramref name="dv"/> columns, 0 when the workgroups outnumber the compute units or the rule does not apply.</summary>
    private int DeltaChunkFitColumns(DeltaChunkPlan plan, long heads, long dv, long dk)
    {
        // Measured on NVIDIA devices only.
        if (plan.Forced || _opt.ComputeUnits <= 0 || !_opt.Has(DeviceFeatures.MatrixMmaLayout))
        {
            return 0;
        }

        foreach (int columns in s_deltaChunkFitColumns)
        {
            if (dv % columns == 0 && heads * (dv / columns) <= _opt.ComputeUnits && DeltaChunkSharedBytes(dk, columns, plan.Parts) <= _opt.MaxSharedMemory)
            {
                return columns;
            }
        }

        return 0;
    }

    /// <summary>
    /// Rows from which CUDA's SSD state pass takes 32 columns with four subgroups instead of 64 with eight (granite-4.0-h-tiny,
    /// RTX PRO 4500, state pass µs 64 x 8 / 32 x 4: T = 2048 287 / 297, 4096 653 / 611, 8192 1331 / 1231; benchmarks §205). Two
    /// resident workgroups per multiprocessor hide the longer fragment loads of long prompts better.
    /// </summary>
    private const long DeltaChunkLongRows = 3072;

    /// <summary>
    /// The chunked (WY-form, tensor-core) gated delta rule for long runs, or null when the device or the head sizes do not
    /// allow it. Needs f16 cooperative matrices on 32-wide subgroups, head sizes that are multiples of 16 and the tiles in
    /// shared memory. Precision: <see cref="DeltaChunkParts"/>. <paramref name="ssd"/>: the plan of the Mamba-2 SSD form, which on
    /// CUDA takes whole 64-column heads per workgroup where they fit. <paramref name="values"/>: the rule's value input, which decides
    /// the parts by the projection producing it (null: the SSD form, by the precision only).
    /// </summary>
    private DeltaChunkPlan? ChunkedDeltaPlan(long dk, long dv, bool ssd = false, Value? values = null)
    {
        if (!DiagnosticSwitches.DeltaChunked || !_opt.Has(DeviceFeatures.MatrixF16) || !_opt.Has(DeviceFeatures.Float16)
            || !_opt.Has(DeviceFeatures.SubgroupOps) || _opt.SubgroupSize != 32 || dk % 16 != 0 || dv % 16 != 0 || dk > 256)
        {
            return null;
        }

        int parts = DeltaChunkParts(values);
        // The base plan; launches whose workgroups fit the compute units take DeltaChunkFitColumns. SSD on CUDA: 64 columns with eight
        // subgroups below DeltaChunkLongRows rows (the SSD pass has no step 4; benchmarks §136 / §205), 32 x 4 from there. The delta
        // rule keeps 32 columns on CUDA too: with #164's word loads 32 x 4 beats 64 x 8 there (Qwen3.6-35B-A3B, T = 2048: 428 vs
        // 455 us). Vulkan's 48 KB of shared memory do not hold 64 columns of two parts (#422).
        bool wide = ssd && _opt.Target == ShaderTarget.Ptx;
        int[] candidates = DiagnosticSwitches.DeltaChunkColumns > 0 ? [DiagnosticSwitches.DeltaChunkColumns] : wide ? [64, 32, 16] : [32, 16];
        foreach (int columns in candidates)
        {
            if (columns % 16 == 0 && dv % columns == 0 && DeltaChunkSharedBytes(dk, columns, parts) <= _opt.MaxSharedMemory
                && DeltaChunkPrepSharedBytes(1) <= _opt.MaxSharedMemory)
            {
                // Four subgroups for the two-part form on 32 columns: fewer registers, so two workgroups fit on a
                // multiprocessor, which outweighs the halved parallelism inside one (27B at T = 2048: 520 vs 609 us); the
                // one-part form and 16 columns are faster with eight (242 vs 290 us).
                int threads = DiagnosticSwitches.DeltaChunkThreads is 128 or 256 ? DiagnosticSwitches.DeltaChunkThreads
                    : parts == 2 && columns >= 32 && !(wide && columns == 64) ? 128 : 256;
                bool longPlan = wide && columns == 64 && DiagnosticSwitches.DeltaChunkColumns == 0 && DiagnosticSwitches.DeltaChunkThreads == 0
                                && dv % 32 == 0 && DeltaChunkSharedBytes(dk, 32, parts) <= _opt.MaxSharedMemory;
                bool forced = DiagnosticSwitches.DeltaChunkColumns != 0 || DiagnosticSwitches.DeltaChunkThreads != 0;
                return (longPlan ? new DeltaChunkPlan(parts, columns, threads, 32, parts == 2 ? 128 : 256) : new DeltaChunkPlan(parts, columns, threads)) with { Forced = forced };
            }
        }

        return null;
    }

    /// <summary>
    /// Operand parts of the chunked delta rule: one f16 product per step (11 significant bits of q / k / v and the state's chunk
    /// operands, the state itself stays f32) or the two-part f16 split (hi·hi + (hi·lo + lo·hi), about 22 bits). One part at reduced
    /// precision, and for rules whose values come from a projection on non-f32 weights (bf16, f16, FP8, quantized; the
    /// <see cref="DeltaRuleFromRoundedWeights"/> rule) unless the precision is <see cref="MatrixPrecision.Full"/>; two parts otherwise
    /// (f32 checkpoints, the SSD form). The weights' rounding already bounds what those values carry, and the one-part form costs nothing
    /// measurable there: wikitext-2 perplexity over 8,192-token contexts Qwen3.5-0.8B bf16 15.9500 → 15.9497, KL to the two-part
    /// logits 5.3e-6, the same as changing the prompt step size from 2,048 to 512 rows (4.8e-6), and it does not grow over the
    /// context; while the rule takes half the time (Qwen3.8-27B-FP8 18.3 → 9.3 ms per 2,048-row step; docs/benchmarks.md §356).
    /// <c>SHARPLIGHT_DELTA_CHUNK_PARTS=1|2</c> overrides it.
    /// </summary>
    private int DeltaChunkParts(Value? values)
    {
        if (DiagnosticSwitches.DeltaChunkParts is 1 or 2)
        {
            return DiagnosticSwitches.DeltaChunkParts;
        }

        return _opt.Compile.AllowReducedPrecision || (values is not null && _opt.Compile.MatrixPrecision != MatrixPrecision.Full && DeltaRuleFromRoundedWeights(values)) ? 1 : 2;
    }

    /// <summary>
    /// Whether <paramref name="values"/> (a delta rule's value input) comes from a weight product on non-f32 weights: the first
    /// <c>MatMul</c> / <c>MatMulId</c> up the chain of first inputs (views, the causal conv1d, activations) has a 16-bit, 8-bit or
    /// quantized weight. False when no such product is within reach (graph inputs, f32 weights).
    /// </summary>
    internal static bool DeltaRuleFromRoundedWeights(Value values)
    {
        var v = values;
        for (int depth = 0; depth < 16 && v.Producer is { } p && p.Inputs.Length > 0; depth++)
        {
            if (p.Op.Name is "MatMul" or "MatMulId")
            {
                var w = p.Inputs[1];
                return w.Kind is ValueKind.Weight or ValueKind.Constant && w.Type != DataType.F32;
            }

            v = p.Inputs[0];
        }

        return false;
    }

    /// <summary>
    /// Shared memory of <c>delta_chunk_state</c>: f16 state / U' planes, R / U planes, f32 staging, and G and dt (double-buffered
    /// by the register split) with the per-chunk dt maxima.
    /// </summary>
    private static long DeltaChunkSharedBytes(long dk, int columns, int parts)
    {
        long rowStride = columns + 8;
        return parts * Math.Max(dk, DeltaChunkRows) * rowStride * 2 + parts * DeltaChunkRows * rowStride * 2
               + Math.Max(2L * DeltaChunkRows, dk) * columns * 4 + 4L * DeltaChunkRows * 4 + 16;
    }

    /// <summary>Shared memory of <c>delta_chunk_prep</c> for <paramref name="heads"/> value heads per workgroup: an f32 64x68 tile, G and
    /// beta per head (the SSD form needs less).</summary>
    private static long DeltaChunkPrepSharedBytes(int heads) => heads * (DeltaChunkRows * (DeltaChunkRows + 4) * 4L + 2 * DeltaChunkRows * 4);

    /// <summary>
    /// Value heads of one key head per <c>delta_chunk_prep</c> workgroup of the gated delta rule (<c>PREP_HPW</c>, #1108): the largest
    /// divisor of <paramref name="repeats"/> (value heads per key head) up to four whose tiles fit the shared memory. The workgroup
    /// computes K K^T and Q K^T once for them and runs their triangular solves side by side.
    /// RTX 4090, CUDA, 16 key / 48 value heads (Qwen3.8-27B), T = 2048, prep µs at 1 / 3 heads: see docs/benchmarks.md (#1108).
    /// </summary>
    private int DeltaChunkPrepHeads(long repeats)
    {
        int forced = DiagnosticSwitches.DeltaChunkPrepHeads;
        for (int heads = forced > 0 ? forced : 4; heads > 1; heads--)
        {
            if (repeats % heads == 0 && DeltaChunkPrepSharedBytes(heads) <= _opt.MaxSharedMemory)
            {
                return heads;
            }
        }

        return 1;
    }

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
    /// <paramref name="stateGroup"/>: disjoint-access group (<see cref="KernelLaunch.DisjointGroup"/>) of the unsegmented state pass, shared
    /// with the token-by-token launch serving the other runs of the step.
    /// </summary>
    private void EmitChunkedDeltaRule(Node[] nodes, DeltaChunkPlan plan, Dictionary<string, string> common, int chunkMin,
        TensorRef q, TensorRef k, TensorRef v, TensorRef g, TensorRef beta, TensorRef st, TensorRef o, TensorRef? runs, TensorRef? snapshots = null,
        long rowsPerSymbol = 1, long maxRunRows = 0, (TensorRef A, TensorRef D)? ssd = null, long valueHeads = 0, long prepGroup = 1,
        Func<Bindings, bool>? qkWritten = null, object? stateGroup = null)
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
        var (segments, segColumns, segThreads) = ssd is not null && st.Type == DataType.F32 && snapshots is null && valueHeads == 0
            ? SsdSegmentsFor(plan, hv, dv, dk) : (1, 0, 0);
        // Segmented state pass (chunked.slang SEG_PLANES): end states and log decays (f32), then the incoming states as f16 planes.
        long segBytes = segments > 1 ? Align256((segments * hv * (dv * dk + 1) + 63) / 64 * 64 * 4 + (segments - 1) * plan.Parts * dk * hv * dv * 2) : 0;
        _deltaChunkScratch ??= NewBuffer(BufferKind.Activations, "delta-chunk", 0);
        _deltaChunkScratch.Bytes = Math.Max(_deltaChunkScratch.Bytes, qkBytes + tpBytes + gBytes + segBytes);
        var qkPlanes = DeltaChunkQkPlanes(plan.Parts, scratchRows, hk, dk);
        var tpPlanes = new TensorRef(_deltaChunkScratch, qkBytes, DataType.F16, [tpBytes / 2], [1], null);
        var cumDecay = new TensorRef(_deltaChunkScratch, qkBytes + tpBytes, DataType.F32, [gBytes / 4], [1], null);
        var segScratch = new TensorRef(_deltaChunkScratch, qkBytes + tpBytes + gBytes, DataType.F32, [Math.Max(segBytes / 4, 1)], [1], null);

        var macros = new Dictionary<string, string>(common, StringComparer.Ordinal);
        foreach (var (key, value) in Macros(("PARTS", plan.Parts), ("BV", plan.Columns), ("STATE_THREADS", plan.StateThreads), ("SROWS", scratchRows), ("CHUNK_MIN", runs is null ? 0 : chunkMin)))
        {
            macros[key] = value;
        }

        // delta_chunk_prep's 8-byte P stores into the tp planes (256-byte-aligned offset, 64-half rows, 4-value columns) declare
        // their alignment (SL_A16_CH, common.slang; #627).
        if (AlignedLoadsByDefault)
        {
            macros["SL_A16_CH"] = "1";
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
        // A run keeping snapshots inside starts with a shorter chunk and has one cut at its second snapshot (chunked.slang chunk_bounds),
        // so it may span two chunks more.
        long extraRows = snapshots is null ? 0 : 2 * DeltaChunkRows - 1;
        string name = nodes[^1].Outputs[0].Name;

        // The steps whose q / k planes the producing conv did not write (qkWritten, #1117).
        var qkKernel = Lib("chunked.slang", "delta_chunk_qk", macros);
        Func<Bindings, bool> qkWhen = qkWritten is null ? when : b => when(b) && !qkWritten(b);
        Emit($"delta_chunk {name}", nodes, [new KernelVariant(qkWhen, qkKernel, b => new Grid(Grid.Div(QRows(b) + DeltaChunkRows, 4), (uint)hk))],
            args, [q, k], [qkPlanes]);

        // SSD: one prep workgroup computes C Bᵀ once for `heads` heads of a B / C group; the variant is chosen per batch (SsdPrepHeads).
        uint PrepChunks(Bindings b) => Grid.Div((maxRunRows > 0 ? maxRunRows : QRows(b)) + extraRows, DeltaChunkRows);
        // Gated delta rule: the value heads of a key head share a prep workgroup (DeltaChunkPrepHeads; not LinearAttention's virtual heads).
        int deltaPrepHeads = ssd is null && valueHeads == 0 && prepGroup == 1 && hv % hk == 0 ? DeltaChunkPrepHeads(hv / hk) : 1;
        int[] headOptions = ssd is null ? [deltaPrepHeads] : SsdPrepHeadOptions(hv / hk);
        int PrepHeads(Bindings b) => SsdPrepHeads(headOptions, hv, Grid.Div(QRows(b), DeltaChunkRows));
        var prepVariants = headOptions.Select(heads =>
        {
            var prepMacros = new Dictionary<string, string>(macros, StringComparer.Ordinal);
            foreach (var (key, value) in Macros((ssd is null ? "PREP_HPW" : "SSD_HPW", heads)))
            {
                prepMacros[key] = value;
            }

            // CUDA, gated delta rule in one part: delta_chunk_prep_native.cu (#2312), same parameters and grid in 128-thread blocks.
            bool native = DiagnosticSwitches.DeltaChunkPrepNative && ssd is null && valueHeads == 0 && prepGroup == 1 && plan.Parts == 1
                          && (dk == 64 || dk == 128) && hv % hk == 0 && !macros.ContainsKey("NO_DELTA") && _compiler.CompilesCuda(_opt.Target);
            var kernel = native
                ? _compiler.CompileCuda("delta_chunk_prep_native.cu", "", "delta_chunk_prep_native", 128, 0, _opt.Target, prepMacros, _opt.Cache, null,
                    _opt.Compile.CancellationToken)
                : Lib("chunked.slang", "delta_chunk_prep", prepMacros);
            Func<Bindings, bool> selected = headOptions.Length == 1 ? when : b => when(b) && PrepHeads(b) == heads;
            return new KernelVariant(selected, kernel, b => new Grid((uint)(hv / heads / prepGroup), PrepChunks(b), Runs(b)));
        }).ToArray();
        Emit($"delta_chunk {name}", nodes, prepVariants,
            args, [qkPlanes, g, beta, .. ssdA, .. runTable], [tpPlanes, cumDecay]);

        // The state pass: the narrowest fitting plan per batch (DeltaChunkFitColumns), else the base plan.
        Dictionary<string, string> StateMacros(int columns, int threads)
        {
            var m = new Dictionary<string, string>(macros, StringComparer.Ordinal);
            foreach (var (key, value) in Macros(("BV", columns), ("STATE_THREADS", threads)))
            {
                m[key] = value;
            }

            if (VulkanStateRegisterSplit(plan.Parts, columns))
            {
                m.TryAdd("REG_SPLIT", "1");
            }

            return m;
        }

        KernelVariant StateVariant(int columns, int threads, Func<Bindings, bool> selected)
            => new(selected, Lib("chunked.slang", "delta_chunk_state", StateMacros(columns, threads)), b => new Grid((uint)hv, (uint)(dv / columns), Runs(b)));

        int FitColumns(Bindings b) => DeltaChunkFitColumns(plan, hv * Runs(b), dv, dk);
        var stateVariants = new List<KernelVariant>();
        // Columns some run count of this graph can fit, narrowest first; a graph without a run table has one run.
        int oneRun = DeltaChunkFitColumns(plan, hv, dv, dk);
        foreach (int columns in s_deltaChunkFitColumns)
        {
            if (oneRun > 0 && columns >= oneRun && (runs is not null || columns == oneRun) && dv % columns == 0
                && DeltaChunkSharedBytes(dk, columns, plan.Parts) <= _opt.MaxSharedMemory)
            {
                stateVariants.Add(StateVariant(columns, DeltaChunkFitThreads, b => when(b) && FitColumns(b) == columns));
            }
        }

        bool Base(Bindings b) => when(b) && FitColumns(b) == 0;
        if (oneRun > 0 && runs is null)
        {
            // Every batch fits.
        }
        else if (plan.LongColumns > 0)
        {
            // Short batches on the plan's columns, long ones on LongColumns / LongThreads (DeltaChunkLongRows).
            stateVariants.Add(StateVariant(plan.Columns, plan.StateThreads, b => Base(b) && QRows(b) < DeltaChunkLongRows));
            stateVariants.Add(StateVariant(plan.LongColumns, plan.LongThreads, b => Base(b) && QRows(b) >= DeltaChunkLongRows));
        }
        else
        {
            stateVariants.Add(StateVariant(plan.Columns, plan.StateThreads, Base));
        }

        if (segments > 1)
        {
            // Long single runs: the segmented pass (SEGS) and its correction launch; other batches keep the plain variants.
            var segMacros = StateMacros(segColumns, segThreads);
            foreach (var (key, value) in Macros(("SEGS", segments), ("FIX_CHUNKS", SsdFixChunks)))
            {
                segMacros[key] = value;
            }

            long segMinRows = SsdSegmentMinRows;
            bool Segmented(Bindings b) => when(b) && Runs(b) == 1 && QRows(b) >= segMinRows;
            stateVariants = [.. stateVariants.Select(x => x with { When = b => x.When(b) && !Segmented(b) }),
                new KernelVariant(Segmented, Lib("chunked.slang", "delta_chunk_state", segMacros), _ => new Grid((uint)hv, (uint)(dv / segColumns), (uint)segments))];
            Emit($"delta_chunk {name}", nodes, [.. stateVariants], args, [qkPlanes, tpPlanes, cumDecay, v, st, .. ssdD, .. runTable], [o, st, segScratch]);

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

        // CUDA gated delta rule: the row form of the state pass (delta_chunk_rows.cu) for the batches DeltaChunkRowsForm gives it.
        if (ssd is null && valueHeads == 0 && prepGroup == 1 && _compiler.CompilesCuda(_opt.Target) && !macros.ContainsKey("NO_DELTA")
            && (dk == 64 || dk == 128) && DeltaChunkRowsSharedBytes(dk, plan.Parts, 2, 1) <= _opt.MaxSharedMemory)
        {
            var forms = DeltaChunkRowsForms(plan.Parts, dv).Where(f => DeltaChunkRowsSharedBytes(dk, plan.Parts, f.Warps, f.Split) <= _opt.MaxSharedMemory).ToList();
            (int Warps, int Split) Form(Bindings b)
            {
                var f = DeltaChunkRowsForm(plan.Parts, hv * Runs(b), dv);
                return forms.Contains(f) ? f : (0, 1);
            }

            var rowVariants = new List<KernelVariant>();
            // A bf16 output (O16_MIN, #1229) and a bf16 v (V16_MIN, #1248): one kernel per store / load form, so neither carries the
            // other's path (a runtime branch cost the RTX 4090 ~10 us per 27B-shaped 2,048-row pass for the store, the RTX 5090 ~4 us per
            // 0.8B-shaped one for the loads).
            long o16Min = macros.TryGetValue("O16_MIN", out var o16) ? long.Parse(o16, CultureInfo.InvariantCulture) : 0;
            long v16Min = macros.TryGetValue("V16_MIN", out var v16) ? long.Parse(v16, CultureInfo.InvariantCulture) : 0;
            var ioForms = (from outForm in o16Min > 0 ? new[] { false, true } : [false]
                         from inForm in v16Min > 0 ? new[] { false, true } : [false]
                         where o16Min != v16Min || outForm == inForm
                         select (Out16: outForm, In16: inForm)).ToList();
            foreach (var (warps, split) in forms)
            {
                foreach (var (out16, in16) in ioForms)
                {
                    var rowMacros = new Dictionary<string, string>(macros, StringComparer.Ordinal)
                    {
                        ["DCR_WARPS"] = warps.ToString(CultureInfo.InvariantCulture), ["DCR_KSPLIT"] = split.ToString(CultureInfo.InvariantCulture),
                    };
                    // The two-part cross products in f16 only where f32 accumulation runs at half rate (RTX 4090: 338 → 269 µs at 8 x 256); at
                    // full rate (RTX PRO 6000) the f32 sums are faster and more precise (benchmarks §358). SHARPLIGHT_DELTA_CHUNK_MACROS overrides.
                    rowMacros.TryAdd("DCR_COR16", _opt.Has(DeviceFeatures.HalfRateF32Accumulation) ? "1" : "0");
                    if (o16Min > 0 && !out16)
                    {
                        rowMacros.Remove("O16_MIN");
                    }
                    else if (out16)
                    {
                        rowMacros["O16_ALL"] = "1";
                    }

                    if (v16Min > 0 && !in16)
                    {
                        rowMacros.Remove("V16_MIN");
                    }
                    else if (in16)
                    {
                        rowMacros["V16_ALL"] = "1";
                    }

                    var kernel = _compiler.CompileCuda("delta_chunk_rows.cu", "", "delta_chunk_rows", warps * 32,
                        (int)DeltaChunkRowsSharedBytes(dk, plan.Parts, warps, split), _opt.Target, rowMacros, _opt.Cache, null, _opt.Compile.CancellationToken);
                    var form = (warps, split);
                    int rowsPerBlock = 16 * warps / split;
                    bool store16 = out16, load16 = in16;
                    rowVariants.Add(new KernelVariant(b => when(b) && Form(b) == form && (o16Min == 0 || (QRows(b) >= o16Min) == store16)
                                                           && (v16Min == 0 || (QRows(b) >= v16Min) == load16), kernel,
                        b => new Grid((uint)hv, (uint)(dv / rowsPerBlock), Runs(b))));
                }
            }

            if (rowVariants.Count > 0)
            {
                stateVariants = [.. rowVariants, .. stateVariants.Select(x => x with { When = b => x.When(b) && Form(b).Warps == 0 })];
            }
        }

        // The state pass shares the token-by-token rule's disjoint-access group, if any (multi-sequence steps, #2895).
        _disjointGroup = stateGroup;
        Emit($"delta_chunk {name}", nodes, [.. stateVariants], args, [qkPlanes, tpPlanes, cumDecay, v, st, .. ssdD, .. runTable], [o, st]);
        _disjointGroup = null;
    }

    /// <summary>
    /// Dynamic shared memory of <c>delta_chunk_rows.cu</c>: the K and Q planes (64 x <paramref name="dk"/> halves), the Tb and P planes
    /// (64 x 64) per part and 3 x 64 floats (exp(G), exp(G_last - G), exp(G_last); #1156). The key split (<paramref name="split"/> 2, #1543)
    /// exchanges 6 KB per warp, in the Q planes when they hold it, else after the floats (the kernel's <c>DCR_XCH_IN_Q</c>).
    /// </summary>
    private static long DeltaChunkRowsSharedBytes(long dk, int parts, int warps, int split)
    {
        long planes = parts * 2L * DeltaChunkRows * dk * 2 + parts * 2L * DeltaChunkRows * DeltaChunkRows * 2 + 3L * DeltaChunkRows * 4;
        long exchange = split > 1 ? warps * 12L * 32 * 16 : 0;
        return exchange <= parts * DeltaChunkRows * dk * 2 ? planes : planes + exchange;
    }

    /// <summary>
    /// Warps per block and key split of the row form of the CUDA state pass (<c>delta_chunk_rows.cu</c>, #1116) for <paramref name="headRuns"/>
    /// (value heads x runs) of <paramref name="dv"/> value rows, or 0 warps for <c>delta_chunk_state</c>. A block of w warps holds 16 w state rows of one head-run
    /// and stages the chunk's operands once for them; its 96 KB (two parts) or 48 KB (one part) of shared memory leave one or two blocks per
    /// multiprocessor. Two parts: eight warps once four-warp blocks no longer fit one wave (more of them than compute units: the eight-warp
    /// blocks then need fewer waves), four while four-warp blocks fill half of the units, else the column blocks of
    /// <c>delta_chunk_state</c>, whose finer grid wins there; one part: four warps (two blocks per unit) under the same half-filled rule.
    /// RTX 4090 (128 units), Qwen3.8-27B shapes (48 value heads, 128 / 128), state pass µs, delta_chunk_state → rows:
    /// two parts 8 x 256 419 → 269 (8 warps; 311 with 4), 4 x 512 429 → 296 (302), 1 x 2048 517 → 356 (4 warps; 487 with 8);
    /// one part 225 → 161, 217 → 159, 245 → 195 (4 warps). 16 value heads: two parts 8 x 256 146 → 93, 4 x 512 149 → 112 (4 warps),
    /// 1 x 2048 225 (rows: 340); one part 68 → 39, 65 → 56, 1 x 2048 110 (rows: 184). Benchmarks §340. RTX PRO 6000 (188 units, f32 cross
    /// sums): 48 heads two parts 8 x 256 359 → 231 (8 warps; 252 with 4), 4 x 512 392 → 288 (8 and 4 even), 1 x 2048 500 → 350 (4 warps); 16 heads two parts
    /// 8 x 256 115 → 75 (8 warps: 256 four-warp blocks need two waves of 188, 128 eight-warp blocks one; 103 with 4), 4 x 512 126 → 98
    /// (4 warps), 1 x 2048 state; one part 48 heads 180 → 102, 200 → 119, 269 → 183, 16 heads 59 → 30, 68 → 44, 1 x 2048 state (4 warps). Benchmarks §358.
    /// After #1156 (exp table, fused S K^T / S Q^T, early staging; docs/benchmarks/1156.md), RTX 4090, rows form chosen / forced other
    /// warp count: 48 heads two parts 8 x 256 266 (8 warps; 302 with 4), 4 x 512 286 (8; 290 with 4), 1 x 2048 338 (4; 479 with 8); one
    /// part 167, 154, 173; 16 heads two parts 82 (8; 103 with 4), 4 x 512 95-101 (4; 124 with 8), 1 x 2048 state 212 (rows 307 with 4);
    /// one part 40, 44, 1 x 2048 state 122 (rows 153). The choice is unchanged.
    /// Where the four-warp blocks fill less than half of the units, the key split (#1543, docs/benchmarks/1543.md: two warps per 16 rows,
    /// four warps per block) replaces <c>delta_chunk_state</c>; RTX 5090 (170 units), state → key split, µs: 16 value heads 1 x 2048 two parts
    /// 179 → 149, one part 107 → 84; 8 heads 4 x 512 66 → 45, 41 → 25, 1 x 2048 165 → 146, 102 → 85; 3 heads 8 x 256 37 → 23, 23 → 15,
    /// 4 x 512 47 → 40, 29 → 25, 1 x 2048 171 → 147, 105 → 84. Where the four-warp blocks fill half of the units it loses to them (16 heads
    /// 4 x 512 two parts 78 → 92, 8 heads 8 x 256 40 → 49).
    /// </summary>
    private (int Warps, int Split) DeltaChunkRowsForm(int parts, long headRuns, long dv)
    {
        if (DiagnosticSwitches.DeltaChunkRows is int forced)
        {
            int forcedSplit = DiagnosticSwitches.DeltaChunkRowsSplit == 2 ? 2 : 1;
            return forced is 2 or 4 or 8 && dv % (16 * forced / forcedSplit) == 0 ? (forced, forcedSplit) : (0, 1);
        }

        if (DiagnosticSwitches.DeltaChunkRowsSplit == 2)
        {
            return dv % (16 * DeltaChunkRowsSplitWarps / 2) == 0 ? (DeltaChunkRowsSplitWarps, 2) : (0, 1);
        }

        long units = _opt.ComputeUnits > 0 ? _opt.ComputeUnits : 128;
        long Blocks(int warps) => dv % (16 * warps) == 0 ? headRuns * (dv / (16 * warps)) : 0;
        if (parts == 2 && Blocks(8) > 0 && Blocks(4) > units)
        {
            return (8, 1);
        }

        if (Blocks(4) * 2 >= units)
        {
            return (4, 1);
        }

        return DiagnosticSwitches.DeltaChunkRowsSplit != 0 && dv % (16 * DeltaChunkRowsSplitWarps / 2) == 0 ? (DeltaChunkRowsSplitWarps, 2) : (0, 1);
    }

    /// <summary>Warps per block of the key-split row form (<see cref="DeltaChunkRowsForm"/>; one pair of warps per 16 state rows).</summary>
    private const int DeltaChunkRowsSplitWarps = 4;

    /// <summary>The forms (warps, key split) <see cref="DeltaChunkRowsForm"/> can choose for <paramref name="parts"/> and <paramref name="dv"/> (the kernels to compile).</summary>
    private static (int Warps, int Split)[] DeltaChunkRowsForms(int parts, long dv)
    {
        if (DiagnosticSwitches.DeltaChunkRows is int forced)
        {
            int forcedSplit = DiagnosticSwitches.DeltaChunkRowsSplit == 2 ? 2 : 1;
            return forced is 2 or 4 or 8 && dv % (16 * forced / forcedSplit) == 0 ? [(forced, forcedSplit)] : [];
        }

        List<(int Warps, int Split)> forms = DiagnosticSwitches.DeltaChunkRowsSplit == 2 ? [] : [.. (parts == 2 ? new[] { 8, 4 } : [4]).Where(w => dv % (16 * w) == 0).Select(w => (w, 1))];
        if (DiagnosticSwitches.DeltaChunkRowsSplit != 0 && dv % (16 * DeltaChunkRowsSplitWarps / 2) == 0)
        {
            forms.Add((DeltaChunkRowsSplitWarps, 2));
        }

        return [.. forms];
    }

    /// <summary>
    /// Whether the state pass splits its accumulators in registers (<c>REG_SPLIT</c>) on this target besides CUDA, which always does:
    /// Vulkan devices whose fragments have the MMA layout (verified by the kernel), for two parts from 32 columns (state pass -7 ... -15 %; with 16
    /// columns the SSD pass is 5-35 % slower than with the staged form on the RTX 4090, one part is equal or slower, benchmarks §229), and with
    /// 16 columns on devices with <see cref="DeviceFeatures.NarrowStateRegisterSplit"/> (RTX PRO 6000 Blackwell: SSD -10 ... -15 %, delta rule
    /// -4 ... -6 %, benchmarks §308).
    /// </summary>
    private bool VulkanStateRegisterSplit(int parts, int columns)
        => _opt.Target == ShaderTarget.SpirV && _opt.Has(DeviceFeatures.MatrixMmaLayout) && parts == 2
           && (columns >= 32 || _opt.Has(DeviceFeatures.NarrowStateRegisterSplit));

    /// <summary>Chunks one <c>delta_chunk_segfix</c> workgroup corrects (it loads the incoming state's fragments once for them).</summary>
    private static int SsdFixChunks => DiagnosticSwitches.SsdFixChunks > 0 ? DiagnosticSwitches.SsdFixChunks : 4;

    /// <summary>
    /// Rows of a single run from which the SSD state pass runs segmented (SsdSegmentsFor; benchmarks §224). The RTX 4090's
    /// granite-4.0-h-350m prefills, unprofiled GPU time against the sequential pass (§224.1): Vulkan +4 % at 1024 rows, +0.5 % at
    /// 1536, -1.5 % at 2048, -6 % at 4096 and 8192; CUDA +2.6 % at 1024, ±0 at 1536, -2.2 % at 2048 (#563). A forced segment
    /// count applies from 1024 rows.
    /// </summary>
    private long SsdSegmentMinRows => DiagnosticSwitches.SsdSegmentMinRows > 0 ? DiagnosticSwitches.SsdSegmentMinRows
        : DiagnosticSwitches.SsdSegments > 0 ? 1024 : 2048;

    /// <summary>
    /// Segments the SSD state pass cuts a long single run into (Mamba-2 chunk_state / state_passing; <c>SEGS</c> in
    /// <c>chunked.slang</c>), 1 = not segmented: the sequential pass is latency-bound, one workgroup per (head, column block), so
    /// when those leave multiprocessors idle the run's chunks are split into segments that run in parallel and a correction launch
    /// adds the incoming state's part to the outputs of the later segments (f32 states only: a 16-bit state is rounded after every
    /// chunk, which the decomposition would not reproduce).
    /// </summary>
    private (int Segments, int Columns, int Threads) SsdSegmentsFor(DeltaChunkPlan plan, long hv, long dv, long dk)
    {
        int columns = plan.LongColumns > 0 ? plan.LongColumns : plan.Columns;
        int threads = plan.LongColumns > 0 ? plan.LongThreads : plan.StateThreads;
        // The planes of delta_chunk_segpass / delta_chunk_segfix: 32 x 32 tiles of the state, 16-column tiles of the output row.
        if (dk % 32 != 0 || hv * dv % 32 != 0)
        {
            return (1, columns, threads);
        }

        if (DiagnosticSwitches.SsdSegments > 0)
        {
            return (Math.Min(DiagnosticSwitches.SsdSegments, 8), columns, threads);
        }

        // Measured on NVIDIA devices only: CUDA (benchmarks §224) and Vulkan (§224.1).
        if (!DiagnosticSwitches.SsdSegmented || _opt.ComputeUnits <= 0 || !_opt.Has(DeviceFeatures.MatrixMmaLayout))
        {
            return (1, columns, threads);
        }

        // The pass takes the time of its waves of workgroups: S segments run ceil(S w / slots) waves of 1 / S of the chunks (w =
        // workgroups of one segment), each wave's time relative to a lone 32 x 4 workgroup per unit: 32 x 8 0.85, 16 x 8 0.65, and
        // 1.5 for two resident 32 x 4 workgroups per unit. The correction adds about a fifth of the unsegmented pass for the segments
        // after the first (the outputs' read-modify-write). Unsegmented passes take the fitting plan (DeltaChunkFitColumns).
        // RTX PRO 4500 (82 units, benchmarks §224): granite-4.0-h-350m (48 x 1 workgroups) and -tiny (48 x 2) 3 segments of 32 x 4;
        // RTX 4090 (128 units, §229; Vulkan the same, §224.1): 350m two segments of 32 x 8, tiny unsegmented 32 x 8. RTX PRO 4500 measured in §256: the
        // 3 x 32 x 4 choice is the best of S = 1..4 x (32 x 4, 32 x 8, 16 x 8) for both models at T = 2048 and 8192.
        // RTX PRO 6000 (188 units, §308, CUDA and Vulkan): 350m 3 x 32 x 8, tiny 3 x 32 x 4, again the best of the twelve at T = 2048 and 8192.
        long units = _opt.ComputeUnits;
        double Pass(int cols, int thr, int segs)
        {
            long w = hv * (dv / cols) * segs;
            double wave = thr > 128 ? (cols <= 16 ? 0.65 : 0.85) : w <= units ? 1.0 : 1.5;
            long slots = units * (thr > 128 ? 1 : 2);
            return wave * ((w + slots - 1) / slots) / segs + SsdSegmentCorrectionCost * (segs - 1) / segs;
        }

        bool choose = plan.Parts == 2 && !plan.Forced && columns == 32;
        int fit = DeltaChunkFitColumns(plan, hv, dv, dk);
        double best = fit > 0 ? Pass(fit, DeltaChunkFitThreads, 1) : Pass(columns, threads, 1);
        var result = (Segments: 1, Columns: columns, Threads: threads);
        for (int segs = 2; segs <= 4; segs++)
        {
            foreach (int thr in choose ? [DeltaChunkFitThreads, threads] : (int[])[threads])
            {
                // The first segment count needs a clear gain over the sequential pass.
                double cost = Pass(columns, thr, segs);
                if (cost < best - (result.Segments == 1 ? 0.1 : 0.05))
                {
                    best = cost;
                    result = (segs, columns, thr);
                }
            }
        }

        return result;
    }

    /// <summary>Time of the segmented pass's correction over all rows, relative to the unsegmented state pass (benchmarks §224: 0.15-0.21).</summary>
    private const double SsdSegmentCorrectionCost = 0.2;

    /// <summary>
    /// Workgroups of the SSD form's <c>delta_chunk_prep</c> below which it takes fewer heads per workgroup: about the compute units
    /// (three fifths: 64 workgroups beat 128 on the 82 units of the RTX PRO 4500 and lose on the RTX 4090's 128, benchmarks §229;
    /// RTX PRO 4500: 12 heads at T = 1024 and 24 at 2048 are the best of 6-48, §256; RTX PRO 6000, 188 units: 128 workgroups of 12 heads beat
    /// 256 of 6 at T = 2048 by 13-15 % on CUDA and tie on Vulkan, §308, which three quarters (141) had refused).
    /// </summary>
    private long SsdPrepMinWorkgroups => _opt.ComputeUnits > 0 ? _opt.ComputeUnits * 3L / 5 : 64;

    /// <summary>
    /// Heads per workgroup the SSD form's <c>delta_chunk_prep</c> is compiled for (divisors of the heads per B / C group, ascending):
    /// about an eighth, a quarter, half and all of a group's heads, or only <c>SHARPLIGHT_SSD_PREP_HEADS</c>.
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

        return new[] { Divisor(headsPerGroup, headsPerGroup / 8), Divisor(headsPerGroup, headsPerGroup / 4), Divisor(headsPerGroup, headsPerGroup / 2), (int)headsPerGroup }
            .Distinct().Order().ToArray();
    }

    /// <summary>
    /// Heads per <c>delta_chunk_prep</c> workgroup for a batch of <paramref name="chunks"/> chunks: the most heads that still leave
    /// <see cref="SsdPrepMinWorkgroups"/> workgroups. The redundant C Bᵀ per workgroup is the fixed cost, the per-head P writes the
    /// rest (granite-4.0-h-tiny, 48 heads, RTX PRO 4500: 6 heads at T = 512, 24 at 2048, 48 at 8192, benchmarks §136; RTX 4090: 6 / 12 / 48, §229).
    /// </summary>
    private int SsdPrepHeads(int[] options, long heads, long chunks)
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
