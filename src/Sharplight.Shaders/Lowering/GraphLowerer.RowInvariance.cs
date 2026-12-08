using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Row counts up to which every row of a step must come out bit-identical to a step of that row alone
    /// (<see cref="Runtime.CompileOptions.RowInvariantRows"/>, <c>SHARPLIGHT_ROW_INVARIANT</c>), capped at the matvec range.
    /// Such steps keep the single-row arithmetic: the f32 matvec (or, for formats whose single rows take the integer-dot matvec,
    /// its single-row layout) with the same K split per row, and decode attention with the single-row key split. The batched
    /// kernels they replace (integer-dot matvec on q8 activations, skinny tensor-core GEMM on f16 activations, fewer key
    /// splits) round differently, so speculative verification rows would not reproduce the tokens of plain decoding.
    /// </summary>
    private long InvariantRows => _plainRows ? 0 : Math.Clamp(DiagnosticSwitches.RowInvariantRows ?? _opt.Compile.RowInvariantRows, 0, MatvecMaxRows);

    /// <summary>
    /// True when <paramref name="plan"/>'s causal multi-sequence attention takes its form per run (batch-invariant serving,
    /// <see cref="Runtime.CompileOptions.BatchInvariant"/>, #1453): split-K decoding for runs shorter than <see cref="MixedFlashMinRunRows"/>
    /// rows with key ranges that follow each row's keys alone, flash attention for the longer runs, at every step (see
    /// <see cref="DecodeAttentionPlan.PerRun"/>). Without it a step's form follows its rows and runs (<see cref="FlashWhen"/>,
    /// <see cref="MixedAttention"/>) and the decode splits follow its rows, so a sequence's logits change with what else the step holds.
    /// Only where the hand-written flash kernel serves the long runs (<see cref="NativeFlashAttention"/>, CUDA) without causal key ranges:
    /// the decode rows' split partials then have the attention scratch to themselves (the generated flash kernels' key ranges would share it).
    /// </summary>
    private bool PerRunAttention(AttentionPlan plan)
        => _opt.Compile.BatchInvariant && plan.Runs is not null && !plan.Full && !plan.Cross && DiagnosticSwitches.AttentionMixed
           && NativeFlashAttention(plan) && CausalKeyRanges(plan) <= 1;

    /// <summary>
    /// True when the dense matmul <paramref name="n"/> computes every activation row with one arithmetic at every row count (batch-invariant
    /// serving, <see cref="Runtime.CompileOptions.BatchInvariant"/>, #1471): its weights (16-bit, Q8_0, K-quants and the other formats gemm_cm2
    /// decodes) take gemm_cm2 on the f16 copy of the activations from one row on, with one K split for every row count
    /// (<see cref="BatchInvariantSplitRows"/>; partials reduced in split order), instead of the f32 matvec for 1-8 rows,
    /// the integer-dot matvec on q8_1 activations, the skinny GEMM, the int8 GEMM, the hand-written f16 / K-quant GEMMs, the vendor library
    /// or a q / k / v group's multi-output kernels, whose arithmetic changes with the step's rows. gemm_cm2 sums every output in the same order
    /// whatever its token tile (one K block of 64 values, the MMAs of a block chained in K order, row scales of the ranged f16 copy per row),
    /// so a row comes out bit-identical alone and next to others. Without it the Q8_0 / bf16 output head of Qwen3-8B-FP4 moved logits by 2-4e-3
    /// with the step's logits rows (Q8_0: 0.2), Qwen3.5-0.8B (bf16) by 6-8e-3. Gate / up pairs run as two products and their elementwise group.
    /// CUDA only (where the batch-invariant attention runs); NVFP4 (row-invariant since #1110) and FP8 products
    /// (#1472) keep their GEMMs, f32 weights and the split-f16 form (strict precision) their paths. <c>SHARPLIGHT_BATCH_INVARIANT_GEMM=0</c>
    /// keeps the row-count forms under the option (measurements).
    /// </summary>
    private bool BatchInvariantMatMul(Node n)
    {
        if (!_opt.Compile.BatchInvariant || !DiagnosticSwitches.BatchInvariantGemm || !_compiler.CompilesCuda(_opt.Target) || n.Op.Name != "MatMul"
            || n.Inputs.Length < 2 || !DiagnosticSwitches.Gemm2 || !DiagnosticSwitches.GemmHalfActivations)
        {
            return false;
        }

        var w = n.Inputs[1];
        if (w.Kind is not (ValueKind.Weight or ValueKind.Constant) || w.Shape.Rank != 2 || w.Shape[0].IsSymbolic || w.Shape[1].IsSymbolic
            || w.Type == DataType.F32 || WeightFormat(w.Type) is null)
        {
            return false;
        }

        long k = w.Shape[1].Fixed;
        // FP8 weights the hand-written FP8 GEMM takes keep it from one row (BatchInvariantFp8); others decode on gemm_cm2.
        var stored = Ref(w).Type;
        return k % 64 == 0 && CoopUsable(n, w.Type, k) && !SplitHalfGemmUsable(n, w.Type, k) && !UsesNativeFp4(w.Weight, w.Type)
               && !(UseFp8Gemm(w.Weight, stored, k) && BatchInvariantFp8(stored, w.Shape[0].Fixed, k));
    }

    /// <summary>
    /// True when batch-invariant compiles (<see cref="Runtime.CompileOptions.BatchInvariant"/>, CUDA) replace the matmul forms chosen by
    /// the row count with one form per format (#1471, #1472); <c>SHARPLIGHT_BATCH_INVARIANT_GEMM=0</c> keeps the row-count forms.
    /// </summary>
    private bool BatchInvariantGemmForms => _opt.Compile.BatchInvariant && DiagnosticSwitches.BatchInvariantGemm && _compiler.CompilesCuda(_opt.Target);

    /// <summary>
    /// True when the block-scaled E4M3 matmul of [<paramref name="n"/>, <paramref name="k"/>] <paramref name="type"/> weights computes every
    /// activation row with one arithmetic at every row count (batch-invariant serving, #1472): the hand-written FP8 GEMM on the E4M3 rows of
    /// quantize_fp8 from one row on (<see cref="Fp8GemmMinRows"/> 1), single products, gate / up pairs on its dual form
    /// (<see cref="EmitDualFp8Gemm"/>), instead of the f32 matvec / skinny GEMM on f32 / f16 activations below 9 rows, the register-streaming
    /// <c>gemm_fp8_decode.cu</c> (K split across warps, <see cref="UseFp8DecodeKernel"/>), the generated gemm_fp8 with split-K, stream-K
    /// (<see cref="NativeFp8StreamK"/>) and bf16 output stores from a row count on (<see cref="GemmOutputBf16MinRows"/>), whose arithmetic or
    /// rounding changes with the step's rows. The dual pair's E4M3 store (<see cref="Fp8StoreMinRows"/>) and norm-written E4M3 copies
    /// (<see cref="AddFp8CopyOutput"/>) stay (#1697): they code with quantize_fp8's arithmetic, bit for bit. Every tile form of
    /// <c>gemm_fp8_native.cu</c> (32 / 64 / 128 token rows, 64 / 128 weight rows, dual, multi-output) and the tiles of <c>gemm_fp8_tma.cu</c>
    /// sum an output's K blocks alike, so a row comes out bit-identical alone and in a batch: in the block-scaled mode (<see cref="Fp8BlockScaled"/>,
    /// the default where the device has it; #1507) every block-scaled MMA into one running accumulator, K block by K block, then the weight
    /// rows' mantissa factors (<c>gemm_fp8_native.cu</c>'s tiles with <c>F8N_BLOCK_SCALED</c>, <see cref="NativeFp8BlockScaledTiles"/>, next to
    /// <c>gemm_fp8_tma.cu</c>'s 128- and 256-row block-scaled tiles); otherwise the four m16n8k32 MMAs of a 128-value block in K order into a
    /// fresh accumulator, then one fused multiply-add by the block's two scales (the plain 128-row tiles of <c>gemm_fp8_tma.cu</c>).
    /// Without it Qwen3-8B-FP8 logits moved by 0.3-0.5 (prompt rows) and up to 1.3 (decode rows) with the step's composition. Weights
    /// the hand-written GEMM does not take (not 128-row grouped, K % 512 != 0) decode on gemm_cm2 instead (<see cref="BatchInvariantMatMul"/>).
    /// </summary>
    private bool BatchInvariantFp8(DataType type, long n, long k) => BatchInvariantGemmForms && UseNativeFp8Gemm(type, n, k);

    /// <summary>
    /// Rows whose K split a batch-invariant matmul (<see cref="BatchInvariantMatMul"/>) takes at every row count: the split of gemm_cm2's
    /// smallest (32-row) tile, which fills the GPU for decode batches; prompt batches then sum the same partials through the split scratch.
    /// A trade-off (benchmarks/1471.md, RTX 5090, Qwen3.5-0.8B bf16 against 1.33 / 16.3 ms without the option): unsplit, its 1,024-wide
    /// projections run 8 tiles at decode (1-row step 3.10 ms, 2,048-row prompt step 18.1 ms); with this split 1.64 / 27.9 ms; at most 2 ways
    /// 2.00 / 22.3 ms. Wide products (the output head) do not split either way. <c>SHARPLIGHT_BATCH_INVARIANT_GEMM_SPLIT=n</c> caps the split.
    /// Larger batches sum the same slices inside one workgroup instead (<see cref="BatchInvariantSliceRows"/>, #1484), without the scratch.
    /// </summary>
    private const long BatchInvariantSplitRows = 32;

    /// <summary>
    /// Row counts from which a batch-invariant matmul of <paramref name="n"/> outputs with the fixed K split <paramref name="split"/> sums its
    /// K slices inside one gemm_cm2 workgroup (<c>GEMM_SLICES</c>, <see cref="MatMulPlan.SliceMinRows"/>, #1484) instead of the split-K launch
    /// and its reduction, and from which those take 48-row token tiles (<see cref="MatMulPlan.SliceWideMinRows"/>, else 32). The split-K launch
    /// spreads the slices over S times the workgroups but writes S partials per output that <c>splitk_reduce</c> reads back (at 2,048 rows the
    /// reductions took 18.7 of Qwen3.5-0.8B's 38.9 ms profiled prompt step, RTX 4090). In one workgroup the slices run one after another, so
    /// the form pays once its grid of 32-row tiles covers half a wave of workgroups (<see cref="GemmWaveTiles"/>), a whole wave for splits
    /// above 4 (shorter slices: at half a wave the K = 3,584 down projection's 8 slices took 1.4x the split-K launch and its reduction);
    /// 48-row tiles once their own grid fills a wave (2,048 rows: 25.2 against 27.5 ms on 32-row tiles). 64-row tiles were slower at every
    /// size, and the 4-warp 128-row tile spills the running total (4 x 4 fragments per warp twice). Measurements: benchmarks/1484.md.
    /// <c>SHARPLIGHT_BATCH_INVARIANT_SLICE_ROWS=n</c> forces the first row count (0: never), <c>SHARPLIGHT_BATCH_INVARIANT_SLICE_TILE</c> the tile.
    /// </summary>
    private (long Min, long Wide) BatchInvariantSliceRows(long n, int split)
    {
        long columnTiles = Grid.Div(n, Gemm2Columns(32));
        long wave = GemmWaveTiles;
        long Rows(long tileRows, long tiles) => tileRows * Math.Max(1, Grid.Div(tiles, columnTiles));
        long wide = Rows(48, wave);
        if (DiagnosticSwitches.BatchInvariantSliceRows is { } forced)
        {
            return (Math.Max(0, forced), wide);
        }

        return (Rows(32, split > 4 ? wave : Grid.Div(wave, 2)), wide);
    }

    /// <summary>
    /// True when the gemm_cm2 launches of batch-invariant plan <paramref name="p"/> (plain plans: where <see cref="PlainDeepK"/>) on <paramref name="tileRows"/>-row token tiles with
    /// <paramref name="split"/> K slices (1: unsplit; the split-K launch, not the in-workgroup slices) stage K blocks of <see cref="DeepBlockK"/>
    /// values with the unconditional prefetch (#1639). Those launches serve decode batches of wide products (the output head, which does not
    /// split) and of long K slices, where a step's weight loads (2 units of 16 values per thread at the 64-value block, one block in flight)
    /// left gemm_cm2 streaming the weights at half the matvec's rate: the Q8_0 head of Qwen3-8B [4096 → 151936] took 1,388 µs at 1 row
    /// against 700 for the matvec (no-MMA ablation: the same 1,383, no weight loads: 281; RTX 4090). With 128-value blocks 766 µs (16 rows
    /// 788, 64 rows 932 against 1,428), K-quant heads split in 2 1,190 → 827 µs (Q4_K) and 1,170 → 932 (Q6_K), f16 1,381 → 1,318
    /// (benchmarks/1639.md). The MMAs still chain in K order into one accumulator per slice, so every output sums exactly as with 64-value
    /// blocks: the other launches of the plan (128-row tiles, in-workgroup slices, where deeper blocks spill or lose) give bit-identical rows.
    /// Q8_0 [4096 → 24576] (split in 2, 3 waves of workgroups) 202 → 129 µs, [4096 → 65536] 606 → 331. Grids under
    /// <see cref="DeepBlockKMinWaves"/> waves of workgroups (<see cref="GemmWaveTiles"/>) lost ([4096 → 12288], 1.5 waves: 47 → 51 µs), and so
    /// did short slices (narrow projections' deep splits), so only grids of at least that many waves (Blackwell: <see cref="DeepBlockKMinHalfWaves"/>)
    /// and slices of at least
    /// <see cref="DeepBlockKMinValues"/> values; slices must be whole deep blocks so that the split's K ranges stay those of 64-value blocks.
    /// <c>SHARPLIGHT_BATCH_INVARIANT_DEEP_K=0</c> keeps 64-value blocks.
    /// </summary>
    private bool InvariantDeepK(MatMulPlan p, int tileRows, int split)
        => (p.BatchInvariant ? DiagnosticSwitches.BatchInvariantDeepK : PlainDeepK) && DiagnosticSwitches.GemmBlockK == 64 && tileRows <= 64 && !p.SplitHalf
           && !p.WorkgroupMatrix && !p.TensorOpsSplit && p.K % (DeepBlockK * split) == 0 && p.K / split >= DeepBlockKMinValues
           && 2 * Grid.Div(p.N, Gemm2Columns(tileRows)) * split >= DeepBlockKMinHalfWaves(tileRows) * GemmWaveTiles;

    /// <summary>
    /// True when plain (not batch-invariant) compiles take <see cref="InvariantDeepK"/>'s 128-value K blocks too (#1657, #1690): CUDA on Ada
    /// (<see cref="DeviceFeatures.NativeGemmInt8Preferred"/>, compute capability 8.9). There gemm_cm2 serves the 17-32-row decode batches
    /// of Q8_0 heads and the 17-64-row ones of f16 / bf16 heads on 64-value blocks, weight-stream bound as in #1639 (RTX 4090, single
    /// products: Q8_0 [4096 → 151936] 1,426-1,444 → 794-811 µs, [4096 → 65536] 614-623 → 340-347, split Q8_0 [4096 → 24576] 207-212 →
    /// 135-140, bf16 [4096 → 151936] 1,418-1,449 → 1,350-1,414; Qwen3-8B Q8_0 decode steps at 17-32 rows −0.6 to −0.7 ms,
    /// benchmarks/1657.md), and CUDA on Blackwell workstation / desktop GPUs (<see cref="DeepKBlackwell"/>; RTX 5090, 170 SMs: Q8_0
    /// [4096 → 151936] at 17-32 rows 658-666 → 437-445 µs, [4096 → 65536] 333-340 → 229-237, split [4096 → 24576] 107-116 → 91-95, bf16
    /// [4096 → 151936] at 17-64 rows −0.5 %, benchmarks/1690.md). The sums are those of 64-value blocks (the MMAs chain in K order), so
    /// outputs do not change. Ampere, Hopper and Vulkan are not measured and keep 64-value blocks. <c>SHARPLIGHT_GEMM_DEEP_K=0</c> turns it off.
    /// </summary>
    private bool PlainDeepK => DiagnosticSwitches.GemmDeepK && _opt.Target == ShaderTarget.Ptx && (_opt.Has(DeviceFeatures.NativeGemmInt8Preferred) || DeepKBlackwell);

    /// <summary>
    /// CUDA compute capability 12.x (Blackwell workstation / desktop): the int8 MMA GEMM without its preference
    /// (<see cref="DeviceFeatures.NativeGemmInt8"/> and not <see cref="DeviceFeatures.NativeGemmInt8Preferred"/>, which only 12.x has).
    /// </summary>
    private bool DeepKBlackwell => _opt.Target == ShaderTarget.Ptx && _opt.Has(DeviceFeatures.NativeGemmInt8) && !_opt.Has(DeviceFeatures.NativeGemmInt8Preferred);

    /// <summary>Fewest waves of workgroups (<see cref="GemmWaveTiles"/>) a deep-K gemm_cm2 launch has (<see cref="InvariantDeepK"/>).</summary>
    private const long DeepBlockKMinWaves = 2;

    /// <summary>
    /// Fewest half waves of workgroups (<see cref="GemmWaveTiles"/>) a deep-K gemm_cm2 launch on <paramref name="tileRows"/>-row tiles has
    /// (<see cref="InvariantDeepK"/>): 2 · <see cref="DeepBlockKMinWaves"/>, but 3 (1.5 waves) for 32-row tiles on Blackwell
    /// (<see cref="DeepKBlackwell"/>), where grids of 1.5-1.9 waves won too (RTX 5090, 17-32 rows: Q8_0 [4096 → 32768] 256 workgroups
    /// 152-156 → 119-121 µs, split [5120 → 17408] 272 workgroups 69-77 → 57-58, [5120 → 34816] 204-209 → 154-156, split [4096 → 16384]
    /// 256 workgroups 48-49 → 46-47) while the 48- / 64-row tiles of bf16 [4096 → 32768] at 1.5 waves lost (174-176 → 181-184 µs;
    /// benchmarks/1690.md).
    /// </summary>
    private long DeepBlockKMinHalfWaves(int tileRows) => DeepKBlackwell && tileRows <= 32 ? 3 : 2 * DeepBlockKMinWaves;

    /// <summary>K block (values) of the deep-K gemm_cm2 launches (<see cref="InvariantDeepK"/>).</summary>
    private const int DeepBlockK = 128;

    /// <summary>Fewest K values per slice that take the deep-K gemm_cm2 launches (<see cref="InvariantDeepK"/>).</summary>
    private const long DeepBlockKMinValues = 2048;

    /// <summary>
    /// Scratch the split partials of batch-invariant decode attention may take (<see cref="PerRunAttention"/>): every row of a step may split
    /// as a single row does, so the split count (the same for every step, as the split rule must be) is capped where the partials of all rows
    /// would need more. The decoder's memory fit does not count this scratch; it comes out of the device reserve (1 GiB by default, of which
    /// unplanned allocations take 60-570 MiB): 256 MiB ran a 64-slot, 4,096-token BatchBench decoder out of memory on the RTX 5090. Qwen3-8B at
    /// 2,048 rows per step: 3 key ranges per row at most, at 512 rows 15.
    /// </summary>
    private const long PerRunDecodeScratchBytes = 128L << 20;

    /// <summary>While set, <see cref="InvariantRows"/> is 0: rules evaluated as a compile without row-invariant rows makes them (<see cref="Plain{T}"/>).</summary>
    private bool _plainRows;

    /// <summary><paramref name="rule"/> as a compile without row-invariant rows evaluates it.</summary>
    private T Plain<T>(Func<T> rule)
    {
        bool saved = _plainRows;
        _plainRows = true;
        try
        {
            return rule();
        }
        finally
        {
            _plainRows = saved;
        }
    }

    /// <summary>
    /// First row count the integer-dot matvec serves for weights of <paramref name="type"/>: 1 where single rows use it too,
    /// else above both the f32 single-row matvec and the row-invariant range.
    /// </summary>
    private long IntDotFirstRow(DataType type)
    {
        long min = IntDotMinRows(type);
        return min > 1 ? Math.Max(min, InvariantRows + 1) : min;
    }

    /// <summary>True when a matvec bucket serving up to <paramref name="columns"/> rows (above half of it) holds row-invariant rows.</summary>
    private bool InvariantBucket(long columns) => columns > 1 && columns / 2 < InvariantRows;

    /// <summary>
    /// Whether the f32 matvec of [.., <paramref name="k"/>] weights of <paramref name="type"/> has a bucket of its own for up to
    /// <paramref name="columns"/> rows (the single-row kernel with more columns): row-invariant rows, or plain rows the skinny GEMM
    /// leaves to the matvec (<see cref="PlainMatvecRows"/>), or plain rows Metal serves in the single-row layout (<see cref="MetalPlainMatvecRows"/>).
    /// Returns the most rows that bucket serves, 0 without one: <paramref name="columns"/>, except for a bucket that only Metal's single-row layout asks for, which stops at
    /// <see cref="MetalPlainMatvecRows"/> (#949: Q4_0's 4-column bucket takes 3-row steps, 4-row steps go to the few-row MMA kernel).
    /// </summary>
    private long MatvecBucketRows(long columns, DataType type, long k, bool dual)
    {
        if (InvariantBucket(columns) || (columns > 1 && columns / 2 < PlainMatvecRows(type, k, dual)))
        {
            return columns;
        }

        long metal = MetalPlainMatvecRows(type, k);
        return columns > 2 && columns / 2 < metal ? Math.Min(columns, metal) : 0;
    }

    /// <summary>
    /// Rows up to which plain Metal steps of [.., <paramref name="k"/>] weights of <paramref name="type"/> run the f32 split-K single-row
    /// kernel with more columns (<see cref="MatvecBucketRows"/>, the row-invariant buckets' kernel, #904) ahead of the multi-column f32 matvec
    /// and the few-row MMA kernel (<see cref="FewRowMma"/>); 0 for none. Q4_0 up to 3 rows (2-row steps stay on the int-dot matvec,
    /// <see cref="MetalIntDotMaxRows"/>, so there is no 2-column bucket): Gemma 4 12B QAT 3-row steps 59.7 → 54.7 ms on the M6 (benchmarks §319).
    /// 4-row steps took this layout too until the per-block MMA form (#949, §357): there 67.8 → 58.8 ms, at 3 rows 54.9 → 57.7 ms, so
    /// the 4-column bucket stops at 3 rows (<see cref="MatvecBucketRows"/>).
    /// The K-quants keep the MMA kernel (Llama-3.1-8B Q4_K_M 4 rows 40.7 there, 44.1 in this layout; Qwen3-0.6B 5.03 against 6.12 ms).
    /// <c>SHARPLIGHT_METAL_MATVEC_ROWS=n</c> forces n for every format (0: none).
    /// </summary>
    private long MetalPlainMatvecRows(DataType type, long k)
    {
        if (_opt.Target != ShaderTarget.Metal || k < 1024 || k % 8 != 0)
        {
            return 0;
        }

        return Math.Clamp(DiagnosticSwitches.MetalPlainMatvecRows ?? (type == DataType.Q4_0 ? 3 : 0), 0L, MatvecMaxRows);
    }
}
