using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Largest row count served by the matrix-vector kernels.</summary>
    private const long MatvecMaxRows = 8;

    // Tensor-core GEMM (gemm_cm2) tile for prefill: both 128-token warp layouts produce 128x128 tiles. Small batches use
    // 32- or 64-token tiles (see Gemm2TileRowsFor) so the MMA work stays proportional to the rows.
    private const int Gemm2TileRows = 128;
    private const int Gemm2TileColumns = 128;

    /// <summary>
    /// gemm_cm2 grids (workgroups, K splits included) below this run f32-weight matmuls on the SIMT GEMM instead, even under
    /// reduced precision (see <see cref="SmallCoopGrid"/>).
    /// </summary>
    private const long SmallCoopGridWorkgroups = 96;

    private static readonly int NvTileTokens = DiagnosticSwitches.WorkgroupMatrixTile[0];
    private static readonly int NvTileColumns = DiagnosticSwitches.WorkgroupMatrixTile[1];
    private static readonly int NvTileK = DiagnosticSwitches.WorkgroupMatrixTile[2];

    /// <summary>
    /// Split-K partial-sum buffers, used in rotation (see <see cref="SplitScratch(long, DataType?)"/>): three; none on a device that
    /// orders every launch (<see cref="LoweringOptions.OrdersEveryDispatch"/>), whose partials live in the arena.
    /// </summary>
    private BufferDecl?[] _splitScratch = new BufferDecl?[3];

    /// <summary>The arena allocation of the split-K partials of the unit being lowered (<see cref="LoweringOptions.OrdersEveryDispatch"/>).</summary>
    private (object Key, long Offset, long Bytes)? _unitSplitScratch;

    /// <summary>The references handed out on <see cref="_unitSplitScratch"/>, and those whose allocation is released (see <see cref="CheckSplitScratchHeld"/>).</summary>
    private readonly List<TensorRef> _unitSplitRefs = [];
    private readonly HashSet<TensorRef> _releasedSplitRefs = new(ReferenceEqualityComparer.Instance);

    /// <summary>Arrival counters of the fused split-K reduction, one per split-K scratch slot (see <see cref="SplitArrivals"/>).</summary>
    private BufferDecl?[] _splitArrivals = new BufferDecl?[3];

    private int _splitScratchNext;

    /// <summary>Split-f16 parts and row scales per constant weight (see <see cref="SplitWeights"/>).</summary>
    private readonly Dictionary<(Value Weight, long Taps, bool OnLoad), (TensorRef Parts, TensorRef Scales)> _splitWeights = [];

    /// <summary>
    /// Use the workgroup-scope matrix GEMM (<see cref="DeviceFeatures.MatrixWorkgroup"/>) for prefill matmuls when the
    /// device has it. Off by default: on the drivers measured so far (NVIDIA Blackwell, 2026) the kernel-staged
    /// gemm_cm2 is as fast for f16 weights and ~1.5x faster for q8_0, whose decode-on-load is per element.
    /// <see cref="MatMulKernelOptions.PreferWorkgroupMatrixGemm"/> of the compilation turns it on; without it, <c>SHARPLIGHT_GEMM_NV2=1</c>.
    /// </summary>
    private bool PreferWorkgroupMatrixGemm => _opt.Compile.MatMulKernels?.PreferWorkgroupMatrixGemm ?? DiagnosticSwitches.WorkgroupMatrixGemm;

    /// <summary>
    /// Split-K matvecs sum all of a thread's accumulators in one transposed xor butterfly (<c>MV_XSUM</c>): CUDA C++ (bit-identical to a
    /// WaveActiveSum per value, #77) and SPIR-V where the driver's own subgroup sum is known to be the same tree
    /// (<see cref="DeviceFeatures.SubgroupSumTree"/>, #510 / #616, benchmarks §283 / §377).
    /// </summary>
    private bool TransposedMatvecSums => _opt.Target switch
    {
        ShaderTarget.Ptx => DiagnosticSwitches.MatvecTransposedSum ?? true,
        ShaderTarget.SpirV => _opt.SubgroupSize == 32 && (DiagnosticSwitches.MatvecTransposedSum ?? _opt.Has(DeviceFeatures.SubgroupSumTree)),
        _ => false,
    };

    /// <summary>
    /// Adds the macros of the transposed subgroup sums to a split-K matvec's. On SPIR-V a dual pair also takes the explicit form of its
    /// 8-product sums: the compiler contracts the plain sum differently next to the butterfly.
    /// </summary>
    private void AddTransposedSums(Dictionary<string, string> macros)
    {
        if (!TransposedMatvecSums)
        {
            return;
        }

        macros["MV_XSUM"] = "1";
        if (_opt.Target == ShaderTarget.SpirV && macros.TryGetValue("DUAL", out var dual) && dual == "1")
        {
            macros["MV_DUAL_FMA"] = "1";
        }
    }

    /// <summary>
    /// Matrix-vector variants for up to 8 rows of x (memory bound: decode, small batches). Rows up to <see cref="InvariantRows"/>
    /// (and the plain rows of <see cref="PlainMatvecRows"/>) run the single-row kernel and K split with more columns, and all of these variants, single rows of compiles without row
    /// invariance included, sum each 8-weight group as one explicit fma chain (<c>MV_FMA_CHAIN</c>; dual pairs keep the plain sum),
    /// so each row's sum is computed exactly as for one row. Left to the compilers, the plain sum of a one-row workgroup came out
    /// differently from the chain, and differently per kernel: NVIDIA Vulkan and NVRTC below K = 1024 (<c>matvec</c>), NVRTC
    /// also in <c>matvec_sk</c> with one output row per workgroup (#284), the Blackwell Vulkan driver between <c>matvec_sk</c> and
    /// <c>matvec_sk_multi</c> (#443).
    /// </summary>
    private List<KernelVariant> MatvecVariants(Func<string, Dictionary<string, string>, CompiledKernel> lib, Dictionary<string, string> m,
        long N, long K, Func<Bindings, long> rows, DataType type)
    {
        // Decode (one token): split-K matvec, one workgroup per output row, K spread over enough threads that
        // each walks only a few 8-weight groups (keeps many loads in flight per row).
        int skSg = SplitKMatvecSubgroups(N, K);
        bool dual = m.TryGetValue("DUAL", out var dualMacro) && dualMacro == "1";
        long skRows = SplitKMatvecRows(N, dual);
        if (InvariantRows > 0)
        {
            m = new Dictionary<string, string>(m) { ["MV_FMA_CHAIN"] = "1" };
        }

        if (_opt.Target == ShaderTarget.Ptx)
        {
            m = new Dictionary<string, string>(m);
            AddTransposedSums(m);
        }

        KernelVariant SingleRowKernel(Func<Bindings, bool> when, long columns)
        {
            long wgRows = columns > 1 && K >= 1024 ? InvariantSplitKMatvecRows(N, dual, skRows) : skRows;
            var macros = new Dictionary<string, string>(m)
            {
                ["MV_COLS"] = columns.ToString(CultureInfo.InvariantCulture), ["MV_SK_SG"] = skSg.ToString(CultureInfo.InvariantCulture),
                ["MV_SK_ROWS"] = wgRows.ToString(CultureInfo.InvariantCulture),
            };
            if (wgRows > 1 || !dual || columns > 1)
            {
                macros["MV_FMA_CHAIN"] = "1";
            }

            if (K >= 1024)
            {
                AddTransposedSums(macros);
                AddMatvecTuningMacros(macros);
            }

            return K >= 1024
                ? new KernelVariant(when, lib("matvec_sk", macros), b => new Grid(Grid.Div(N, wgRows)))
                : new KernelVariant(when, lib("matvec", macros), b => new Grid(Grid.Div(N, 4)));
        }

        List<KernelVariant> variants = [RowsPerSubgroupBucket(type, K, 1) ? RowsPerSubgroupMatvec(lib, m, N, b => rows(b) == 1, 1) : SingleRowKernel(b => rows(b) == 1, 1)];
        for (long columns = 2; columns <= MatvecMaxRows; columns *= 2)
        {
            if (MatvecBucketRows(columns, type, K, dual) is var upTo && upTo > 0)
            {
                variants.Add(RowsPerSubgroupBucket(type, K, columns)
                    ? RowsPerSubgroupMatvec(lib, m, N, b => rows(b) <= upTo, columns)
                    : SingleRowKernel(b => rows(b) <= upTo, columns));
            }
        }

        // Small N: one split-K workgroup per row, otherwise one subgroup per row.
        variants.Add(N <= 2048 && K >= 1024
            ? new KernelVariant(b => rows(b) <= MatvecMaxRows, lib("matvec_sk", m), b => new Grid((uint)N))
            : new KernelVariant(b => rows(b) <= MatvecMaxRows, lib("matvec", m), b => new Grid(Grid.Div(N, 4))));
        if (UseFewRowMma(K))
        {
            variants.Insert(variants.Count - 1, FewRowMma(lib, m, N, K, rows, dual, type));
        }

        return variants;
    }

    /// <summary>
    /// Metal steps of <see cref="FewRowMmaMinRows"/> to 8 rows of x run <c>matvec_mma</c> (#825): 8x8 f32 simdgroup matrices over 8 x 8-row tiles,
    /// which dequantize each weight once for every row of x instead of the f32 matvec's per-row loads. Needs simdgroup matrices
    /// (<see cref="DeviceFeatures.MatrixF16Small"/>, which every Apple GPU with them also has in f32) and K % 64 == 0.
    /// <c>SHARPLIGHT_MV_MMA=0</c> keeps the f32 matvec.
    /// </summary>
    private bool UseFewRowMma(long k)
        => _opt.Target == ShaderTarget.Metal && _opt.Has(DeviceFeatures.MatrixF16Small) && k % 64 == 0 && DiagnosticSwitches.FewRowMma;

    /// <summary>
    /// Fewest rows of x that <c>matvec_mma</c> serves (<c>SHARPLIGHT_MV_MMA_MIN_ROWS</c>): 3, but 4 for Q4_0, whose f32 matvec is still 2 %
    /// faster at 3 rows (Gemma 4 12B QAT step 59.8 against 60.9 ms on the M6; Q4_K: 42.5 against 40.3 ms). Two rows stay on the integer-dot matvec
    /// (Llama-3.1-8B Q4_K_M: 35.9 ms there, 39.7 ms here; Qwen3-0.6B would gain 4.70 → 4.42 ms).
    /// Q4_0's 3 rows take the single-row layout's 4-column bucket ahead of this kernel (#904, #949; <see cref="MetalPlainMatvecRows"/>).
    /// </summary>
    private static long FewRowMmaMinRows(DataType type) => DiagnosticSwitches.FewRowMmaMinRows ?? (type == DataType.Q4_0 ? 4 : 3);

    /// <summary>
    /// Most rows of x <c>matvec_mma</c> serves on Metal (<c>SHARPLIGHT_MV_MMA_MAX_ROWS</c>): 16, rows 9-16 on its two-tile form (#907;
    /// <see cref="FewRowMma"/> with two 8-row x tiles), which reads every weight once for all rows like the 3-8-row form, instead of the GEMM
    /// path's f16 copy of x, split-K GEMM and reduction (Qwen3-0.6B Q4_K_M 9 rows: 12.1 ms per step there).
    /// </summary>
    private static long FewRowMmaMaxRows => Math.Max(MatvecMaxRows, DiagnosticSwitches.FewRowMmaMaxRows ?? 16);

    /// <summary>
    /// True when the rows above <see cref="MatvecMaxRows"/> up to <see cref="FewRowMmaMaxRows"/> of a matmul with <paramref name="k"/> weight
    /// columns and up to <paramref name="rowsMax"/> rows of x run the two-tile <c>matvec_mma</c> (<see cref="WideFewRowMmaRows"/>).
    /// </summary>
    private bool UseWideFewRowMma(long k, long rowsMax) => UseFewRowMma(k) && FewRowMmaMaxRows > MatvecMaxRows && rowsMax > MatvecMaxRows;

    /// <summary>
    /// The plain matmul <paramref name="p"/>'s rows served by the two-tile <c>matvec_mma</c> (#907): <see cref="MatvecMaxRows"/> + 1 to
    /// <see cref="FewRowMmaMaxRows"/> where <see cref="UseWideFewRowMma"/> holds and the plan reads f32 x and whole weights (not the split-f16
    /// form, codebook decodes or split weight parts), else none (<see cref="MatvecMaxRows"/>). The GEMM launches and their f16 copy of x start above.
    /// The split-f16 form on tensor operations (<see cref="MatMulPlan.TensorOpsSplit"/>, #1318) keeps these rows on the f32 kernel too: its
    /// split-K GEMM took 0.14 ms for [256→2560] at 16 rows on the M6, the two-tile kernel 0.02 ms.
    /// </summary>
    private long WideFewRowMmaRows(MatMulPlan p)
        => (p.TensorOpsSplit || (!p.SplitHalf && p.WeightParts is null)) && !p.GemmOnly && UseWideFewRowMma(p.K, p.X.Shape[0] * p.RowsPerLead) ? FewRowMmaMaxRows : MatvecMaxRows;

    /// <summary>
    /// The few-row MMA variant: SIMD-groups per workgroup (K split) as llama.cpp's <c>kernel_mul_mv_mma</c> picks them: 8 above 6144 weight
    /// rows, 16 up to it (llama.cpp: 32 up to 64 rows, when the pipeline allows 1024 threads; here at most 512), never more than the K chunks. 8-row weight tiles per workgroup: 2 for single matrices, 1 for pairs
    /// (two matrices), fewer while the tiles would leave fewer than 128 workgroups (llama.cpp takes up to 4; on the M6, Llama-3.1-8B Q4_K_M at
    /// 8 rows, 4 tiles: 45.5 ms per step, these: 42.4 ms; <c>SHARPLIGHT_MV_MACROS=MM_NSG=n,MM_NT=n</c> overrides both).
    /// <paramref name="xTiles"/> 8-row tiles of x (<c>MM_RT</c>): 1 for <see cref="FewRowMmaMinRows"/> to 8 rows, 2 for 9 to
    /// <see cref="FewRowMmaMaxRows"/> (#907; at most 8 SIMD-groups; <c>SHARPLIGHT_MV_MMA2_MACROS</c> overrides that form's macros only).
    /// </summary>
    private KernelVariant FewRowMma(Func<string, Dictionary<string, string>, CompiledKernel> lib, Dictionary<string, string> m, long N, long K,
        Func<Bindings, long> rows, bool dual, DataType type, int xTiles = 1)
    {
        // The two-tile form at most 8: it holds twice the B fragments and accumulators (Llama-3.1-8B Q4_K_M 9 rows on the M6: 80 ms per step
        // with 16 SIMD-groups up to 6144 weight rows, 69 ms with 8, 80 ms with 4 everywhere).
        int nsg = N <= 6144 && xTiles == 1 ? 16 : 8;
        while (nsg > 1 && nsg > K / 64)
        {
            nsg /= 2;
        }

        long ntLimit = Math.Min(16384 / (nsg * 256), N / (128 * 8));
        int nt = dual ? 1 : 2;
        while (nt > 1 && nt > ntLimit)
        {
            nt /= 2;
        }

        var macros = new Dictionary<string, string>(m)
        {
            ["MM_NSG"] = nsg.ToString(CultureInfo.InvariantCulture), ["MM_NT"] = nt.ToString(CultureInfo.InvariantCulture), ["KERNEL_MATVEC_MMA"] = "1",
        };
        if (xTiles > 1)
        {
            macros["MM_RT"] = xTiles.ToString(CultureInfo.InvariantCulture);
        }

        foreach (var (key, value) in DiagnosticSwitches.MatvecExtraMacros)
        {
            macros[key] = value;
        }

        if (xTiles > 1)
        {
            foreach (var (key, value) in DiagnosticSwitches.WideMatvecExtraMacros)
            {
                macros[key] = value;
            }
        }

        long perGroup = 8 * long.Parse(macros["MM_NT"], CultureInfo.InvariantCulture);
        long minRows = xTiles > 1 ? MatvecMaxRows + 1 : FewRowMmaMinRows(type);
        long maxRows = xTiles > 1 ? FewRowMmaMaxRows : MatvecMaxRows;
        return new KernelVariant(b => rows(b) >= minRows && rows(b) <= maxRows, lib("matvec_mma", macros), b => new Grid(Grid.Div(N, perGroup)));
    }

    /// <summary>Subgroups per output row of the single-row split-K matvec (<c>MV_SK_SG</c> in <c>matvec_sk</c>).</summary>
    /// The device's <see cref="MatvecTuning.SplitKSubgroups"/> replaces the rule (#1051).
    private int SplitKMatvecSubgroups(long n, long k)
        => _opt.Matvec.SplitKSubgroups is { } sg && k >= _opt.Matvec.SplitKSubgroupsMinK ? sg : n <= 2048 || k >= 12288 ? 8 : 4;

    /// <summary>
    /// True when single rows of [.., <paramref name="k"/>] weights of <paramref name="type"/> run the rows-per-subgroup matvec <c>matvec_nr</c>
    /// (#1051, llama.cpp's mul_mv layout: <see cref="MatvecTuning.RowsPerSubgroupFormats"/>; Apple7's default, #1104) instead of the split-K
    /// <c>matvec_sk</c>. It sums in another order, so the row-invariant buckets of such a matmul take it too (<see cref="RowsPerSubgroupBucket"/>),
    /// and its single rows leave the multi-output and fused-bias launches (both <c>matvec_sk</c>).
    /// </summary>
    private bool UseRowsPerSubgroupMatvec(DataType type, long k) => k % 32 == 0 && _opt.Matvec.RowsPerSubgroupFor(type);

    /// <summary>
    /// True when the matvec bucket for up to <paramref name="columns"/> rows of [.., <paramref name="k"/>] weights of <paramref name="type"/> runs
    /// <c>matvec_nr</c>: single rows where <see cref="UseRowsPerSubgroupMatvec"/> holds, and the row-invariant buckets with them (#1104), so a
    /// verification row sums exactly as the single row. Plain buckets (<see cref="PlainMatvecRows"/>, <see cref="MetalPlainMatvecRows"/>) keep
    /// <c>matvec_sk</c>.
    /// </summary>
    private bool RowsPerSubgroupBucket(DataType type, long k, long columns)
        => (columns == 1 || InvariantBucket(columns)) && UseRowsPerSubgroupMatvec(type, k);

    /// <summary>
    /// The <c>matvec_nr</c> variant for <paramref name="columns"/> rows of x (<see cref="RowsPerSubgroupBucket"/>), serving the rows
    /// <paramref name="when"/> selects.
    /// </summary>
    private KernelVariant RowsPerSubgroupMatvec(Func<string, Dictionary<string, string>, CompiledKernel> lib, Dictionary<string, string> m, long n,
        Func<Bindings, bool> when, long columns)
    {
        int r0 = Math.Clamp(_opt.Matvec.RowsPerSubgroup, 1, 16);
        int sg = Math.Clamp(_opt.Matvec.RowsPerSubgroupSubgroups, 1, 32);
        var macros = new Dictionary<string, string>(m)
        {
            ["MV_COLS"] = columns.ToString(CultureInfo.InvariantCulture), ["MV_NR_R0"] = r0.ToString(CultureInfo.InvariantCulture),
            ["MV_NR_SG"] = sg.ToString(CultureInfo.InvariantCulture),
        };

        // The kernel writes its sums as explicit fma chains whatever MV_FMA_CHAIN says; drop it so plain and row-invariant compiles share one kernel.
        macros.Remove("MV_FMA_CHAIN");
        AddMatvecTuningMacros(macros);
        long perGroup = (long)r0 * sg;
        return new KernelVariant(when, lib("matvec_nr", macros), b => new Grid(Grid.Div(n, perGroup)));
    }

    /// <summary>
    /// Adds the device's split-K step and experiment macros (<see cref="MatvecTuning.Q4HalfSteps"/>, <see cref="MatvecTuning.Fp4SubBlockSteps"/>, <see cref="MatvecTuning.GridSubBlockSteps"/>, <see cref="MatvecTuning.GroupRunSteps"/>, <see cref="MatvecTuning.KQuantRunSteps"/>, <see cref="MatvecTuning.GroupByteSteps"/>,
    /// <see cref="MatvecTuning.ExtraMacros"/>) to a
    /// single-row matvec's: every split-K matvec of a compile takes them (single rows, row-invariant buckets, the multi-output and fused-bias
    /// launches), so a row's sum stays the same in all of them.
    /// </summary>
    private void AddMatvecTuningMacros(Dictionary<string, string> macros)
    {
        if (_opt.Matvec.Q4HalfSteps != 0)
        {
            macros["MV_Q4_HALF"] = $"{_opt.Matvec.Q4HalfSteps}";
        }

        if (_opt.Matvec.Fp4SubBlockSteps)
        {
            macros["MV_FP4_SUB"] = "1";
        }

        if (_opt.Matvec.GridSubBlockSteps)
        {
            macros["MV_IQ_SUB"] = "1";
        }

        if (_opt.Matvec.GroupRunSteps != 0)
        {
            macros["MV_G64_SUB"] = $"{_opt.Matvec.GroupRunSteps}";
        }

        if (_opt.Matvec.KQuantRunSteps != 0)
        {
            macros["MV_KQ_SUB"] = $"{_opt.Matvec.KQuantRunSteps}";
        }

        if (_opt.Matvec.GroupByteSteps != 0)
        {
            macros["MV_G64B_SUB"] = $"{_opt.Matvec.GroupByteSteps}";
        }

        foreach (var (name, value) in _opt.Matvec.ExtraMacros)
        {
            macros[name] = value;
        }
    }

    /// <summary>
    /// Output rows per workgroup of the single-row split-K matvec (<c>MV_SK_ROWS</c> in <c>matvec_sk</c>): 2 for single matrices
    /// with at least 1024 rows, else 1. Two rows per workgroup read each f32 activation from cache once for both rows (in f32,
    /// x is four times the bytes of FP8 weights) and keep two weight loads in flight per thread. Blackwell, FP8 at one row (µs):
    /// [17408→5120] 67 → 59, [5120→17408] 67 → 57, [5120→12288] 47 → 41, [5120→6144] 24 → 22 (27B FP8 decode step 22.5-23.1
    /// → 20.0-20.5 ms). The dual gate / up matvec (already two loads per thread) and narrow matrices (fewer workgroups:
    /// [5120→48] 3.6 → 4.4) keep one row.
    /// A row's products are added in the same order at either row count, but left to itself the driver contracts the plain sum
    /// of an 8-weight group differently in the two-row kernel (last-bit differences in about 60 % of the outputs). The two-row
    /// kernel therefore writes the sum as the explicit fma chain (<c>MV_FMA_CHAIN</c>), which is what the driver makes of the
    /// one-row kernel's plain sum, so the outputs equal those of one row per workgroup (greedy output unchanged on
    /// Llama-3.2-1B bf16 / Q8_0, Qwen3-0.6B bf16, Qwen3-8B Q4_K_M and gpt-oss-20b MXFP4; RTX PRO 4500 decode step: Llama-1B
    /// Q8_0 2.10 → 2.04 ms, gpt-oss-20b 4.37 → 4.16 ms, bf16 and Q4_K unchanged). <c>SHARPLIGHT_MV_ROWS=n</c> forces n (1 restores one row per workgroup).
    /// </summary>
    private static long SplitKMatvecRows(long n, bool dual) => DiagnosticSwitches.SplitKMatvecRows ?? (dual || n < 1024 ? 1 : 2);

    /// <summary>
    /// Output rows per workgroup of the single-row split-K matvec where it serves row-invariant rows (<see cref="InvariantBucket"/>;
    /// <c>MV_SK_ROWS</c>); <paramref name="singleRows"/> is the single-row kernel's count. Every row of x is its own f32 vector, so at 4
    /// rows a thread loads 128 bytes of x per 17 bytes of Q8_0 weights. With 1-2 output rows per workgroup, NVIDIA's Vulkan driver
    /// serves those loads far slower than NVRTC's code (27B Q8_0 dual gate / up [5120→17408] at 4 rows: 250 µs on Vulkan, 137 µs on
    /// CUDA; one row: 113 µs), and the 4-row verification step took 46 ms against 20.5 ms for one row (#153). More output rows per
    /// workgroup apply each x load to more weight rows: Vulkan 4-row step 46 → 29.5 ms, 2-row step 27.5 → 22.8 ms (single matrices
    /// 8 rows, dual pairs 2; dual pairs at 4 use more registers and gain nothing, benchmarks section 131). A row's sum does not
    /// depend on the count (same K split, same per-thread order, same reductions), so the rows stay bit-identical to single-row
    /// steps. CUDA (PTX) takes 4 rows for single matrices and 2 for dual pairs (#604, benchmarks section 321): with the transposed sums
    /// (<c>MV_XSUM</c>) the reductions no longer dominate, and re-reading x does. Where x does not fit in L1 (the 27B's down projection,
    /// K = 17408: 278 KB of f32 at 4 rows) every workgroup streams it from L2 again (RTX PRO 6000, 27B FP8 4-row step 27.7 → 23.9 ms,
    /// the plain compile's skinny GEMM 23.1-23.4; 8 rows: 25.7). <c>SHARPLIGHT_CUDA_MV_INVARIANT_ROWS=0</c> keeps the single-row counts there.
    /// Metal and matrices below 1024 rows keep the single-row count (fewer workgroups). <c>SHARPLIGHT_MV_INVARIANT_ROWS=single[,dual]</c>
    /// forces the counts.
    /// </summary>
    private long InvariantSplitKMatvecRows(long n, bool dual, long singleRows)
    {
        if (DiagnosticSwitches.InvariantSplitKMatvecRows is { } forced)
        {
            return dual ? forced[1] : forced[0];
        }

        if (n < 1024)
        {
            return singleRows;
        }

        if (_opt.Target == ShaderTarget.Ptx)
        {
            return DiagnosticSwitches.CudaInvariantMatvecRows ? (dual ? 2 : 4) : singleRows;
        }

        return _opt.Target == ShaderTarget.SpirV ? (dual ? 2 : 8) : singleRows;
    }

    /// <summary>
    /// Makes x readable by the weight kernels: rows of 16-byte aligned f32 with a stride divisible by four, copying to a
    /// dense temporary otherwise. Reports the row stride and the rows per leading index.
    /// </summary>
    private TensorRef PrepareMatMulInput(TensorRef x, string why, out long rowStride, out long rowsPerLead)
    {
        if (!TryRows(x, out rowStride, out rowsPerLead) || rowStride % 4 != 0 || x.ByteOffset % 16 != 0 || x.Type != DataType.F32)
        {
            x = DenseTemp(x, why);
            TryRows(x, out rowStride, out rowsPerLead);
        }

        return x;
    }

    /// <summary>
    /// Two matmuls sharing x whose outputs only feed one elementwise group (e.g. SwiGLU gate/up + silu·mul):
    /// small batches run one dual matvec / int-dot matvec / skinny GEMM that computes both and applies the group per element,
    /// fp8 weights from 17 rows the dual fp8 GEMM; other batches run the regular launches (matmul, matmul, elementwise).
    /// </summary>
    private void LowerDualMatMul(Node a, Node bNode, List<Node> group, Value output)
    {
        if (BatchInvariantMatMul(a) && BatchInvariantMatMul(bNode))
        {
            // Batch-invariant serving (#1471): the dual gemm_cm2 forms with the group in their store (#1584), else both products on
            // gemm_cm2 from one row and the group as its own launch.
            if (LowerBatchInvariantDualMatMul(a, bNode, group, output))
            {
                return;
            }

            LowerMatMul(a);
            LowerMatMul(bNode);
            LowerElementwise(group, [output]);
            return;
        }

        var x = Ref(a.Inputs[0]);
        var weightA = Ref(a.Inputs[1]);
        var weightB = Ref(bNode.Inputs[1]);
        long N = weightA.Shape[0];
        long K = weightA.Shape[1];
        // Batch-invariant FP8 pairs (#1472): the hand-written dual FP8 GEMM serves every row count (no fused matvec / skinny GEMM for few
        // rows); a pair it cannot take runs as two batch-invariant products and the group.
        bool fp8AllRows = BatchInvariantFp8(weightA.Type, N, K);
        if (fp8AllRows && (weightB.Type != weightA.Type || weightB.Shape[0] != N || !DiagnosticSwitches.Fp8DualGemm
                           || DualEpilogueCudaSource(a, bNode, group, output) is null))
        {
            LowerMatMul(a);
            LowerMatMul(bNode);
            LowerElementwise(group, [output]);
            return;
        }

        x = PrepareMatMulInput(x, "matmul", out long xStride, out long rowsPerLead);
        var y = Produce(output);
        int format = WeightFormat(weightA.Type) ?? throw new NotSupportedException($"MatMul weight type {weightA.Type}");
        var macros = AlignMatMulLoads(Macros(("WFMT", format), ("K", K), ("N", N), ("X_STRIDE", xStride), ("Y_STRIDE", N), ("ROW_BYTES", weightA.Type.ByteSize(K) + "ull"), ("DUAL", 1)),
            weightA.Type);

        var tx = x;
        Func<Bindings, long> rows = b => Rows(b, tx) * rowsPerLead;
        var groupNames = string.Join(",", group.Select(g => g.Op.Name));
        var outer = _launchCondition;
        // NVFP4 pairs whose every row count the dual FP4 GEMM serves (#1110): no fused matvec for few rows.
        bool fp4AllRows = weightB.Type == weightA.Type && NativeFp4TakesAllRows(a, weightA.Type, K) && UseNativeFp4Gemm(a, weightA.Type, N, K, xStride, N)
                          && DualEpilogueCudaSource(a, bNode, group, output) is not null;
        long fusedMaxRows = fp4AllRows || fp8AllRows ? 0 : MatvecMaxRows;
        if (UseIntDotMatvec(a, weightA.Type, K))
        {
            fusedMaxRows = Math.Max(MatvecMaxRows, IntDotMaxRows(weightA.Type, K, N));
            string intDotSource = DualEpilogueSource(a, bNode, group, output, "mmvq.slang");
            EmitIntDotMatvec($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group], a.Inputs[0], x, xStride, rowsPerLead,
                [weightA, weightB], y, N, K,
                intDotMacros => _compiler.Compile("mmvq_dual.slang", intDotSource, "mmvq", _opt.Target, intDotMacros, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken),
                output: output);
            var outsideIntDot = OutsideIntDotRange(x, rowsPerLead, weightA.Type, K, N);
            _launchCondition = b => (outer?.Invoke(b) ?? true) && outsideIntDot(b);
        }

        string source = DualEpilogueSource(a, bNode, group, output, "matmul.slang");
        bool dualIntDot = UseIntDotMatvec(a, weightA.Type, K);
        long dualSkinnyMin = dualIntDot ? IntDotSkinnyMinRows(weightA, K, N) : SkinnyMinRowsFor(weightA.Type, K, dual: true, epilogue: false);
        Func<long, bool>? kquantDual = null;
        if (dualIntDot && weightB.Type == weightA.Type && DiagnosticSwitches.SkinnyGemm && CoopUsable(a, weightA.Type, K)
            && NativeKQuantSkinnyRange(weightA.Type, N, K, dualSkinnyMin) is { } kquantRange)
        {
            // K-quant pairs past the int-dot matvec's 4 rows: the hand-written K-quant GEMM's dual form from there to 64 rows (#599),
            // instead of the dual skinny GEMM at 5-8 rows and the dual form from 9.
            kquantDual = EmitNativeKQuantDualGemm($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group],
                a.Inputs[0], x, xStride, rowsPerLead, weightA, weightB, y, N, K, DualEpilogueCudaSource(a, bNode, group, output),
                DualEpilogueSource(a, bNode, group, output, "gemm_kq.slang"), kquantRange.Min - 1, skinnyRows: true, output: output);
            if (kquantDual is not null)
            {
                var beforeKQuant = _launchCondition;
                var served = kquantDual;
                _launchCondition = b => (beforeKQuant?.Invoke(b) ?? true) && !served(rows(b));
                fusedMaxRows = Math.Max(fusedMaxRows, kquantRange.Max);
            }
        }

        if (kquantDual is null && !fp8AllRows && DiagnosticSwitches.SkinnyGemm && CoopUsable(a, weightA.Type, K) && SkinnyMaxRowsFor(N, weightA) >= dualSkinnyMin)
        {
            // Up to 16 rows (above the int-dot range for formats with one): both matrices on the skinny GEMM with the group as
            // its epilogue.
            var beforeSkinny = _launchCondition;
            EmitSkinnyGemm(dualSkinnyMin, $"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group], a.Inputs[0], x, xStride, rowsPerLead,
                [weightA, weightB], y, N, K, macros,
                skinnyMacros => _compiler.Compile("matmul_dual.slang", source, "gemm_sk", _opt.Target,
                    new Dictionary<string, string>(skinnyMacros) { ["KERNEL_GEMM_SK"] = "1" }, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken),
                cudaEpilogue: weightB.Type == weightA.Type ? DualEpilogueCudaSource(a, bNode, group, output) : null);
            _launchCondition = b => (beforeSkinny?.Invoke(b) ?? true) && !InSkinnyRange(rows(b), N, weightA, dualSkinnyMin);
            fusedMaxRows = Math.Max(fusedMaxRows, SkinnyMaxRowsFor(N, weightA));
        }

        CompiledKernel DualLib(string entry, Dictionary<string, string> entryMacros)
            => _compiler.Compile("matmul_dual.slang", source, entry, _opt.Target,
                new Dictionary<string, string>(entryMacros) { ["KERNEL_" + entry.ToUpperInvariant()] = "1" }, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        if (!fp4AllRows && !fp8AllRows)
        {
            var dualVariants = MatvecVariants(DualLib, macros, N, K, rows, weightA.Type);
            if (UseWideFewRowMma(K, x.Shape[0] * rowsPerLead) && fusedMaxRows == MatvecMaxRows)
            {
                // Metal: the pair at 9-16 rows on the two-tile few-row MMA kernel with the group as its epilogue (#907).
                dualVariants.Add(FewRowMma(DualLib, macros, N, K, rows, dual: true, weightA.Type, xTiles: 2));
                fusedMaxRows = FewRowMmaMaxRows;
            }

            Emit($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group],
                dualVariants,
                [Pointer(x), Pointer(weightA), Pointer(weightB), Pointer(y), TokenArg(x, rowsPerLead)],
                [x, weightA, weightB], [y]);
        }

        // Larger batches: fp8 weights run one dual GEMM with the group as its epilogue from 17 rows (above 64 rows only where the
        // separate GEMMs would not split K); otherwise the regular matmuls and the elementwise group, skipped while a fused
        // launch serves the rows.
        long fusedBelow = fusedMaxRows;
        // 16-bit weights with the vendor GEMM library: from LibraryGemmMinRows rows the two matmuls run on the library (LowerMatMul
        // below) and the group as its own launch, instead of the dual gemm_cm2.
        // Also for pairs marked F32ActivationsAttribute (see UseLibraryGemm).
        bool library = LibraryGemmUsable(weightA.Type, N, K, rowsPerLead, x.Shape[0]) && weightB.Type == weightA.Type;
        _launchCondition = b => (outer?.Invoke(b) ?? true) && rows(b) > fusedBelow;
        bool dualFp8 = EmitDualFp8Gemm($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group], a.Inputs[0], x,
            xStride, rowsPerLead, weightA, weightB, y, N, K, DualEpilogueSource(a, bNode, group, output, "gemm_fp8.slang"),
            UseNativeFp8Gemm(weightA.Type, N, K) ? DualEpilogueCudaSource(a, bNode, group, output) : null, out var dualFp8Serves, output,
            UniformFp8ScaleGroups(a.Inputs[1], weightA) && UniformFp8ScaleGroups(bNode.Inputs[1], weightB));
        // The hand-written f16 GEMM serves the pair from LibraryGemmMinRows rows as one dual launch with the group as its epilogue
        // (instead of two GEMMs and the elementwise launch), unless x's f16 copy is row-ranged (its scaling must be undone before
        // a nonlinear epilogue).
        // NVFP4 pairs on the block-scaled FP4 MMA: one dual FP4 GEMM with the group in its store.
        var fp4Dual = dualFp8 ? _ => false : EmitDualFp4Gemm($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group],
            a.Inputs[0], x, xStride, rowsPerLead, weightA, weightB, y, N, K, DualEpilogueCudaSource(a, bNode, group, output), output);
        Func<long, bool> nativeDual = _ => false;
        if (!dualFp8 && library && NativeGemmF16 && DualEpilogueCudaSource(a, bNode, group, output) is { } f16Epilogue)
        {
            long rowsMax = x.Shape[0] * rowsPerLead;
            string label = $"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]";
            var half = QuantizedActivations(label, [a, bNode, .. group], a.Inputs[0], x, xStride, rowsPerLead, K, LibraryGemmMinRows, rowsMax, ActivationCode.F16);
            if (!_rangeScales.ContainsKey(half))
            {
                EmitNativeF16($"{label} native", [a, bNode, .. group], sk => NativeF16Variants(N, K, rowsMax, f16Epilogue, rows, LibraryGemmMinRows, streamK: sk),
                    [Pointer(half), Pointer(weightA), Pointer(weightB), Pointer(y), TokenArg(x, rowsPerLead)],
                    [half, weightA, weightB], [y]);
                nativeDual = r => r >= LibraryGemmMinRows;
            }
        }

        // K-quant pairs at 9-64 rows: the hand-written K-quant GEMM's dual form, the group in its store (unless it serves them from 5 rows already).
        kquantDual ??= dualFp8 ? null : EmitNativeKQuantDualGemm($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group],
            a.Inputs[0], x, xStride, rowsPerLead, weightA, weightB, y, N, K, DualEpilogueCudaSource(a, bNode, group, output),
            DualEpilogueSource(a, bNode, group, output, "gemm_kq.slang"), fusedBelow, output: output);
        // K-quant / Q8_0 pairs on the hand-written int8 MMA GEMM (prompt batches, above the K-quant decode GEMM's dual form): its dual
        // form, the group in its store.
        var mmqDual = dualFp8 ? null : EmitNativeMmqDualGemm($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group],
            a.Inputs[0], x, xStride, rowsPerLead, weightA, weightB, y, N, K, DualEpilogueCudaSource(a, bNode, group, output),
            kquantDual is null ? fusedBelow : Math.Max(fusedBelow, NativeKQuantMaxRowsFor(weightA.Type, N, K)), output);
        var dualCondition = _launchCondition;
        _launchCondition = b => (dualCondition?.Invoke(b) ?? true) && !fp4Dual(rows(b));
        var dualGemm2 = dualFp8 ? null : EmitDualGemm2($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]", [a, bNode, .. group],
            a.Inputs[0], x, xStride, rowsPerLead, weightA, weightB, y, N, K, DualEpilogueSource(a, bNode, group, output, "matmul.slang"), output,
            library ? LibraryGemmMinRows : long.MaxValue);
        // Metal tensor operations (M5 / M6): the pair on the dual gemm_sg, the group in its store.
        var dualSmall = dualFp8 || dualGemm2 is not null ? null : EmitDualSmallMatrixGemm($"matmul2 {output.Name} [{K}→{N}]x2 {weightA.Type} fused[{groupNames}]",
            [a, bNode, .. group], a.Inputs[0], x, xStride, rowsPerLead, weightA, weightB, y, N, K, DualEpilogueSource(a, bNode, group, output, "matmul.slang"),
            output, fusedBelow);
        bool FusedServes(long r) => (dualFp8 && dualFp8Serves(r)) || nativeDual(r) || (dualGemm2?.Invoke(r) ?? false) || (dualSmall?.Invoke(r) ?? false)
                                    || (kquantDual?.Invoke(r) ?? false) || (mmqDual?.Invoke(r) ?? false) || fp4Dual(r);
        // #2487: where the fused launches serve every row count up to x's bound (K-quant pairs on CUDA: the int-dot matvec, the K-quant
        // decode GEMM's and the int8 MMA GEMM's dual forms), the separate products never run. Lowering them anyway placed both [rows, N]
        // f32 products in the arena next to the group's output and its f16 / q8_1 copies: the RTX 4090 decode arena of Llama-3.2-3B /
        // Qwen3-4B Q4_K_M at 2048 rows 344 / 387 MiB, without them 216 / 235.
        long maxRows = x.Shape[0] * rowsPerLead;
        bool separate = false;
        for (long r = fusedBelow + 1; r <= maxRows && !separate; r++)
        {
            separate = !FusedServes(r);
        }

        if (separate)
        {
            _launchCondition = b => (outer?.Invoke(b) ?? true) && rows(b) > fusedBelow && !FusedServes(rows(b));
            LowerMatMul(a);
            LowerMatMul(bNode);
            LowerElementwise(group, [output]);
        }

        _launchCondition = outer;
    }

    /// <summary>
    /// A matmul whose output only feeds the Add of a bias row vector (<see cref="LoweringUnit.BiasAdd"/>): single activation rows
    /// on the f32 split-K matvec add the bias in its store (one launch and one dependency level less per projection, e.g. the
    /// biased q / k / v / o projections of a decode step); other row counts, and formats whose single rows take the integer-dot
    /// matvec, run the matmul and the Add as before. The fused store computes the same f32 sum as the Add kernel.
    /// </summary>
    private void LowerMatMulBias(Node matmul, Node add)
    {
        var w = Ref(matmul.Inputs[1]);
        long N = w.Shape[0];
        long K = w.Shape[1];
        var outer = _launchCondition;
        // Single rows on matvec_nr (#1104) take the matmul's own launch and the Add, as its row-invariant buckets do.
        bool singleRowMatvec = K % 8 == 0 && K >= 1024 && (!UseIntDotMatvec(matmul, w.Type, K) || IntDotMinRows(w.Type) > 1)
                               && !UseRowsPerSubgroupMatvec(w.Type, K) && !NativeFp4TakesAllRows(matmul, w.Type, K) && !BatchInvariantMatMul(matmul)
                               && !BatchInvariantFp8(w.Type, N, K);
        if (singleRowMatvec)
        {
            var x = PrepareMatMulInput(Ref(matmul.Inputs[0]), "matmul", out long xStride, out long rowsPerLead);
            var bias = Ref(add.Inputs[matmul.Output == add.Inputs[0] ? 1 : 0]);
            var y = Produce(add.Output);
            int format = WeightFormat(w.Type) ?? throw new NotSupportedException($"MatMul weight type {w.Type}");
            int skSg = SplitKMatvecSubgroups(N, K);
            long skRows = SplitKMatvecRows(N, dual: false);
            var macros = Macros(("WFMT", format), ("K", K), ("N", N), ("X_STRIDE", xStride), ("Y_STRIDE", N), ("ROW_BYTES", w.Type.ByteSize(K) + "ull"),
                ("MV_COLS", 1), ("MV_SK_SG", skSg), ("MV_SK_ROWS", skRows), ("BIAS", 1),
                // The explicit fma chain of MatvecVariants' launches, so a projection's single rows equal its rows of 2-8-row steps and
                // its rows in the group's multi-output matvec.
                ("MV_FMA_CHAIN", 1));
            AddTransposedSums(macros);
            AddMatvecTuningMacros(macros);
            AlignMatMulLoads(macros, w.Type);

            var tx = x;
            Func<Bindings, long> rows = b => Rows(b, tx) * rowsPerLead;
            KernelVariant[] variants = [new KernelVariant(b => rows(b) == 1, Lib("matmul.slang", "matvec_sk", macros), _ => new Grid(Grid.Div(N, skRows)))];
            if (DiagnosticSwitches.MultiMatvec && rowsPerLead == 1 && _multiGemmOf.TryGetValue(matmul, out var group))
            {
                // The q / k / v group's MULTI_BIAS multi-output matvec (EmitBiasMultiMatvec) serves these rows when every member records one.
                var shared = AlignMatMulLoads(Macros(("WFMT", format), ("K", K), ("N", N), ("X_STRIDE", xStride), ("Y_STRIDE", N), ("ROW_BYTES", w.Type.ByteSize(K) + "ull")), w.Type);
                if (group.BiasMatvecParts.TryAdd(matmul, new MultiMatvecPart(x, w, y, shared, outer, rows, TokenArg(x, rowsPerLead), bias, add)))
                {
                    variants = Unless(variants, b => !(group.BiasMatvecServes?.Invoke(b) ?? false));
                }
                else
                {
                    group.BiasMatvecUsable = false;
                }
            }

            Emit($"matmul {matmul.Output.Name} [{K}→{N}] {w.Type} +bias", [matmul, add],
                variants,
                [Pointer(x), Pointer(w), Pointer(y), Pointer(bias), TokenArg(x, rowsPerLead)],
                [x, w, bias], [y]);
            _launchCondition = b => (outer?.Invoke(b) ?? true) && rows(b) != 1;
        }

        LowerMatMul(matmul, DiagnosticSwitches.NoMatMulEpilogue ? null : new MatMulEpilogue([add], add.Output));
        if (DiagnosticSwitches.NoMatMulEpilogue)
        {
            LowerSeparateEpilogue(matmul, new MatMulEpilogue([add], add.Output), _launchCondition);
        }

        _launchCondition = outer;
    }

    /// <summary>Source of the <c>epi2</c> epilogue that applies the fused elementwise group to both matmul results.</summary>
    private static string DualEpilogueSource(Node a, Node bNode, List<Node> group, Value output, string kernelFile)
    {
        var name = new Dictionary<Value, string> { [a.Output] = "m0", [bNode.Output] = "m1" };
        var src = new StringBuilder();
        src.AppendLine("#include \"math_ext.slang\"");
        src.AppendLine("float epi2(float m0, float m1) {");
        foreach (var node in group)
        {
            var local = "v" + name.Count;
            src.AppendLine($"  float {local} = {OpExpr(node, [.. node.Inputs.Select(i => name[i])])};");
            name[node.Output] = local;
        }

        src.AppendLine($"  return {name[output]};");
        src.AppendLine("}");
        src.AppendLine($"#include \"{kernelFile}\"");
        return src.ToString();
    }

    /// <summary>
    /// Token rows of the gemm_cm2 tile for a batch of <paramref name="rows"/>: 32, 48 or 64 for small batches (decode of many
    /// sequences), where a 128-token tile would mostly multiply padding, else 128.
    /// </summary>
    /// <remarks>
    /// The split-f16 form (<paramref name="splitHalfColumns"/>, its output columns, and <paramref name="splitHalfK"/>; 0 for other GEMMs)
    /// uses 64-token tiles for weights of up to <see cref="SplitHalfTile64MaxWeights"/> values (an encoder's projections) unless
    /// <paramref name="wideTiles"/> (<see cref="MatMulPlan.WideSplitTiles"/>) (#1747: RTX 4090, ViT-B/16 fp32 at batch 8 / 32 and
    /// DINOv2-L fp32 at batch 8 / 32, GPU ms, Vulkan strict 9.11 / 31.9 / 42.4 / 141.3 → 8.75 / 29.1 / 36.6 / 127.3, fast precision
    /// 3.79 / 12.5 / 15.6 / 51.3 → 3.16 / 10.5 / 12.1 / 43.4, CUDA alike; the 128-token tiles' one 8-warp workgroup per SM leaves the
    /// GEMM latency-bound, benchmarks/1747.md). Otherwise, as before, up to
    /// <see cref="SplitHalfTile64MaxRows"/> rows when the 128-token grid has under <see cref="SplitHalfTile64MaxWorkgroups"/>
    /// workgroups: its
    /// 128-token tiles hold two accumulator sets in about 220 registers (one 8-warp workgroup per SM), and a few hundred rows
    /// leave such grids to deep K splits of a few steps each (vit-base at 197 rows: 40.8 -> 38.8 us for [3072 -> 768], 34.7 ->
    /// 28.5 us for [768 -> 2304]; bert-base's 128-row matmuls move from the SIMT GEMM to tensor cores). Wide outputs (a vocabulary
    /// head) already fill the device with 128-token tiles, which read each weight tile half as often.
    /// </remarks>
    private static int Gemm2TileRowsFor(long rows, long splitHalfColumns = 0, bool frag8 = false, long splitHalfK = 0, bool wideTiles = false)
        => frag8 ? (rows <= 32 && DiagnosticSwitches.Gemm2Skinny ? 32 : Frag8SplitTileRows)
            : !DiagnosticSwitches.Gemm2Skinny ? Gemm2TileRows
            : rows <= 32 ? 32
            : rows <= 48 && splitHalfColumns == 0 && DiagnosticSwitches.Gemm2Tile48 ? 48
            : rows <= 64 || (splitHalfColumns > 0 && !wideTiles && splitHalfColumns * splitHalfK <= SplitHalfTile64MaxWeights)
              || (rows <= SplitHalfTile64MaxRows && splitHalfColumns > 0
                && Grid.Div(splitHalfColumns, Gemm2Columns(Gemm2TileRows)) * Grid.Div(rows, Gemm2TileRows) < SplitHalfTile64MaxWorkgroups) ? 64
            : Gemm2TileRows;

    /// <summary>
    /// <see cref="Gemm2TileRowsFor(long, long, bool, long, bool)"/> for planned matmul <paramref name="p"/>: the split-f16 form's tile rule, capped at
    /// <see cref="Frag8SplitTileRows"/> for its 8x8-fragment form (<see cref="MatMulPlan.Frag8"/>).
    /// </summary>
    private static int Gemm2TileRowsFor(MatMulPlan p, long rows) => Gemm2TileRowsFor(rows, SplitHalfColumns(p), p.Frag8, p.K, p.WideSplitTiles);

    /// <summary>
    /// Token tile of the split-f16 GEMM on 8x8 fragments (<c>GEMM_FRAG8</c>, #263) beyond 32 rows: its 64 x 128 tiles of the three-product
    /// form take 30 KiB of threadgroup memory (Metal has 32 KiB); 128-token tiles would take 40 KiB.
    /// </summary>
    private const int Frag8SplitTileRows = 64;

    /// <summary>Largest batch the split-f16 GEMM runs with 64-token tiles.</summary>
    private static long SplitHalfTile64MaxRows => DiagnosticSwitches.SplitHalfTile64MaxRows ?? 256;

    /// <summary>
    /// Largest weights (N · K values) of the split-f16 GEMM on 64-token tiles at every row count (unless <see cref="MatMulPlan.WideSplitTiles"/>,
    /// see <see cref="Gemm2TileRowsFor(long, long, bool, long, bool)"/>): encoder projections (ViT-L / DINOv2-L 4M, ViT-g 9.4M), whose tiles
    /// stay in L2; larger weights (an LLM's, read once per token tile) keep the earlier rule. <c>SHARPLIGHT_SPLIT_TILE64_MAX_WEIGHTS=n</c>
    /// (0: the earlier rule only).
    /// </summary>
    private static long SplitHalfTile64MaxWeights => DiagnosticSwitches.SplitHalfTile64MaxWeights ?? (16L << 20);

    /// <summary>128-token split-f16 grids of at least this many workgroups keep 128-token tiles.</summary>
    private static long SplitHalfTile64MaxWorkgroups => DiagnosticSwitches.SplitHalfTile64MaxWorkgroups ?? 160;

    /// <summary>
    /// gemm_cm2 layout (warps M, warps N, fragments M, fragments N) of a tile with <paramref name="tileRows"/> tokens and
    /// a K block of 64 (<paramref name="wideK"/>) or 32. Every thread stages at least one 8-value activation group per K
    /// block, so the 32-token tile with a 32-value K block has only 4 warps. 128-token tiles use 4 warps of 64x64
    /// (<paramref name="splitHalf"/> false) or 8 warps of 64x32 (the split-f16 form, see <see cref="Gemm2Macros"/>).
    /// </summary>
    /// <remarks>
    /// The 4-warp 128x128 tile runs two workgroups per SM (255 registers, 40 KB of shared memory each). On the RTX PRO 4500 it
    /// beat the 8-warp layout, which used to take grids of 384+ workgroups, at every grid size measured (128-1536 tiles; Q4_K,
    /// Q6_K, Q8_0 and bf16 weights): [4096 → 14336] Q4_K at 512 rows 632 → 487 us, bf16 [2048 → 6144] at 2048 rows 575 → 429 us.
    /// </remarks>
    private static int[] Gemm2Layout(int tileRows, bool splitHalf, bool wideK = true) => tileRows switch
    {
        32 => DiagnosticSwitches.Gemm2Layout32 ?? (wideK ? [2, 4, 1, 2] : [1, 4, 2, 2]),
        48 => wideK ? [1, 4, 3, 2] : [1, 2, 3, 4],
        64 => DiagnosticSwitches.Gemm2Layout64 ?? [2, 4, 2, 2],
        _ => DiagnosticSwitches.Gemm2Layout ?? (splitHalf ? [2, 4, 4, 2] : [2, 2, 4, 4]),
    };

    /// <summary>Weight rows (output columns) of the gemm_cm2 tile with <paramref name="tileRows"/> tokens.</summary>
    private static int Gemm2Columns(int tileRows)
    {
        var layout = Gemm2Layout(tileRows, splitHalf: false);
        return layout[1] * layout[3] * 16;
    }

    /// <summary>
    /// Macros of gemm_cm2 for a tile of <paramref name="tileRows"/> tokens (layouts: <see cref="Gemm2Layout"/>) launched with
    /// <paramref name="kSplit"/> K slices (the caller adds SPLITK). <paramref name="deepK"/>: K blocks of <see cref="DeepBlockK"/> values
    /// with the unconditional prefetch (<see cref="InvariantDeepK"/>).
    /// </summary>
    private Dictionary<string, string> Gemm2Macros(Dictionary<string, string> m, int tileRows, int kSplit = 1, bool deepK = false)
    {
        bool split = m.TryGetValue("GEMM_SPLIT", out var splitMacro) && splitMacro == "1";
        // The single-product form (SPLIT_PARTS 1, fast matrix precision) stages 64-value K blocks like the f16 GEMM (vit-base b1
        // 1.38 -> 1.24 ms, whisper-tiny 1.13 -> 1.00 ms of GPU time against 32-value blocks).
        bool splitLo = split && !(m.TryGetValue("SPLIT_PARTS", out var parts) && parts == "1");
        bool frag8 = m.ContainsKey("GEMM_FRAG8");
        if (frag8 && tileRows > Frag8SplitTileRows)
        {
            throw new NotSupportedException($"The split-f16 GEMM on 8x8 fragments has no {tileRows}-token tile.");
        }

        // With whole 16-bit weights (SPLIT_W16) the tiles of up to 64 tokens have room for 64-value blocks within Vulkan's 48 KB (RTX 4090,
        // 64 rows, f16 [4096 → 14336] 266 -> 166 us, section 208); the 128-token tile does not (55 KB).
        // The 8x8-fragment form (GEMM_FRAG8) keeps 32-value blocks for both: Metal's 32 KiB hold no 64-value lo tiles.
        bool wideK = (!splitLo || (m.ContainsKey("SPLIT_W16") && tileRows < Gemm2TileRows && !frag8)) && DiagnosticSwitches.GemmBlockK == 64 && long.Parse(m["K"], CultureInfo.InvariantCulture) % 64 == 0;
        // The split form keeps two accumulator sets live (the step's products, then the f32 sums): the 8-warp layout's
        // 64x32 subgroup tiles leave registers for them, the 4-warp layout's 64x64 tiles spill (vit [768 → 3072]: 151 against 196 us).
        // The single-product form is also faster on the 8-warp layout (whisper-tiny 1.00 -> 0.93 ms).
        int[] layout = Gemm2Layout(tileRows, split, wideK);
        int threads = layout[0] * layout[1] * 32;
        int columns = layout[1] * layout[3] * 16;
        int blockK = deepK && wideK ? DeepBlockK : wideK ? 64 : 32;
        if (layout[0] * layout[2] * 16 != tileRows || (tileRows == Gemm2TileRows && columns != Gemm2TileColumns)
            || columns != Gemm2Columns(tileRows) || tileRows * blockK / 8 % threads != 0 || columns * blockK / 16 % threads != 0)
        {
            throw new NotSupportedException($"GEMM layout {string.Join(',', layout)} does not give {tileRows}-token tiles staged evenly by its threads.");
        }

        // Sized for the added macros (copying m and growing it was a measurable part of lowering, #1952); m's entries first, in its order.
        var result = new Dictionary<string, string>(m.Count + 8, m.Comparer);
        foreach (var (name, value) in m)
        {
            result[name] = value;
        }

        result["WARPS_M"] = layout[0].ToString(CultureInfo.InvariantCulture);
        result["WARPS_N"] = layout[1].ToString(CultureInfo.InvariantCulture);
        result["FRAG_M"] = layout[2].ToString(CultureInfo.InvariantCulture);
        result["FRAG_N"] = layout[3].ToString(CultureInfo.InvariantCulture);
        result["GBK"] = blockK.ToString(CultureInfo.InvariantCulture);
        AddTileGroup(result);
        if (blockK == DeepBlockK || FetchAlways(m, blockK, kSplit))
        {
            result["GEMM_FETCH_ALWAYS"] = "1";
        }

        foreach (var (name, value) in DiagnosticSwitches.GemmExtraMacros)
        {
            result[name] = value;
        }

        return result;
    }

    /// <summary>
    /// True when gemm_cm2's default K loop issues its prefetch unconditionally (<c>GEMM_FETCH_ALWAYS</c>, matmul.slang), outside the
    /// expert-grouped and dual GEMMs (not measured): see <see cref="FetchAlwaysRule"/>. The conditional prefetch shares its predicate
    /// with the staging, so ptxas puts the loads and the weight decode in one block before the MMAs, and every warp waits there for its
    /// loads; unconditional loads are interleaved with the MMAs and the decode follows them (benchmarks.md section 241).
    /// </summary>
    private bool FetchAlways(Dictionary<string, string> m, int blockK, int kSplit)
        => !m.ContainsKey("MOE") && !m.ContainsKey("DUAL") && m.TryGetValue("WFMT", out var wfmt)
           && s_weightFormats.Where(f => f.Value.ToString(CultureInfo.InvariantCulture) == wfmt).Select(f => f.Key).FirstOrDefault() is { } format
           && FetchAlwaysRule(_opt.Target, format, long.Parse(m["K"], CultureInfo.InvariantCulture) / blockK / kSplit, kSplit,
               ada: _opt.Has(DeviceFeatures.NativeGemmInt8Preferred), nvidiaMatrices: _opt.Has(DeviceFeatures.MatrixMmaLayout));

    /// <summary>
    /// Where the unconditional prefetch measured faster at 512 rows (A/B of the same launches, benchmarks.md sections 241 and 347):
    /// <list type="bullet">
    /// <item>CUDA on Ada (<paramref name="ada"/>: <see cref="DeviceFeatures.NativeGemmInt8Preferred"/>, which only compute capability 8.9
    /// sets): MXFP4 at every split (RTX 4090: −1 to −8 %, also slices of 56-136 steps −4 to −6 %), Q4_K only without a K split (−2 to
    /// −7 %; every split launch lost, +2 to +20 %, slices of 16-40 steps too).</item>
    /// <item>Other CUDA GPUs (measured: Blackwell sm_120): MXFP4 and Q4_K without a K split or with slices of at most
    /// <see cref="FetchAlwaysMaxSliceSteps"/> steps (RTX PRO 4500 / 6000: −0 to −18 %; slices of 56+ steps lost 2-9 %).</item>
    /// <item>Vulkan on NVIDIA (<paramref name="nvidiaMatrices"/>: <see cref="DeviceFeatures.MatrixMmaLayout"/>): f16 and bf16 weights
    /// (RTX 4090: −4 to −22 % wherever the launch has a wave of tiles, small split-K launches level within the noise). Quantized
    /// weights keep the conditional prefetch there: [5120 → 17408] lost 13-28 % for every format, launches of few tiles 4-17 %, Q8_0
    /// everywhere, while other shapes gained up to 15 % (no rule of format, split and slice length fits).</item>
    /// </list>
    /// Q6_K keeps the conditional prefetch on CUDA (Blackwell up to +14 %; on Ada it does not reach gemm_cm2 by default).
    /// </summary>
    internal static bool FetchAlwaysRule(ShaderTarget target, DataType format, long sliceSteps, int kSplit, bool ada, bool nvidiaMatrices)
        => target switch
        {
            ShaderTarget.Ptx when ada => format == DataType.MXFP4 || (format == DataType.Q4_K && kSplit == 1),
            ShaderTarget.Ptx => (format == DataType.MXFP4 || format == DataType.Q4_K) && (kSplit == 1 || sliceSteps <= FetchAlwaysMaxSliceSteps),
            ShaderTarget.SpirV when nvidiaMatrices => format == DataType.F16 || format == DataType.BF16,
            _ => false,
        };

    /// <summary>Longest split-K slice (K steps) that takes the unconditional prefetch on CUDA outside Ada (<see cref="FetchAlwaysRule"/>).</summary>
    private const long FetchAlwaysMaxSliceSteps = 48;

    /// <summary>Smallest weight matrix (bytes) whose GEMM launches use the grouped tile order.</summary>
    private const long TileGroupMinWeightBytes = 48L << 20;

    /// <summary>
    /// Token tiles per group of the grouped tile order (<c>grouped_tile</c> in common.slang) of gemm_cm2, the int8 GEMM and the
    /// fp8 GEMM. Launched column tiles first, the workgroups running at once cover one or two token tiles and every weight tile,
    /// so a weight matrix larger than the L2 cache is read from DRAM once per token tile. In groups of 16 token tiles (2048 rows)
    /// they share a few weight tiles instead. RTX PRO 4500, f16 weights, 2048 rows: [4096 → 12288] 104 → 128 TFLOPS, [12288 →
    /// 4096] 99 → 105; 8192 rows: [4096 → 12288] 98 → 125. Each output is computed exactly as before. Launches with K splits keep
    /// the launch order (at 512 rows the grouped order lost 7 % on [12288 → 4096], whose grid is split), and so do matrices under
    /// <see cref="TileGroupMinWeightBytes"/>, which stay in L2 anyway (bf16 [4096 → 4096], Q4_K / Q8_0 of the 8B: 2-4 % slower grouped).
    /// </summary>
    private static void AddTileGroup(Dictionary<string, string> macros)
    {
        if (DiagnosticSwitches.GemmTileGroup <= 0 || !macros.TryGetValue("ROW_BYTES", out var rowBytes) || !macros.TryGetValue("N", out var n))
        {
            return;
        }

        long weightBytes = long.Parse(rowBytes.TrimEnd('u', 'l'), CultureInfo.InvariantCulture) * long.Parse(n, CultureInfo.InvariantCulture);
        if (weightBytes >= TileGroupMinWeightBytes)
        {
            macros["GEMM_GROUP"] = DiagnosticSwitches.GemmTileGroup.ToString(CultureInfo.InvariantCulture);
        }
    }

    /// <summary>
    /// The gemm_cm2 variants (no split-K) for activations with macros <paramref name="m"/>, each also gated by
    /// <paramref name="when"/>: the skinny tiles, then the 128-token tile.
    /// </summary>
    private List<KernelVariant> Gemm2Variants(MatMulPlan p, Dictionary<string, string> m, Func<Bindings, bool> when,
        Func<Dictionary<string, string>, CompiledKernel>? compile = null)
    {
        compile ??= macros => Lib("matmul.slang", "gemm_cm2", macros);
        List<KernelVariant> variants = [];
        // The 8x8-fragment form ends at 64-token tiles (Frag8SplitTileRows), the others at 128.
        int widest = p.Frag8 ? Frag8SplitTileRows : Gemm2TileRows;
        int[] smaller = [.. new[] { 32, 48, 64 }.Where(rows => rows < widest)];
        // #1742: only the tiles (and whole / part-filled forms) of the row counts a batch can have without a K split; null: all of them.
        long[]? single = EnumerableRowCounts(p, 1, p.X.Shape[0] * p.RowsPerLead)?.Where(rows => p.SplitRows(rows) == 1).ToArray();
        foreach (int tileRows in smaller)
        {
            if (single is not null && !single.Any(rows => Gemm2TileRowsFor(p, rows) == tileRows))
            {
                continue;
            }

            variants.Add(new KernelVariant(b => when(b) && p.Split(b) == 1 && Gemm2TileRowsFor(p, p.RowCount(b)) == tileRows,
                compile(Gemm2Macros(m, tileRows, deepK: InvariantDeepK(p, tileRows, 1))), b => Gemm2Grid(p, b)));
        }

        long[]? widestRows = single?.Where(rows => !smaller.Contains(Gemm2TileRowsFor(p, rows))).ToArray();
        if (widestRows is { Length: 0 })
        {
            return variants;
        }

        variants.AddRange(Gemm2TileVariants(b => when(b) && p.Split(b) == 1, Gemm2Macros(m, widest), widest, p.RowCount, compile,
            b => Gemm2Grid(p, b), widestRows is null ? null : widestRows.All(rows => rows % widest != 0) ? true : widestRows.All(rows => rows % widest == 0) ? false : null));
        return variants;
    }

    /// <summary>
    /// The gemm_cm2 launch variants of a <paramref name="tileRows"/>-token tile with macros <paramref name="macros"/> serving the batches
    /// of <paramref name="when"/>: batches of whole token tiles take the plain kernel, those whose last 128-row tile is part-filled the
    /// one that skips its fragments and activation rows past the batch (<c>GEMM_SKIP</c>, #791; outputs bit-identical) where the form
    /// has it (<see cref="Gemm2SkipTile"/>). <paramref name="part"/>: only the variant for part-filled (true) or whole (false) tiles,
    /// for a K split only one kind takes; both when null.
    /// </summary>
    private IEnumerable<KernelVariant> Gemm2TileVariants(Func<Bindings, bool> when, Dictionary<string, string> macros, int tileRows,
        Func<Bindings, long> rows, Func<Dictionary<string, string>, CompiledKernel> compile, Func<Bindings, Grid> grid, bool? part = null)
    {
        if (!Gemm2SkipTile(tileRows, macros))
        {
            return [new KernelVariant(when, compile(macros), grid)];
        }

        var variants = new List<KernelVariant>();
        if (part != true)
        {
            variants.Add(new KernelVariant(b => when(b) && rows(b) % tileRows == 0, compile(macros), grid));
        }

        if (part != false)
        {
            variants.Add(new KernelVariant(b => when(b) && rows(b) % tileRows != 0, compile(new Dictionary<string, string>(macros) { ["GEMM_SKIP"] = "1" }), grid));
        }

        return variants;
    }

    /// <summary>
    /// True when a batch of <paramref name="rows"/> ends in a 128-row gemm_cm2 tile (<paramref name="tileRows"/>) holding at most
    /// <see cref="PartTileMaxRows"/> rows after at most <see cref="PartTileMaxWholeTiles"/> whole ones: its K split is chosen with
    /// <see cref="PartTileWaveFactor"/>.
    /// </summary>
    private static bool Gemm2PartTile(long rows, int tileRows)
        => tileRows == Gemm2TileRows && rows > tileRows && rows % tileRows != 0 && rows % tileRows <= PartTileMaxRows
           && rows / tileRows <= PartTileMaxWholeTiles;

    /// <summary>
    /// Most whole 128-row tiles before a part-filled one for <see cref="PartTileWaveFactor"/> (<c>SHARPLIGHT_PART_TILE_MAX_WHOLE</c>, default 2):
    /// the factor was tuned on one whole tile and a part-filled one (144-224 rows, #791). With many token tiles the part-filled one is a small
    /// share of the grid, and the factor made every product of a fixed-batch encoder split K: ViT-B/16 fp16 at 1,576 rows (12 whole tiles and
    /// 40 rows) took 91 + 35 µs (split + reduction) for [768 → 3072] against 99 µs unsplit on Vulkan, RTX 4090 (#1691).
    /// </summary>
    private static long PartTileMaxWholeTiles => DiagnosticSwitches.PartTileMaxWholeTiles ?? 2;

    /// <summary>
    /// Most rows of a part-filled last tile that take the deeper K split (<see cref="PartTileWaveFactor"/>). Fuller tiles skip too few
    /// fragments for the split's larger reduction: at 240 rows (112) prefill lost 0.6 / 1.2 % with it (Qwen3-8B / Mistral-7B, RTX 5090).
    /// </summary>
    private const int PartTileMaxRows = 96;

    /// <summary>
    /// Factor on the concurrent tiles (<see cref="GemmWaveTiles"/>) with which <see cref="ChooseSplit"/> picks the K split of a batch ending
    /// in a part-filled tile that skips its rows past the batch (<see cref="Gemm2TileVariants"/>). Its workgroups cost less than
    /// the whole tiles' but nearly as long, since a K step waits for its weight loads and decode more than for its MMAs; the deeper split
    /// gives the whole tiles' workgroups fewer steps each and lets the cheap ones fill in. RTX 5090 (170 SMs), Qwen3-8B Q4_K_M's Q6_K
    /// [12288 → 4096] at 144 / 160 / 192 / 208 / 224 rows: 178 / 177 / 182 / 178 / 181 µs before, 166 / 172 / 170 / 167 / 172 skipping
    /// with the split of 4, 144 / 144 / 148 / 158 / 163 with 16 (this factor), 154-182 with 32 (benchmarks/791.md). Only for last tiles of
    /// at most <see cref="PartTileMaxRows"/> rows (<see cref="Gemm2PartTile"/>).
    /// </summary>
    private const long PartTileWaveFactor = 4;

    /// <summary>
    /// True when gemm_cm2's <paramref name="tileRows"/>-token tile with <paramref name="macros"/> has the part-filled tile form (<c>GEMM_SKIP</c>,
    /// matmul.slang): the 128-row tile of the single-product f16 GEMM, not the split-f16, block-split, 8x8-fragment, expert-grouped or dual
    /// forms, on CUDA C++ compiles (where #791 measured it); <c>SHARPLIGHT_GEMM_SKIP=0</c> disables it there.
    /// </summary>
    /// <remarks>
    /// Not on SPIR-V (#1761): on NVIDIA Vulkan (RTX 4090, driver 610) the skip kernel's per-warp instantiations and the deeper part-tile split
    /// (<see cref="PartTileWaveFactor"/>) made batches with a part-filled 128-row tile cost more than the next whole tile: Qwen3.8-27B Q4_K_M,
    /// 4 decode rows plus a prompt chunk, GPU ms per step with the skip → without: +64 rows 94.8 → 71.7, +128 171 → 118, +1,024 560 → 429;
    /// Qwen3-8B Q4_K_M +128 53.2 → 30.4, a 144-row prompt 52.3 → 28.3; Q8_0 -2 to -5 %; whole tiles (2,048 rows) unchanged
    /// (docs/benchmarks/1761.md).
    /// </remarks>
    private bool Gemm2SkipTile(int tileRows, Dictionary<string, string> macros)
        => DiagnosticSwitches.Gemm2SkipPartTiles && _compiler.CompilesCuda(_opt.Target) && tileRows == Gemm2TileRows && !macros.ContainsKey("MOE") && !macros.ContainsKey("DUAL")
           && !macros.ContainsKey("X_BLOCKS") && !macros.ContainsKey("GEMM_FRAG8") && macros.GetValueOrDefault("GEMM_SPLIT") != "1"
           && !macros.ContainsKey("GEMM_SKIP");

    /// <summary>
    /// Lowers weight matmul <paramref name="n"/>. With <paramref name="epilogue"/> (an elementwise group consuming the product), the
    /// split-f16 GEMM and the int-dot matvec apply the group in their store; the other launches write the product and the group runs
    /// as its own launch for the row counts they serve.
    /// With <paramref name="residualNorm"/> (#1149, <see cref="LowerResidualMatMul"/>; the epilogue is the residual Add of a fused row norm)
    /// the matmul takes the epilogue only where a hand-written prompt GEMM adds the residual in its store, and no separate epilogue runs:
    /// it returns the batches whose launches did not apply it (the caller's fused Add + norm reads the product there), or null when no
    /// launch applies it (the matmul then ran without the epilogue).
    /// </summary>
    private Func<Bindings, bool>? LowerMatMul(Node n, MatMulEpilogue? epilogue = null, bool residualNorm = false)
    {
        var x = Ref(n.Inputs[0]);
        var w = Ref(n.Inputs[1]);
        if (w.Shape[1] % 8 != 0 && !w.Type.IsQuantized)
        {
            // Weight kernels walk K in groups of 8; odd K goes through the general strided matmul (x · Wᵀ).
            LowerBmm(n, Ref(n.Inputs[0]), w, ta: false, tb: true, alpha: 1f);
            if (epilogue is not null && !residualNorm)
            {
                LowerElementwise(epilogue.Group, [epilogue.Output]);
            }

            return null;
        }

        var plan = PlanMatMul(n, x, w, batchInvariant: BatchInvariantMatMul(n));
        bool invariant = plan.BatchInvariant;
        EmitWeightPrefetch(n, plan);
        var outer = _launchCondition;
        bool mmq = !invariant && QuantizedActivationsAllowed(n) && (UseMmq(plan.W.Type, plan.N, plan.K) || IntegerProductMmq(n, plan));
        bool fp8Gemm = !invariant && !mmq && UseFp8Gemm(plan.W.Buffer.Weight, plan.W.Type, plan.K);
        bool fp4Gemm = !invariant && !mmq && !fp8Gemm && UseNativeFp4Gemm(plan);
        // #1149: the hand-written f16 or FP8 GEMM (#1554: the FP4 GEMM) that adds the residual rows in its store; without one the matmul runs as before.
        bool residualF16 = residualNorm && epilogue is not null && !invariant && !mmq && !fp8Gemm && !fp4Gemm && UseResidualF16Gemm(plan, epilogue);
        bool residualFp8 = residualNorm && epilogue is not null && fp8Gemm && UseResidualFp8Gemm(plan, epilogue);
        bool residualFp4 = residualNorm && epilogue is not null && fp4Gemm && UseResidualFp4Gemm(plan, epilogue);
        // #2318: Metal's gemm_sg on tensor operations adds it in its unsplit store (MM_EPI). #2701: also over weights with an int-dot
        // matvec (K-quants, Q8_0), whose few rows keep the norm's add: the store's launch runs outside the matvec's rows.
        bool residualSmall = residualNorm && epilogue is not null && !invariant && !mmq && !fp8Gemm && !fp4Gemm && !residualF16
                             && UseResidualSmallGemm(plan, epilogue);
        if (residualNorm && !residualF16 && !residualFp8 && !residualFp4 && !residualSmall)
        {
            epilogue = null;
        }

        // The epilogue the other launches apply (bias, activation, residual of an f32-weight group); none with residualNorm: there only the
        // prompt GEMMs above add the residual (at decode sizes the residual read costs the GEMM more than the norm saves, #1149).
        var generic = residualNorm ? null : epilogue;
        // A group with more tensors than the other stores take (#1710: DINOv2's scale, bias, layer-scale gamma and residual) goes only
        // into the int8 MMA GEMM's store; every other launch writes the product and the group runs as its own launch.
        var mmqEpilogue = generic;
        if (generic is not null && MatMulEpilogueTensorCount(n, generic) > MaxMatMulEpilogueArgs)
        {
            generic = null;
        }

        // The split-f16 GEMM applies the epilogue in its store; the f16 tensor-core path in its split-K reduction (the bias / residual of
        // projections at 9-256 rows, whose grids split K), the group's own launch covering the other row counts.
        // Epilogues over int-dot weights (folded for the int-dot matvec's store) run as their own launch on the other paths; f16 / bf16
        // weights keep theirs in the split-K reduction (the biases of gpt-oss's projections).
        bool intDot = !invariant && UseIntDotMatvec(n, plan.W.Type, plan.K);
        bool gemmEpilogue = n.Inputs[1].Type == DataType.F32 || !intDot;
        bool reduceEpilogue = generic is not null && gemmEpilogue && !plan.SplitHalf && plan.Coop && !plan.WorkgroupMatrix && DiagnosticSwitches.Gemm2
                              && DiagnosticSwitches.GemmHalfActivations && DiagnosticSwitches.SplitKReduceEpilogue;
        // #1757: Metal's f16 / bf16 weight GEMM (gemm_sg on tensor operations) in its unsplit store and its split-K reduction.
        bool smallEpilogue = generic is not null && gemmEpilogue && !invariant && plan.SmallMatrix && !plan.SplitHalf && !intDot;
        var epilogueCode = generic is not null && gemmEpilogue && (plan.SplitHalf || reduceEpilogue || smallEpilogue) ? MatMulEpilogueSource(n, generic) : null;
        if (smallEpilogue && !SmallMatrixEpilogue(plan, epilogueCode))
        {
            epilogueCode = null;
        }

        if (residualSmall)
        {
            epilogueCode = MatMulEpilogueSource(n, epilogue!);
            if (!SmallMatrixEpilogue(plan, epilogueCode))
            {
                epilogueCode = null;
                epilogue = null;
            }
        }

        // #1797: a fused Q / K / V projection read only by bidirectional attention also writes attention's f16 K / V rows from that store.
        var smallKv = smallEpilogue && epilogueCode is not null ? SmallMatrixKvHalfCopy(plan, epilogueCode) : null;
        // #2426: a value projection read only by its cache write stores the f16 cache rows itself (the store form with the identity epilogue).
        var cacheStore = epilogue is null && epilogueCode is null && !residualNorm && !invariant && plan.SmallMatrix && !plan.SplitHalf
            ? SmallMatrixCacheStore(plan) : null;
        epilogueCode = cacheStore?.Identity ?? epilogueCode;

        Func<Bindings, bool> intDotEpilogue = _ => false;
        // Batches whose group a GEMM store applies (the residual GEMMs of #1149, the int8 MMA GEMM's store epilogue of #1692).
        Func<Bindings, bool> residualServed = _ => false;
        bool nativeBias = !invariant && !mmq && !fp8Gemm && !fp4Gemm && UseNativeBiasGemm(plan, generic);
        // #1691: any other folded group in the hand-written f16 GEMM's store (bias + GELU, bias + residual).
        // #1717: the row counts it serves, a predicate per binding (#1706's choice against gemm_cm2 + the group's launch per row count).
        var nativeEpilogueRows = !invariant && !mmq && !fp8Gemm && !fp4Gemm && !nativeBias ? NativeEpilogueRows(plan, generic) : null;
        bool nativeEpilogue = nativeEpilogueRows is not null;
        // The bindings the hand-written GEMM with the group in its store serves (set where it is emitted).
        Func<Bindings, bool> nativeEpilogueServed = _ => false;
        bool library = !invariant && !mmq && !fp8Gemm && !fp4Gemm && (UseLibraryGemm(plan, epilogue is not null && !residualF16) || nativeBias || nativeEpilogue);
        // Metal: rows 9-16 on the two-tile few-row MMA kernel (#907), the launches below (no skinny GEMM) from 17.
        long wideMmaRows = WideFewRowMmaRows(plan);
        bool skinny = !invariant && UseSkinnyGemm(plan) && wideMmaRows == MatvecMaxRows;
        long skinnyMin = intDot ? IntDotSkinnyMinRows(plan.W, plan.K, plan.N) : SkinnyMinRowsFor(plan.W.Type, plan.K, dual: false, generic is not null);
        bool skinnyHere = skinny && SkinnyMaxRowsFor(plan.N, plan.W) >= skinnyMin;
        // A split weight's product planned in its columns (#759) on a path not known to store through Y_STRIDE: computed densely and
        // copied into the columns below, as the concatenation would have.
        TensorRef? columns = null;
        if (_columnSlices.Contains(n.Output) && epilogue is null && !ColumnStoresHonoured(plan, mmq, fp8Gemm, fp4Gemm, library))
        {
            columns = plan.Y;
            if (_multiMatvecOf.TryGetValue(n, out var matvecGroup))
            {
                // The copy below follows this matmul's launches, so its rows must not come from the group's multi-output matvec,
                // emitted after the last member.
                matvecGroup.MatvecUsable = false;
                matvecGroup.IntDotUsable = false;
            }

            var dense = Temp(DataType.F32, columns.Shape, columns.Symbol);
            _refs[n.Output] = dense;
            plan = WithDenseOutput(plan, dense);
        }

        // #1742: the first row count of the GEMM emitted below for the larger batches, which leaves the smaller ones to the launches after
        // it. Launches for row counts no batch has are not emitted (nor compiled): a ViT's 197 tokens per image put every batch on the
        // int8 GEMM (from 33 rows) or the library GEMM.
        long belowFrom = mmq ? MmqMinRowsFor(plan.W.Type, plan.N, plan.K) : fp8Gemm ? Fp8GemmMinRows(plan.W.Type, plan.N, plan.K) : fp4Gemm ? NativeFp4MinRows
            : library && !nativeEpilogue ? (nativeBias ? NativeBiasGemmMinRows : LibraryGemmMinRows) : long.MaxValue;
        // One f16 copy of x for every f16 tensor-core launch of this matmul (skinny GEMM, gemm_cm2), emitted under the outer
        // condition so that the matmuls reading the same rows (Q/K/V, gate/up, ...) share it.
        var half = SharedHalfActivations(plan, intDot, skinny && !intDot, generic is not null, mmq ? MmqMinRowsFor(plan.W.Type, plan.N, plan.K) : fp8Gemm ? Fp8GemmMinRows(plan.W.Type, plan.N, plan.K) : fp4Gemm ? NativeFp4MinRows : null);
        if (intDot)
        {
            var outsideIntDot = OutsideIntDotRange(plan.X, plan.RowsPerLead, plan.W.Type, plan.K, plan.N);
            // No launch where no batch falls in the int-dot matvec's range (#1742).
            bool intDotRows = RowsReach(plan, IntDotFirstRow(plan.W.Type), IntDotMaxRows(plan.W.Type, plan.K, plan.N));
            if (intDotRows && generic is not null && plan.Y.IsDense && plan.RowsPerLead == 1)
            {
                // The group in the matvec's store: it writes the group's output for the int-dot rows.
                var code = MatMulEpilogueSource(n, generic, "mmvq.slang");
                EmitIntDotMatvec(MatMulLabel(plan) + code.Label, [n, .. generic.Group], n.Inputs[0], plan.X, plan.XStride, plan.RowsPerLead, [plan.W], code.Output,
                    plan.N, plan.K, macros => MatMulEpilogueKernel(code, "mmvq", macros, "mmvq_epi.slang"), code.Args);
                intDotEpilogue = b => !outsideIntDot(b);
            }
            else if (intDotRows)
            {
                EmitIntDotMatvec(MatMulLabel(plan), [n], n.Inputs[0], plan.X, plan.XStride, plan.RowsPerLead, [plan.W], plan.Y, plan.N, plan.K,
                    macros => Lib("mmvq.slang", "mmvq", macros), yStride: long.Parse(plan.Macros["Y_STRIDE"], CultureInfo.InvariantCulture), member: n);
            }

            _launchCondition = b => (outer?.Invoke(b) ?? true) && outsideIntDot(b);
        }

        if (mmq)
        {
            // Emitted under the outer condition only, so that matmuls reading the same rows share the q8 activations.
            var beforeMmq = _launchCondition;
            _launchCondition = outer;
            if (EmitMmq(plan, mmqEpilogue) is { } mmqServed)
            {
                residualServed = mmqServed;
            }

            long mmqMin = MmqMinRowsFor(plan.W.Type, plan.N, plan.K);
            _launchCondition = b => (beforeMmq?.Invoke(b) ?? true) && plan.RowCount(b) < mmqMin;
        }
        else if (fp8Gemm)
        {
            var beforeFp8 = _launchCondition;
            _launchCondition = outer;
            if (EmitFp8Gemm(plan, residualFp8 ? epilogue : null) is { } fp8Residual)
            {
                residualServed = fp8Residual;
            }

            _launchCondition = b => (beforeFp8?.Invoke(b) ?? true) && plan.RowCount(b) < Fp8GemmMinRows(plan.W.Type, plan.N, plan.K);
        }
        else if (fp4Gemm)
        {
            // Emitted under the outer condition only, so that matmuls reading the same rows (q / k / v) share the FP4 activations.
            var beforeFp4 = _launchCondition;
            _launchCondition = outer;
            if (EmitNativeFp4Gemm(plan, generic is not null, residualFp4 ? epilogue : null) is { } fp4Residual)
            {
                residualServed = fp4Residual;
            }

            _launchCondition = b => (beforeFp4?.Invoke(b) ?? true) && plan.RowCount(b) < NativeFp4MinRows;
        }
        else if (library)
        {
            var beforeLibrary = _launchCondition;
            _launchCondition = outer;
            if (nativeEpilogue)
            {
                nativeEpilogueServed = EmitNativeEpilogueGemm(plan, LibraryActivations(plan, half), generic!, MatMulLabel(plan), nativeEpilogueRows!);
                // The row counts it does not take (below its first, or where gemm_cm2 + the group's launch is estimated faster) run the
                // launches below, the group as their split-K reduction or its own launch (unapplied).
                var served = nativeEpilogueServed;
                _launchCondition = b => (beforeLibrary?.Invoke(b) ?? true) && !served(b);
            }
            else
            {
                EmitLibraryGemm(plan, half, nativeBias ? epilogue : null, residualF16 ? epilogue : null);
                long libraryMin = nativeBias ? NativeBiasGemmMinRows : LibraryGemmMinRows;
                if (residualF16)
                {
                    residualServed = b => plan.RowCount(b) >= libraryMin;
                }

                _launchCondition = b => (beforeLibrary?.Invoke(b) ?? true) && plan.RowCount(b) < libraryMin;
            }
        }

        // A fused epilogue runs as the group's own launch for these rows (LowerSeparateEpilogue below).
        EmitWideFewRowMma(plan, belowFrom);

        Func<Bindings, bool> skinnyEpilogue = _ => false;
        skinnyHere = skinnyHere && RowsReach(plan, skinnyMin, Math.Min(SkinnyMaxRowsFor(plan.N, plan.W), belowFrom - 1));
        // #1917: the row counts the launches above serve (the skinny or hand-written K-quant GEMM, Metal's two-tile few-row MMA) and those
        // from belowFrom on: the GEMMs below do not run there, so the f16 copy of the group's output their store or split-K reduction
        // writes is not written at them either.
        bool skinnyRows = skinnyHere;
        Func<long, bool> elsewhere = rows => rows >= belowFrom || (rows > MatvecMaxRows && rows <= wideMmaRows)
                                             || (skinnyRows && InSkinnyRange(rows, plan.N, plan.W, skinnyMin));
        if (skinnyHere && intDot && EmitNativeKQuantSkinnyGemm(plan, half, skinnyMin) is not null)
        {
            // K-quant rows past the int-dot matvec's 4 on the hand-written K-quant decode GEMM instead of the skinny GEMM (#599); the rows
            // above the skinny range keep the launches below.
            var beforeKQuant = _launchCondition;
            _launchCondition = b => (beforeKQuant?.Invoke(b) ?? true) && !InSkinnyRange(plan.RowCount(b), plan.N, plan.W, skinnyMin);
            skinnyHere = false;
        }

        if (skinnyHere)
        {
            // Up to 16 rows (above the int-dot range for formats with one): weights read once by the skinny GEMM; the launches below
            // keep single rows (matvec) and larger batches (gemm_cm2). The epilogue (a projection's bias, a residual add) goes into
            // its store where the product is dense rows of N.
            var beforeSkinny = _launchCondition;
            // #2102: over int-dot weights too (their group folded for the matvec's or the int8 GEMM's store, e.g. Gemma's logit soft cap
            // after a Q8_0 LM head), whose skinny rows ran the group as its own launch over the [rows, vocab] logits.
            var skinnyCode = generic is not null && (gemmEpilogue || DiagnosticSwitches.SkinnyIntDotEpilogue) && !plan.SplitHalf && plan.RowsPerLead == 1 && plan.Y.IsDense
                             && plan.Macros["Y_STRIDE"] == plan.N.ToString(CultureInfo.InvariantCulture) && DiagnosticSwitches.SkinnyEpilogue
                ? epilogueCode ?? MatMulEpilogueSource(n, generic)
                : null;
            EmitSkinnyGemm(skinnyMin, MatMulLabel(plan), [n], n.Inputs[0], plan.X, plan.XStride, plan.RowsPerLead, [plan.W], plan.Y, plan.N, plan.K, plan.Macros,
                macros => Lib("matmul.slang", "gemm_sk", macros), half, skinnyCode);
            if (skinnyCode is not null)
            {
                skinnyEpilogue = b => (beforeSkinny?.Invoke(b) ?? true) && InSkinnyRange(plan.RowCount(b), plan.N, plan.W, skinnyMin);
            }

            _launchCondition = b => (beforeSkinny?.Invoke(b) ?? true) && !InSkinnyRange(plan.RowCount(b), plan.N, plan.W, skinnyMin);
        }

        // A lone bias add over int-dot weights (its own launch on the GEMM paths): the multi-output GEMM of the q / k / v group adds it
        // in its store for the batches it serves, as for f16 weights.
        var multiBias = generic is not null && epilogueCode is null && !gemmEpilogue && !DiagnosticSwitches.NoIntDotMultiBias
                        && _multiGemmOf.ContainsKey(n) && generic.Group is [{ Op.Name: "Add" }]
            ? MatMulEpilogueSource(n, generic)
            : null;
        if (EpilogueBias(multiBias) is null)
        {
            multiBias = null;
        }

        if (residualSmall && epilogue is not null && outer is null && !skinnyHere && !library && belowFrom == long.MaxValue)
        {
            // #2427: the store may read / write the residual as bf16 planes from the rows every step of which it serves.
            long intDotRows = intDot ? IntDotMaxRows(plan.W.Type, plan.K, plan.N) : 0;
            _smallResidualStores[n] = (epilogue, Math.Max(Math.Max(MatvecMaxRows, wideMmaRows), intDotRows) + 1);
        }

        var reduced = RowsReach(plan, 1, belowFrom - 1) ? EmitMatMulLaunches(plan, half, epilogueCode, multiBias, elsewhere) : null;
        _smallResidualStores.Remove(n);
        _launchCondition = outer;
        if (cacheStore is { } stored)
        {
            _smallMatrixKvCopies.Remove(n);
            _cacheStores[stored.Write].Served = reduced ?? (_ => false);
        }

        if (columns is not null)
        {
            var dense = plan.Y;
            _refs[n.Output] = columns;
            EmitCopy(dense, columns, $"matmul {n.Output.Name} →columns", [n]);
        }

        Func<Bindings, bool>? unapplied = null;
        if (epilogue is not null && epilogueCode is null)
        {
            unapplied = b => (outer?.Invoke(b) ?? true) && !(nativeBias && plan.RowCount(b) >= NativeBiasGemmMinRows) && !intDotEpilogue(b)
                && !nativeEpilogueServed(b) && !skinnyEpilogue(b) && !residualServed(b);
        }
        else if (epilogue is not null && plan.SplitHalf && wideMmaRows > MatvecMaxRows)
        {
            // The two-tile few-row rows of the split-f16 form on tensor operations: the group's own launch (the GEMM applies it above them).
            unapplied = b => (outer?.Invoke(b) ?? true) && plan.RowCount(b) > MatvecMaxRows && plan.RowCount(b) <= wideMmaRows;
        }
        else if (epilogue is not null && !plan.SplitHalf)
        {
            // Row counts whose split-K reduction did not apply the group (no K split, or another launch served them: e.g. the fp8
            // GEMM, whose multi-output form writes the products without the bias), nor the hand-written GEMM's bias store.
            unapplied = b => (outer?.Invoke(b) ?? true) && !(reduced?.Invoke(b) ?? false)
                && !(nativeBias && plan.RowCount(b) >= NativeBiasGemmMinRows) && !nativeEpilogueServed(b)
                && !intDotEpilogue(b) && !skinnyEpilogue(b) && !residualServed(b);
        }

        if (residualNorm)
        {
            return epilogue is null ? null : unapplied ?? (_ => false);
        }

        if (unapplied is not null)
        {
            LowerSeparateEpilogue(n, epilogue!, unapplied);
        }

        if (smallKv is not null)
        {
            // The row counts whose gemm_sg store / split-K reduction did not write the K / V copy (#1797) convert their f32 rows after the group.
            EmitKvHalfConversion(smallKv, [n, .. epilogueCode!.Group], b => !(reduced?.Invoke(b) ?? false));
        }

        return null;
    }

    /// <summary>
    /// Metal's two-tile <c>matvec_mma</c> launch on f32 x for rows <see cref="MatvecMaxRows"/> + 1 to <see cref="WideFewRowMmaRows"/> of
    /// <paramref name="plan"/> (#907), below <paramref name="belowFrom"/>, and the launch condition narrowed to the other row counts for the
    /// launches that follow (<see cref="EmitMatMulLaunches"/>). Every caller of <see cref="EmitMatMulLaunches"/> on a plan with such rows
    /// emits it first: the GEMMs' f16 copy of x starts above these rows (#1893), so a GEMM run on them reads unwritten copy rows (#1897:
    /// the Conv1d im2col matmul's 12-row step). Does nothing where the plan has no such rows.
    /// </summary>
    private void EmitWideFewRowMma(MatMulPlan plan, long belowFrom = long.MaxValue)
    {
        long wideMmaRows = WideFewRowMmaRows(plan);
        if (wideMmaRows <= MatvecMaxRows || !RowsReach(plan, MatvecMaxRows + 1, Math.Min(wideMmaRows, belowFrom - 1)))
        {
            return;
        }

        Emit(MatMulLabel(plan) + " mma", [plan.Node],
            [FewRowMma((entry, macros) => Lib("matmul.slang", entry, macros), plan.SplitHalf ? WithoutSplit(plan.Macros) : plan.Macros, plan.N, plan.K, plan.RowCount, dual: false, plan.W.Type, xTiles: 2)],
            [Pointer(plan.X), Pointer(plan.W), Pointer(plan.Y), TokenArg(plan.X, plan.RowsPerLead)],
            [plan.X, plan.W], [plan.Y]);
        var beforeMma = _launchCondition;
        _launchCondition = b => (beforeMma?.Invoke(b) ?? true) && (plan.RowCount(b) <= MatvecMaxRows || plan.RowCount(b) > wideMmaRows);
    }

    /// <summary>
    /// The shared f16 copy of a matmul's activations for the row counts its f16 tensor-core launches serve: from the skinny GEMM's
    /// first row count (<see cref="SkinnyMinRowsFor"/>), else above the int-dot or matvec range, up to the first row count of the int8 / fp8 GEMM
    /// (<paramref name="quantizedGemmMinRows"/>) when one serves larger batches. Null when no tensor-core launch reads f16 activations.
    /// When the skinny GEMM converts f32 rows itself (<c>SHARPLIGHT_SKINNY_X16=0</c>), the copy starts above the rows it serves at
    /// this matmul's width (<see cref="SkinnyMaxRowsFor"/>), where gemm_cm2 takes over.
    /// </summary>
    private TensorRef? SharedHalfActivations(MatMulPlan p, bool intDot, bool skinny, bool epilogue, long? quantizedGemmMinRows)
    {
        if (!p.Coop || p.SplitHalf || !DiagnosticSwitches.Gemm2 || !DiagnosticSwitches.GemmHalfActivations)
        {
            return null;
        }

        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        // Above the two-tile few-row MMA rows where Metal serves 9-16 rows there (#907; no skinny GEMM then).
        long matvecTop = WideFewRowMmaRows(p);
        long FirstRow() => p.BatchInvariant ? 1 : intDot ? (UseSkinnyGemm(p) && matvecTop == MatvecMaxRows ? IntDotSkinnyMinRows(p.W, p.K, p.N) : Math.Max(matvecTop, IntDotMaxRows(p.W.Type, p.K, p.N)) + 1)
            : skinny ? Math.Min(Math.Max(SkinnyMinRowsFor(p.W.Type, p.K, dual: false, epilogue), SkinnyHalfMinRows), Math.Max(MatvecMaxRows, SkinnyMaxRowsFor(p.N, p.W)) + 1)
            : matvecTop + 1;
        long minRows = FirstRow();
        long maxRows = quantizedGemmMinRows is { } gemmMin ? Math.Min(rowsMax, gemmMin - 1) : rowsMax;
        // Nor where no batch has those rows (#1742: a ViT's 197 tokens per image, all on the int8 GEMM).
        if (minRows > maxRows || !RowsReach(p, minRows, maxRows))
        {
            return null;
        }

        // Shared with the readers that share it in a compile without row-invariant rows: row-invariant rows raise the first row of the
        // wide K-quant projections to that of narrow ones (GigaChat4's q / gate / kv_down at 9 rows instead of 5 and 9), whose shared
        // copy then formed a multi-output GEMM, so a speculative decoder's prompt chunks rounded differently from the session's (#485).
        return QuantizedActivations(MatMulLabel(p), [p.Node], p.Node.Inputs[0], p.X, p.XStride, p.RowsPerLead, p.K, minRows, maxRows, ActivationCode.F16,
            Plain(FirstRow));
    }

    /// <summary>
    /// The f32-activation launches of a planned matmul: matvec variants, GEMM (optionally on the f16 activations
    /// <paramref name="half"/>), split-K. Returns the condition under which the split-K reduction or the unsplit f16-activation GEMM's
    /// store applies <paramref name="epilogue"/> (#1707), or null when no launch applies it.
    /// </summary>
    /// <param name="plan">The planned matmul.</param>
    /// <param name="half">The shared f16 copy of the activations, if any.</param>
    /// <param name="epilogue">The epilogue the split-K reduction applies, if any.</param>
    /// <param name="multiBias">A bias epilogue the launches here do not apply, which a multi-output group's GEMM adds in its store.</param>
    /// <param name="elsewhere">The row counts other launches serve (the launch condition leaves them out), or null.</param>
    private Func<Bindings, bool>? EmitMatMulLaunches(MatMulPlan plan, TensorRef? half = null, MatMulEpilogueCode? epilogue = null,
        MatMulEpilogueCode? multiBias = null, Func<long, bool>? elsewhere = null)
    {
        var activations = plan.X;
        Func<Bindings, bool>? unsplitEpilogue = null;
        BlockSplitStore? blockStore = null;
        KvHalfCopy? kvStore = null;
        ReduceHalfStore? reduceHalf = null;
        if (plan.Coop && !plan.SplitHalf && DiagnosticSwitches.Gemm2 && DiagnosticSwitches.GemmHalfActivations)
        {
            // Tensor-core GEMMs (more than 8 rows) read an f16 copy of x made by a small conversion kernel: half the
            // bytes per tile load (x is re-read by every column tile). Matvecs keep reading f32 x. Separate launches,
            // since a launch's variants share one argument list; the ones not applicable to a binding are skipped.
            if (!RowsReach(plan, plan.GemmMinRows, long.MaxValue))
            {
                // Every batch on the matvecs (#1742: a classifier head over one row per image, at most 8 images).
                EmitMatvecLaunch(plan);
                return null;
            }

            // #1960: the unsplit decode batches of products without an epilogue whose tiles the decode form leaves to gemm_cm2 (K too short
            // to split) on the K-split decode form, which also undoes the ranged copy's row scales (no f16_range_unscale launch).
            var unsplitPlan = plan;
            Func<long, bool>? slicedRows = epilogue is null && NativeF16DecodeSlicesFor(plan, halfMacros: false) > 0 && DenseRowsOf(plan.Y, plan.N)
                                           && plan.Y.ByteOffset % 8 == 0
                ? rows => NativeF16SliceRows(unsplitPlan, rows) && unsplitPlan.SplitRows(rows) == 1
                : null;
            (var halfActivations, var halfMacros, unsplitEpilogue, reduceHalf) = EmitHalfActivationMatMul(plan, half, epilogue, elsewhere, slicedRows);
            activations = halfActivations;
            NoteMultiGemmDensePart(plan, halfActivations, halfMacros, epilogue, multiBias);
            plan = new MatMulPlan
            {
                Node = plan.Node,
                X = plan.X,
                W = plan.W,
                Y = plan.Y,
                N = plan.N,
                K = plan.K,
                XStride = plan.XStride,
                RowsPerLead = plan.RowsPerLead,
                Macros = halfMacros,
                Coop = plan.Coop,
                WorkgroupMatrix = plan.WorkgroupMatrix,
                GemmOnly = plan.GemmOnly,
                BatchInvariant = plan.BatchInvariant,
                SliceMinRows = plan.SliceMinRows,
                SliceWideMinRows = plan.SliceWideMinRows,
                SliceForcedTileRows = plan.SliceForcedTileRows,
                SplitRows = plan.SplitRows,
            };
            var slicedPlan = plan;
            var outsideDense = OutsideMultiGemmDense(plan.Node);
            if (slicedRows is not null
                && EmitNativeF16SlicedDecode(plan, halfActivations, null, null, b => slicedRows(slicedPlan.RowCount(b)) && outsideDense(b)) is null)
            {
                throw new InvalidOperationException($"{MatMulLabel(plan)}: the K-split decode form planned for its unsplit batches does not apply.");
            }
        }
        else if (plan.SplitHalf)
        {
            activations = EmitSplitHalfMatMul(plan, epilogue, out blockStore, out kvStore);
        }
        else if (plan.SmallMatrix)
        {
            (activations, plan, unsplitEpilogue) = EmitSmallMatrixMatMul(plan, epilogue);
        }
        else
        {
            EmitDirectMatMul(plan);
        }

        var reduced = EmitSplitKMatMul(plan, activations, epilogue, multiBias, blockStore, kvStore, reduceHalf);
        if (unsplitEpilogue is null)
        {
            return reduced;
        }

        return b => unsplitEpilogue(b) || (reduced?.Invoke(b) ?? false);
    }

    /// <summary>
    /// Emits the f32 matvec launch, the split of x into row-scaled f16 hi / lo parts (shared by the matmuls reading the same
    /// rows) and the split-f16 GEMM. Returns the split activations and, in <paramref name="blockStore"/>, the block-split rows of the
    /// output the GEMM's store writes (<see cref="ProducerBlockSplitCopy"/>; the split-K reduction writes them too) and, in
    /// <paramref name="kvStore"/>, the f16 K / V rows it writes for attention instead (<see cref="ProducerKvHalfCopy"/>, #1705).
    /// </summary>
    private TensorRef EmitSplitHalfMatMul(MatMulPlan p, MatMulEpilogueCode? epilogue, out BlockSplitStore? blockStore, out KvHalfCopy? kvStore)
    {
        var y = epilogue?.Output ?? p.Y;
        kvStore = ProducerKvHalfCopy(p, epilogue?.OutputValue ?? p.Node.Output, y);
        if (MinRows(p.X) * p.RowsPerLead <= MatvecMaxRows)
        {
            var matvecs = MatvecVariants((entry, macros) => Lib("matmul.slang", entry, macros), WithoutSplit(p.Macros), p.N, p.K, p.RowCount, p.W.Type);
            Emit(MatMulLabel(p), [p.Node],
                p.SplitActivationsOnly ? MemberMatvecVariants(p, WithoutSplit(p.Macros), matvecs) : [.. matvecs],
                [Pointer(p.X), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
                [p.X, p.W], [p.Y]);
            if (epilogue is not null)
            {
                // The matvec rows (up to MatvecMaxRows) apply the group in its own launch.
                var outer = _launchCondition;
                _launchCondition = b => (outer?.Invoke(b) ?? true) && p.RowCount(b) <= MatvecMaxRows;
                LowerElementwise(epilogue.Group, [epilogue.OutputValue]);
                _launchCondition = outer;
            }

            if (kvStore is not null)
            {
                // The matvec rows' K / V columns into the f16 copy attention reads (#1705).
                EmitKvHalfConversion(kvStore, [p.Node, .. epilogue?.Group ?? []], b => p.RowCount(b) <= MatvecMaxRows);
            }
        }

        // x written as block-split rows by its producing split-f16 GEMM (#429): read with per-block scales (also by the split-K partials).
        bool fast = p.Macros.ContainsKey("SPLIT_PARTS");
        var code = fast ? ActivationCode.ScaledF16 : ActivationCode.SplitF16;
        if (ReadsBlockSplit(p))
        {
            code = BlockCodeOf(fast);
            p.Macros["X_BLOCKS"] = "1";
            if (fast && !DiagnosticSwitches.BlockScaledRowReference)
            {
                p.Macros["XB_ROW_REF"] = "0";
            }
        }

        // The GEMM's rows start above the matvecs and, on the tensor-operation form (#1318), above the two-tile matvec_mma, which reads
        // the f32 rows (#1384): a norm skipping its f32 rows must see this reader take the split rows only from there.
        var split = QuantizedActivations(MatMulLabel(p), [p.Node], p.Node.Inputs[0], p.X, p.XStride, p.RowsPerLead, p.K, WideFewRowMmaRows(p) + 1,
            p.X.Shape[0] * p.RowsPerLead, code);
        // Exclusive: block-split rows have split-f16 GEMM readers, the K / V copy attention readers only.
        blockStore = kvStore is null ? ProducerBlockSplitCopy(p, epilogue?.OutputValue ?? p.Node.Output, y) : null;
        var weights = p.WeightParts ?? p.W;
        KernelArg[] scaleArgs = p.WeightScales is { } weightScales ? [Pointer(weightScales)] : [];
        TensorRef[] scaleReads = p.WeightScales is { } scaleRead ? [scaleRead] : [];
        Func<Dictionary<string, string>, CompiledKernel>? compile = epilogue is null ? null : macros => MatMulEpilogueKernel(epilogue, "gemm_cm2", macros);
        Func<Bindings, bool> gemmRows = b => p.RowCount(b) > MatvecMaxRows;
        List<KernelVariant> variants;
        if (p.TensorOpsSplit)
        {
            if (blockStore is not null || p.Macros.ContainsKey("X_BLOCKS"))
            {
                throw new InvalidOperationException("the tensor-operation split-f16 gemm_sg has no block-split rows");
            }

            var tile = SmallMatrixTiles[0];
            variants = [new KernelVariant(b => gemmRows(b) && p.Split(b) == 1, TensorOpsSplitKernel(p, 1, epilogue), b => SmallMatrixGrid(p, b, 1, tile))];
        }
        else if (blockStore is { } store)
        {
            variants = [.. Gemm2Variants(p, store.With(p.Macros, 1), b => gemmRows(b) && !store.SplitOnly(), compile),
                        .. Gemm2Variants(p, store.With(p.Macros, 2), b => gemmRows(b) && store.SplitOnly(), compile)];
        }
        else if (kvStore is { } kv)
        {
            variants = [.. Gemm2Variants(p, kv.With(p.Macros, 1), b => gemmRows(b) && !kv.HalfOnly, compile),
                        .. Gemm2Variants(p, kv.With(p.Macros, 2), b => gemmRows(b) && kv.HalfOnly && !kv.QueriesHalfAt(b), compile)];
            if (kv.HasQueries)
            {
                // #1720: no f32 column at the steps where every query reader takes the copy too.
                variants = [.. variants, .. Gemm2Variants(p, kv.With(p.Macros, 2, queries: true), b => gemmRows(b) && kv.HalfOnly && kv.QueriesHalfAt(b), compile)];
            }
        }
        else
        {
            variants = Gemm2Variants(p, p.Macros, gemmRows, compile);
        }

        KernelArg[] storeArgs = blockStore is { } copyStore ? [Pointer(copyStore.Copy)] : kvStore is { } kvCopy ? [Pointer(kvCopy.Copy)] : [];
        TensorRef[] storeWrites = blockStore is { } copyWrite ? [copyWrite.Copy] : kvStore is { } kvWrite ? [kvWrite.Copy] : [];
        Emit(MatMulLabel(p) + (epilogue?.Label ?? "") + (blockStore is null ? "" : " →block-split") + (kvStore is null ? "" : " →f16 k/v"), [p.Node, .. epilogue?.Group ?? []],
            variants,
            [Pointer(split), Pointer(weights), Pointer(y), .. scaleArgs, .. MatMulEpilogueArgs(epilogue), .. storeArgs, TokenArg(p.X, p.RowsPerLead)],
            [split, weights, .. scaleReads, .. epilogue?.Args ?? []], [y, .. storeWrites]);
        return split;
    }

    /// <summary>
    /// The fewest rows <paramref name="r"/> can have: its fixed extent, a lone symbol at 1 (0 rows need no launch), 0 for other
    /// expressions. Matmuls whose rows always exceed the matvec range need no matvec launch (nor, for split f16, the f32 weights).
    /// </summary>
    private static long MinRows(TensorRef r)
        => r.Symbol is null ? r.Shape[0] : SymbolicExpression.Parse(r.Symbol).IsSymbol ? 1 : 0;

    /// <summary>The macros without GEMM_SPLIT (the f32 matvecs and the split-K reduction of a split-f16 matmul).</summary>
    private static Dictionary<string, string> WithoutSplit(Dictionary<string, string> m)
    {
        var copy = new Dictionary<string, string>(m);
        copy.Remove("GEMM_SPLIT");
        copy.Remove("SPLIT_PARTS");
        copy.Remove("SPLIT_W16");
        copy.Remove("W_F32");
        copy.Remove("X_BLOCKS");
        copy.Remove("XB_ROW_REF");
        copy.Remove("GEMM_FRAG8");
        copy.Remove("GEMM_TM");
        copy.Remove("SG_TM2_K");
        return copy;
    }

    /// <summary>
    /// True when f32 matrix products use one f16 product of row-scaled inputs (<see cref="MatrixPrecision.Fast"/>) instead of the
    /// split form's three; reduced precision, where allowed, takes precedence with its own kernels.
    /// </summary>
    private bool FastMatrixProducts => _opt.Compile.MatrixPrecision == MatrixPrecision.Fast && !HalfActivations;

    /// <summary>
    /// True when reduced precision with f16 activations (<see cref="HalfActivations"/>) runs f32-weight matmuls on the split-f16
    /// GEMM's single scaled product, the form of <see cref="FastMatrixProducts"/> (#905): on devices with f16 matrix products, where
    /// gemm_cm2 over f32 weights converted on load ran at a third of its speed (convnext-tiny b1 [384→1536] 28.7 vs 11.3 µs, RTX 4090)
    /// and lost its epilogue fusion. The products are those of fast precision; reduced precision allows at least that loss.
    /// Apple GPUs (<see cref="SplitHalfFrag8"/>, #1457) too: gemm_sg over f32 weights converted to f16 on load put weights far below
    /// f16's normal range into its subnormals (weights ~1e-7: relative error 0.315, against 2.8e-4 with the row-scaled hi parts); they
    /// take the single product on tensor operations (<see cref="SplitHalfTensorOps"/>, gemm_sg <c>SPLIT_PARTS</c> 1) or on 8x8
    /// fragments (fast precision's gemm_cm2 form). <c>SHARPLIGHT_GEMM_REDUCED_SCALED=0</c> off.
    /// </summary>
    private bool ReducedScaledProducts
        => HalfActivations && DiagnosticSwitches.GemmReducedScaled && (_opt.Has(DeviceFeatures.MatrixF16) || SplitHalfFrag8);

    /// <summary>
    /// True when the split-f16 GEMM of f32 weights takes one scaled f16 product (<c>SPLIT_PARTS</c> 1, the weights' hi parts only):
    /// <see cref="FastMatrixProducts"/> or <see cref="ReducedScaledProducts"/>.
    /// </summary>
    private bool ScaledMatrixProducts => FastMatrixProducts || ReducedScaledProducts;

    /// <summary>
    /// True when products on weights of <paramref name="type"/> (f16 / bf16) keep f32-accurate activations
    /// (<see cref="MatrixPrecision.Full"/>): they run the split-f16 GEMM on split activations or the f32 kernels, never a kernel reading a
    /// plain f16 copy of x. Reduced precision, where allowed, takes precedence.
    /// </summary>
    private bool FullPrecisionWeights(DataType type)
        => (type == DataType.F16 || type == DataType.BF16) && _opt.Compile.MatrixPrecision == MatrixPrecision.Full && !HalfActivations;

    /// <summary>
    /// True when matmul <paramref name="n"/> on weights of <paramref name="type"/> (f16 / bf16) keeps f32-accurate activations: under
    /// <see cref="MatrixPrecision.Full"/> (<see cref="FullPrecisionWeights"/>), or because the node is marked
    /// <see cref="StandardOps.F32ActivationsAttribute"/> and reduced precision is not allowed (<see cref="QuantizedActivationsAllowed"/>).
    /// Such products run the split-f16 GEMM on whole weights (SPLIT_W16) or the f32 kernels; only marked ones also take CUDA's library /
    /// native f16 GEMM from its row threshold, on a row-ranged f16 copy of x (by intent, see <see cref="UseLibraryGemm"/>).
    /// </summary>
    private bool F32AccurateHalfWeights(Node n, DataType type)
        => FullPrecisionWeights(type) || ((type == DataType.F16 || type == DataType.BF16) && !QuantizedActivationsAllowed(n));

    /// <summary>
    /// True when reduced precision lets f32 activations enter products as f16 (<see cref="CompileOptions.AllowReducedPrecision"/> with
    /// <see cref="ActivationPrecision.Half"/>). Under <see cref="ActivationPrecision.BFloat16"/> only the kernels with a bf16 form
    /// (conv_cl, conv_cm) compute in 16 bits; every other kernel keeps its strict form, which holds f32's range.
    /// </summary>
    private bool HalfActivations => _opt.Compile.AllowReducedPrecision && _opt.Compile.ActivationPrecision == ActivationPrecision.Half;

    /// <summary>
    /// The split f16 form of the constant f32 weights <paramref name="weight"/> ([N, K] or a conv's [O, CG, KH, KW], read as
    /// <paramref name="w"/>) for the split-f16 GEMM and conv (<see cref="SplitScaleTable"/>): the hi / lo parts and the per-row scales, both computed on the host when
    /// the weights are uploaded. Null when the weights are not a constant of the graph. With <paramref name="taps"/> above 1 (a conv's
    /// KH * KW), each row's values are reordered from [channel][tap] to [tap][channel] first (conv_cm's TAP_MAJOR reduction order).
    /// With <paramref name="onLoad"/> (gemm_cm2's <c>W_F32</c>, #1823) only the scales are derived: the GEMM splits the f32 weights
    /// <paramref name="w"/> (returned as the parts) while staging them, so the device holds no split copy beside the f32 weights.
    /// </summary>
    private (TensorRef Parts, TensorRef Scales)? SplitWeights(Value weight, TensorRef w, long taps = 1, bool onLoad = false)
    {
        if (w.Type != DataType.F32 || w.ByteOffset != 0 || w.Shape.Length < 2 || weight.Kind is not (ValueKind.Weight or ValueKind.Constant)
            || (onLoad && (taps != 1 || !w.IsDense)))
        {
            return null;
        }

        if (_splitWeights.TryGetValue((weight, taps, onLoad), out var cached))
        {
            return cached;
        }

        // Rows are the leading dimension (matmul [N, K], conv [O, CG, KH, KW]); the rest is one reduction row.
        long rows = w.Shape[0];
        long k = w.Shape.Skip(1).Aggregate(1L, (a, b) => a * b);
        if (onLoad)
        {
            // The scales are read row block by row block, so no weight is too large for this form.
            var onLoadScales = weight.Kind == ValueKind.Weight
                ? DerivedWeightCache.Get(weight.Weight!, ("split-scale", rows, k, taps), () => ScaleInfo(weight.Name, rows, () => SplitScaleTable.Scales(weight.Weight!.Source, rows, k)))
                : ScaleInfo(weight.Name, rows, () => SplitScaleTable.Scales(weight.ConstantData!, rows, k));
            var scaleRef = new TensorRef(NewBuffer(BufferKind.Weight, onLoadScales.Name, onLoadScales.ByteSize, w: onLoadScales), 0, DataType.F32, [rows], [1], null);
            _splitWeights[(weight, taps, onLoad)] = (w, scaleRef);
            return (w, scaleRef);
        }

        // The split is computed in host arrays (the f32 source and the hi / lo parts, 4 bytes per value each): weights past an array's
        // limit keep their f32 kernels, e.g. SD3.5 Large ControlNets' 19 f32 modulation projections merged into one 2.7 GB product (#840).
        if (rows * k * 4 > Array.MaxLength)
        {
            return null;
        }

        byte[] Original()
        {
            if (weight.Kind == ValueKind.Constant)
            {
                return weight.ConstantData!;
            }

            var bytes = new byte[rows * k * 4];
            weight.Weight!.Source.Read(0, bytes);
            return bytes;
        }

        byte[] Source() => taps > 1 ? TapMajor(Original(), rows, k / taps, taps) : Original();

        // Fast matrix precision (and reduced precision's matmuls): the hi parts only (one product per multiply-add).
        bool hiOnly = ScaledMatrixProducts;
        long halves = hiOnly ? 1 : 2;
        (WeightInfo Parts, WeightInfo Scales) Create()
            => (Transient(weight.Name + (hiOnly ? ":scaled-f16" : ":split-f16") + (taps > 1 ? ":tap-major" : ""), DataType.F16, new Shape(rows, halves * k), () => SplitScaleTable.Split(Source(), rows, k, hiOnly)),
                ScaleInfo(weight.Name, rows, () => SplitScaleTable.Scales(Source(), rows, k)));
        WeightInfo Transient(string name, DataType type, Shape shape, Func<byte[]> produce)
            => new() { Name = name, Type = type, Shape = shape, Source = new TransientWeightSource(type.ByteSize(shape.Elements()), produce, weight.Kind == ValueKind.Weight ? weight.Weight!.Source : null) };
        WeightInfo ScaleInfo(string name, long rows, Func<byte[]> produce) => Transient(name + ":split-scale", DataType.F32, new Shape(rows), produce);

        // Model weights: one derived pair per source tensor, so shared-weight registries upload it once for every compilation.
        var (partsInfo, scalesInfo) = weight.Kind == ValueKind.Weight
            ? (DerivedWeightCache.Get(weight.Weight!, ("split-f16", rows, k, hiOnly, taps), () => Create().Parts),
               DerivedWeightCache.Get(weight.Weight!, ("split-scale", rows, k, taps), () => Create().Scales))
            : Create();
        var parts = new TensorRef(NewBuffer(BufferKind.Weight, partsInfo.Name, partsInfo.ByteSize, w: partsInfo), 0, DataType.F16, [rows, halves * k], [halves * k, 1], null);
        var scales = new TensorRef(NewBuffer(BufferKind.Weight, scalesInfo.Name, scalesInfo.ByteSize, w: scalesInfo), 0, DataType.F32, [rows], [1], null);
        _splitWeights[(weight, taps, onLoad)] = (parts, scales);
        return (parts, scales);
    }

    /// <summary>f32 rows of [<paramref name="channels"/>][<paramref name="taps"/>] values reordered to [taps][channels].</summary>
    private static byte[] TapMajor(byte[] source, long rows, long channels, long taps)
    {
        var src = MemoryMarshal.Cast<byte, float>(source.AsSpan(0, checked((int)(rows * channels * taps * 4))));
        var bytes = new byte[src.Length * 4];
        var dst = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
        long k = channels * taps;
        for (long r = 0; r < rows; r++)
        {
            for (long c = 0; c < channels; c++)
            {
                for (long t = 0; t < taps; t++)
                {
                    dst[(int)(r * k + t * channels + c)] = src[(int)(r * k + c * taps + t)];
                }
            }
        }

        return bytes;
    }

    /// <summary>Resolves operands, kernel format macros and which GEMM family applies to a MatMul node.</summary>
    private MatMulPlan PlanMatMul(Node n, TensorRef x, TensorRef w, bool gemmOnly = false, bool batchInvariant = false)
    {
        long N = w.Shape[0];
        long K = w.Shape[1];
        x = PrepareMatMulInput(x, "matmul", out long xStride, out long rowsPerLead);
        if (rowsPerLead > 1 && DiagnosticSwitches.FlattenStaticMatMulRows && (x.Symbol is null || DiagnosticSwitches.FlattenSymbolicMatMulRows)
            && LibraryGemmAvailable && (w.Type == DataType.F16 || w.Type == DataType.BF16) && x.Shape[0] * rowsPerLead >= NativeBiasGemmMinRows)
        {
            // #1691: static leading axes (a fixed-batch encoder's [B, T, K]) as one [B·T, K] row axis, so the paths that read one row per
            // leading index (the hand-written f16 GEMM / the library, their bias / epilogue forms) serve them; the rows' addresses are the
            // same. Only for the 16-bit weights those take (f32 weights on the split-f16 GEMM lost 8 %, ViT-B/16 fp32) and from the rows where
            // the hand-written GEMM takes a product with a bias (NativeBiasGemmMinRows): ViT-B/16 fp16 at batch 1 (197 rows, RTX 4090) ran
            // its projections 1.5-1.8x slower there than on gemm_cm2's K splits.
            // #1717: a symbolic leading axis ([N, T, K] of a dynamic-batch encoder) too, as the symbolic row count T·N (its bound reaching
            // those rows): the launches select per binding (the hand-written GEMM from NativeBiasGemmMinRows rows, gemm_cm2 below).
            x = x with
            {
                Shape = [x.Shape[0] * rowsPerLead, K], Strides = [xStride, 1],
                Symbol = x.Symbol is null ? null : (SymbolicExpression.Parse(x.Symbol) * rowsPerLead).ToString(),
            };
            rowsPerLead = 1;
        }

        var y = Produce(n.Output);
        int format = WeightFormat(w.Type) ?? throw new NotSupportedException($"MatMul weight type {w.Type}");
        // A split weight's product in its columns of the concatenation stores rows of the concatenation's width (#759).
        var macros = AlignMatMulLoads(Macros(("WFMT", format), ("K", K), ("N", N), ("X_STRIDE", xStride), ("Y_STRIDE", OutputRowStride(n, y, N)),
            ("ROW_BYTES", w.Type.ByteSize(K) + "ull")), w.Type);

        long rowsBound = (x.Symbol is null ? x.Shape[0] : _opt.Compile.Bound(x.Symbol)) * rowsPerLead;
        bool coop = CoopUsable(n, w.Type, K);
        // f32 weights under reduced precision: the scaled single-product split form below where it applies (#905).
        bool reducedScaled = coop && w.Type == DataType.F32 && SplitHalfGemmUsable(n, w.Type, K);
        if (reducedScaled)
        {
            coop = false;
        }
        else if (coop && w.Type == DataType.F32 && SmallCoopGrid(N, K, rowsBound))
        {
            // f32 weights under reduced precision: a tensor-core grid that cannot fill the device (a few hundred rows, short K,
            // so no split either) is slower than the f32 SIMT GEMM, which tiles finer and splits K further.
            coop = false;
        }

        // f32 weights under strict precision: the split-f16 tensor-core GEMM when allowed (CompileOptions.SplitHalfMatMul), on
        // grids large enough for tensor cores to beat the f32 SIMT GEMM.
        (TensorRef Parts, TensorRef Scales)? splitWeights = null;
        bool splitActivations = false;
        // The single-product form of fast matrix precision beats the SIMT GEMM on small grids too (convnext-tiny b1 1.17 -> 0.97 ms,
        // bert-base b8 2.39 -> 2.27 ms of GPU time).
        bool tensorOpsSplit = !coop && SplitHalfTensorOps && SplitHalfGemmUsable(n, w.Type, K) && rowsBound > MatvecMaxRows;
        if (tensorOpsSplit || (!coop && SplitHalfGemmUsable(n, w.Type, K) && (ScaledMatrixProducts || !SmallCoopGrid(N, K, rowsBound, splitHalf: true, SplitHalfFrag8))))
        {
            splitActivations = F32AccurateHalfWeights(n, w.Type);
            // gemm_cm2's three-product form splits the f32 weights while staging them (#1823); the other forms read a host-split copy.
            splitWeights = splitActivations ? null : SplitWeights(n.Inputs[1], w, onLoad: SplitOnLoad(tensorOpsSplit));
        }

        bool splitHalf = splitActivations || splitWeights is not null;
        if (reducedScaled && !splitHalf)
        {
            // Weights the host cannot split (not a graph constant): gemm_cm2 on f32 weights as before.
            coop = !SmallCoopGrid(N, K, rowsBound);
        }

        if (splitHalf)
        {
            coop = true;
            macros["GEMM_SPLIT"] = "1";
            if (splitActivations)
            {
                macros["SPLIT_W16"] = "1";
            }
            else if (SplitOnLoad(tensorOpsSplit))
            {
                macros["W_F32"] = "1";
            }

            if (ScaledMatrixProducts)
            {
                macros["SPLIT_PARTS"] = "1";
            }

            if (tensorOpsSplit)
            {
                // Metal 4 tensor operations (#1318): gemm_sg's 128 x 64 tile, three matmul2d per K step (two on whole f16 / bf16
                // weights, SPLIT_W16, #999).
                macros["GEMM_TM"] = "2";
                macros["SG_TM2_K"] = SmallMatrixTm2Step(K).ToString(CultureInfo.InvariantCulture);
            }
            else if (SplitHalfFrag8)
            {
                macros["GEMM_FRAG8"] = "1";
            }
        }

        // #1747: the three-product form reading its producer's block-split rows (X_BLOCKS, ReadsBlockSplit) keeps 128-token tiles.
        bool wideSplitTiles = splitHalf && !ScaledMatrixProducts && _splitCopies.TryGetValue(RootOf(n.Inputs[0]), out var blockCopy)
                              && blockCopy.Code == ActivationCode.SplitF16Blocks;

        // Workgroup-scope matrix GEMM (device-staged tiles, decode on load) for the formats it decodes.
        bool workgroupMatrix = coop && !splitHalf && DiagnosticSwitches.Gemm2 && DiagnosticSwitches.GemmHalfActivations && PreferWorkgroupMatrixGemm
                               && _opt.Has(DeviceFeatures.MatrixWorkgroup) && K % NvTileK == 0 && format is 1 or 8 or 108;
        // Devices with only 8x8 subgroup matrices (Apple GPUs): the gemm_sg tile for the rows beyond the matvecs, split over K
        // when its grid would leave the GPU idle.
        bool smallMatrix = !coop && SmallMatrixGemmUsable(n, w.Type, K);
        Func<long, int> splitRows = smallMatrix || macros.ContainsKey("GEMM_TM") ? rows => ChooseSmallMatrixSplit(N, K, rows) : workgroupMatrix
            ? rows => ChooseSplit(N, K, rows, NvTileTokens, NvTileColumns, NvTileK, GemmWaveTiles)
            : coop
                ? rows =>
                {
                    int tileRows = Gemm2TileRowsFor(rows, splitHalf ? N : 0, splitHalf && SplitHalfFrag8, K, wideSplitTiles);
                    bool wideK = (!splitHalf || ScaledMatrixProducts || (splitActivations && tileRows < Gemm2TileRows && !SplitHalfFrag8))
                                 && DiagnosticSwitches.GemmBlockK == 64 && K % 64 == 0;
                    long wave = !splitHalf && Gemm2PartTile(rows, tileRows) && Gemm2SkipTile(tileRows, macros) ? PartTileWaveFactor * GemmWaveTiles : GemmWaveTiles;
                    return NativeKQuantPlanSplit(w.Type, N, K, rows, splitHalf,
                        ChooseSplit(N, K, rows, tileRows, Gemm2Columns(tileRows), wideK ? 64 : 32, wave, reduceCost: !splitHalf));
                }
                : rows => ChooseSimtSplit(N, K, rows, x.Shape[0] * rowsPerLead);

        // Batch-invariant serving (#1471): gemm_cm2 from one row where the plan reaches it (BatchInvariantMatMul), with one K split for every
        // row count: the split of BatchInvariantSplitRows rows (decode batches fill the GPU), so the partials and their reduction sum each
        // output alike whatever the step's rows.
        batchInvariant = batchInvariant && coop && !splitHalf && !workgroupMatrix && !smallMatrix;
        (long Min, long Wide) slices = (0, 0);
        if (batchInvariant)
        {
            gemmOnly = true;
            int fixedSplit = Math.Min(splitRows(BatchInvariantSplitRows), DiagnosticSwitches.BatchInvariantGemmSplit ?? int.MaxValue);
            if (fixedSplit > 1 && DiagnosticSwitches.GemmBlockK == 64)
            {
                slices = BatchInvariantSliceRows(N, fixedSplit);
            }

            splitRows = _ => fixedSplit;
        }

        return new MatMulPlan
        {
            Node = n,
            X = x,
            W = w,
            Y = y,
            N = N,
            K = K,
            XStride = xStride,
            RowsPerLead = rowsPerLead,
            Macros = macros,
            Coop = coop,
            WeightParts = splitWeights?.Parts,
            WeightScales = splitWeights?.Scales,
            SplitActivationsOnly = splitActivations,
            WorkgroupMatrix = workgroupMatrix,
            SmallMatrix = smallMatrix,
            GemmOnly = gemmOnly,
            BatchInvariant = batchInvariant,
            SliceMinRows = slices.Min,
            SliceWideMinRows = slices.Wide,
            SliceForcedTileRows = DiagnosticSwitches.BatchInvariantSliceTile ?? 0,
            SplitRows = splitRows,
            WideSplitTiles = wideSplitTiles,
        };
    }

    /// <summary>
    /// True when a split-f16 matmul on f32 weights reads the f32 weights and splits them while staging (gemm_cm2's <c>W_F32</c>, #1823):
    /// the three-product form (not <see cref="ScaledMatrixProducts"/>, whose host copy reads half the bytes) on gemm_cm2's 16x16 tiles
    /// (not the 8x8-fragment or tensor-operation forms of <paramref name="tensorOpsSplit"/>); <c>SHARPLIGHT_GEMM_SPLIT_ON_LOAD=0</c> disables it.
    /// </summary>
    private bool SplitOnLoad(bool tensorOpsSplit)
        => DiagnosticSwitches.GemmSplitOnLoad && !ScaledMatrixProducts && !tensorOpsSplit && !SplitHalfFrag8;

    /// <summary>
    /// True when matmul <paramref name="n"/> may run on the 8x8 subgroup-matrix GEMM (<c>gemm_sg</c>): the device has
    /// <see cref="DeviceFeatures.MatrixF16Small"/> and f16 arithmetic, K in 32-value blocks, and f16 activations acceptable as for the
    /// tensor-core GEMMs (f32 weights only with reduced precision). <c>SHARPLIGHT_GEMM_SG=0</c> disables it.
    /// </summary>
    private bool SmallMatrixGemmUsable(Node n, DataType type, long k)
        => DiagnosticSwitches.SmallMatrixGemm && _opt.Has(DeviceFeatures.MatrixF16Small) && _opt.Has(DeviceFeatures.Float16) && k % 32 == 0
           && (type != DataType.F32 || HalfActivations) && !FullPrecisionWeights(type) && QuantizedActivationsAllowed(n);

    /// <summary>
    /// True when matmul <paramref name="n"/> with f32 weights (or f16 / bf16 weights that keep f32-accurate activations,
    /// <see cref="F32AccurateHalfWeights"/>: <see cref="MatrixPrecision.Full"/> or a node marked
    /// <see cref="StandardOps.F32ActivationsAttribute"/>; they are not split) may run on the split-f16 tensor-core GEMM (gemm_cm2 with GEMM_SPLIT):
    /// allowed by <see cref="CompileOptions.SplitHalfMatMul"/> (the default; under reduced precision with f16 activations only f32 weights
    /// with <see cref="ReducedScaledProducts"/>, whatever that option says), on
    /// devices with f16 matrix products and 32-wide subgroups, K in 32-value blocks; <c>SHARPLIGHT_GEMM_SPLIT_F16=0</c> disables
    /// it. f32 weights must also be graph constants (<see cref="SplitWeights"/>).
    /// </summary>
    private bool SplitHalfGemmUsable(Node n, DataType type, long k)
        => (type == DataType.F32 || F32AccurateHalfWeights(n, type))
           && (HalfActivations ? type == DataType.F32 && ReducedScaledProducts : _opt.Compile.SplitHalfMatMul) && DiagnosticSwitches.GemmSplitHalf
           && DiagnosticSwitches.Gemm2 && (SplitHalfGemmDevice || SplitHalfTensorOps) && _opt.Has(DeviceFeatures.Float16) && _opt.SubgroupSize == 32
           && k % 32 == 0 && n.Op.Name == "MatMul";

    /// <summary>
    /// True when the split-f16 GEMM runs on 8x8 fragments (<c>GEMM_FRAG8</c>, #263): devices with only
    /// <see cref="DeviceFeatures.MatrixF16Small"/> (Apple GPUs) compiling MSL. Its tiles end at <see cref="Frag8SplitTileRows"/> tokens.
    /// </summary>
    private bool SplitHalfFrag8 => SmallFragments && _opt.Target == ShaderTarget.Metal;

    /// <summary>
    /// True when the split-f16 GEMM serves f32-accurate products on this device: always with f16 matrix products (tensor cores); on
    /// 8x8 fragments (<see cref="SplitHalfFrag8"/>) by <see cref="DiagnosticSwitches.GemmSplitFrag8"/>: by default only the single
    /// product of <see cref="MatrixPrecision.Fast"/> and of <see cref="ReducedScaledProducts"/>, since on Apple GPUs the strict form's three f16 products (and full precision's
    /// two) run at 0.5-0.75x the f32 SIMT GEMM (M6, #263), which keeps those products.
    /// </summary>
    private bool SplitHalfGemmDevice
        => _opt.Has(DeviceFeatures.MatrixF16)
           || (SplitHalfFrag8 && DiagnosticSwitches.GemmSplitFrag8 != "0" && (ScaledMatrixProducts || DiagnosticSwitches.GemmSplitFrag8 == "1"));

    /// <summary>
    /// True when f32 weights under strict (or full) precision take the split-f16 form on Metal 4 tensor operations (<c>gemm_sg</c>
    /// <c>GEMM_TM</c> 2 with <c>GEMM_SPLIT</c>, #1318), and f16 / bf16 weights that keep f32-accurate activations
    /// (<see cref="F32AccurateHalfWeights"/>) its two-product form on whole weights (<c>SPLIT_W16</c>, #999): Apple GPUs with
    /// <see cref="DeviceFeatures.MatrixTensorOps"/> running the
    /// tensor-operation form 2, for every row count above the matvecs (K split as for <c>gemm_sg</c>). Reduced precision's f32 weights
    /// (<see cref="ReducedScaledProducts"/>, #1457) and fast matrix precision's (<see cref="FastMatrixProducts"/>, #1758) take its
    /// single-product form (<c>SPLIT_PARTS</c> 1): fast precision's 8x8-fragment form (gemm_cm2 <c>GEMM_FRAG8</c>, the same products and
    /// error) reached ~3.1 TFLOPS on the M6 (ViT-B/16 fp32 b1 fc1 [768→3072] at 197 rows 296 µs, now 98 µs; b8 11.7 → 4.3 ms per image).
    /// <c>SHARPLIGHT_GEMM_SPLIT_TM=0</c> keeps such matmuls on the f32 SIMT GEMM (fast precision: on the 8x8-fragment form).
    /// </summary>
    private bool SplitHalfTensorOps
        => SplitHalfFrag8 && TensorOpsGemm && DiagnosticSwitches.TensorOpsGemmForm == 2 && DiagnosticSwitches.GemmSplitTensorOps;

    /// <summary>
    /// True when the gemm_cm2 grid for <paramref name="rows"/> rows (tiles times K splits) stays under
    /// <see cref="SmallCoopGridWorkgroups"/>: too few workgroups to occupy the device.
    /// </summary>
    private static bool SmallCoopGrid(long n, long k, long rows, bool splitHalf = false, bool frag8 = false)
    {
        int tileRows = Gemm2TileRowsFor(rows, splitHalf ? n : 0, splitHalf && frag8, k);
        long columns = Gemm2Columns(tileRows);
        int split = ChooseSplit(n, k, rows, tileRows, columns, DiagnosticSwitches.GemmBlockK == 64 && k % 64 == 0 ? 64 : 32);
        return rows > MatvecMaxRows && (n + columns - 1) / columns * ((rows + tileRows - 1) / tileRows) * split < SmallCoopGridWorkgroups;
    }

    /// <summary>
    /// <see cref="CoopUsable(DataType, long)"/> for matmul node <paramref name="n"/>: a node marked
    /// <see cref="StandardOps.F32ActivationsAttribute"/> (block-quantized ONNX weights, whose ORT reference keeps f32
    /// activations) uses the f16 tensor-core GEMMs only with reduced precision allowed.
    /// </summary>
    private bool CoopUsable(Node n, DataType type, long k) => CoopUsable(type, k) && QuantizedActivationsAllowed(n);

    /// <summary>
    /// True when the f16 tensor-core GEMMs serve weights of <paramref name="type"/> with reduction length <paramref name="k"/>:
    /// f16 matrix MMA (+ f16 arithmetic), the 32-wide subgroups gemm_cm is written for, K in 32-value blocks, and reduced
    /// precision allowed for f32 weights.
    /// </summary>
    private bool CoopUsable(DataType type, long k)
        => _opt.Has(DeviceFeatures.MatrixF16) && _opt.Has(DeviceFeatures.Float16) && _opt.SubgroupSize == 32 && k % 32 == 0
           && (type != DataType.F32 || HalfActivations) && !FullPrecisionWeights(type);

    private static string MatMulLabel(MatMulPlan p) => $"matmul {p.Node.Output.Name} [{p.K}→{p.N}] {p.W.Type}";

    /// <summary>The output columns of <paramref name="p"/> when it runs the split-f16 GEMM, else 0 (see <see cref="Gemm2TileRowsFor(long, long, bool, long, bool)"/>).</summary>
    private static long SplitHalfColumns(MatMulPlan p) => p.SplitHalf ? p.N : 0;

    private static Grid Gemm2Grid(MatMulPlan p, Bindings b, uint splits = 1)
    {
        int tileRows = Gemm2TileRowsFor(p, p.RowCount(b));
        return new(Grid.Div(p.N, Gemm2Columns(tileRows)), Grid.Div(p.RowCount(b), tileRows), splits);
    }


    /// <summary>The f32 matvec variants of <paramref name="p"/> (none with <see cref="MatMulPlan.GemmOnly"/>).</summary>
    private List<KernelVariant> PlanMatvecVariants(MatMulPlan p)
        => p.GemmOnly || !RowsReach(p, 1, MatvecMaxRows) ? [] : MatvecVariants((entry, macros) => Lib("matmul.slang", entry, macros), p.Macros, p.N, p.K, p.RowCount, p.W.Type);

    /// <summary>One launch with matvec variants and GEMM variants that read f32 activations.</summary>
    private void EmitDirectMatMul(MatMulPlan p)
    {
        var m = p.Macros;
        if (!p.Coop)
        {
            Emit(MatMulLabel(p), [p.Node],
                MemberMatvecVariants(p, m, [.. PlanMatvecVariants(p), .. SimtGemmVariants(p)]),
                [Pointer(p.X), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
                [p.X, p.W], [p.Y]);
            return;
        }

        List<KernelVariant> variants = PlanMatvecVariants(p);
        if (DiagnosticSwitches.Gemm2)
        {
            variants.AddRange(Gemm2Variants(p, m, _ => true));
        }
        else
        {
            variants.Add(new KernelVariant(_ => true, Lib("matmul.slang", "gemm_cm", m),
                b => new Grid(Grid.Div(p.N, 128), Grid.Div(p.RowCount(b), 64))));
        }

        Emit(MatMulLabel(p), [p.Node], MemberMatvecVariants(p, m, variants),
            [Pointer(p.X), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
            [p.X, p.W], [p.Y]);
    }

    /// <summary>
    /// The matvec launch of a planned matmul whose GEMM reads an f16 copy of x (none for <see cref="MatMulPlan.GemmOnly"/>, nor where no
    /// batch has matvec rows, #1742).
    /// </summary>
    private void EmitMatvecLaunch(MatMulPlan p)
    {
        if (PlanMatvecVariants(p) is { Count: > 0 } matvecs)
        {
            Emit(MatMulLabel(p), [p.Node], MemberMatvecVariants(p, p.Macros, matvecs),
                [Pointer(p.X), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
                [p.X, p.W], [p.Y]);
        }
    }

    /// <summary>
    /// Emits the matvec launch, the f32→f16 activation conversion and the GEMM launch reading the f16 copy.
    /// Returns the f16 activations, the macros the GEMM variants were built from and the bindings whose unsplit gemm_cm2 applied
    /// <paramref name="epilogue"/> in its store (#1707; null when none does): it writes the group's output there, the row-ranged copy's
    /// row scales undone before the group, so the copy's <c>f16_range_unscale</c> launch does not run for them. With the f16 copy of the
    /// group's output that the next f16 GEMM reads (#1708), also the copy the split-K reduction writes at the split row counts (#1748), or null.
    /// The copy is not written at the row counts <paramref name="elsewhere"/> holds for (other launches serve them, #1917).
    /// </summary>
    private (TensorRef Activations, Dictionary<string, string> Macros, Func<Bindings, bool>? EpilogueServed, ReduceHalfStore? ReduceHalf)
        EmitHalfActivationMatMul(MatMulPlan p, TensorRef? shared, MatMulEpilogueCode? epilogue, Func<long, bool>? elsewhere = null,
            Func<long, bool>? sliced = null)
    {
        var x = p.X;
        long K = p.K;
        long rowsPerLead = p.RowsPerLead;
        EmitMatvecLaunch(p);

        var half = shared;
        if (half is null)
        {
            // A row-ranged copy (common.slang, f16_range_scale): x's rows may exceed f16's range.
            long rowsMax = x.Shape[0] * rowsPerLead;
            bool ranged = DiagnosticSwitches.F16RangeGuard;
            half = Temp(DataType.F16, [rowsMax + (ranged ? RangeScaleRows(rowsMax, K) : 0), K], x.Symbol);
            if (ranged)
            {
                _rangeScales[half] = rowsMax * K * 2;
            }

            Emit($"matmul {p.Node.Output.Name} x→{(ranged ? "ranged " : "")}f16", [p.Node],
                [new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows,
                    ranged
                        ? Lib("data.slang", "to_f16_ranged", AlignConversion(Macros(("K", K), ("X_STRIDE", p.XStride), ("Y_RS", _rangeScales[half] + "ull")), x, p.XStride, half, K))
                        : Lib("data.slang", "to_f16", AlignConversion(Macros(("K", K), ("X_STRIDE", p.XStride)), x, p.XStride, half, K)),
                    ranged ? b => new Grid((uint)p.RowCount(b)) : b => new Grid(Grid.Div(p.RowCount(b) * (K / 8), 256)))],
                [Pointer(x), Pointer(half), TokenArg(x, rowsPerLead)],
                [x], [half]);
        }

        var halfMacros = WithRangeScales(new Dictionary<string, string>(p.Macros) { ["X_STRIDE"] = K.ToString(CultureInfo.InvariantCulture), ["X_F16"] = "1" }, half);
        if (p.WorkgroupMatrix)
        {
            halfMacros = new Dictionary<string, string>(halfMacros.Concat(new Dictionary<string, string>
            {
                ["NV_BT"] = $"{NvTileTokens}",
                ["NV_BN"] = $"{NvTileColumns}",
                ["NV_BK"] = $"{NvTileK}",
            }.Concat(DiagnosticSwitches.GemmExtraMacros)));
        }

        List<KernelVariant> gemmVariants;
        TensorRef? storedHalf = null;
        TensorRef? storedFlags = null;
        ReduceHalfStore? reduceHalf = null;
        // The group in gemm_cm2's store where its output is dense rows of N (as the store epilogue writes them); not gemm_nv2.
        var stored = epilogue is not null && !p.WorkgroupMatrix && DiagnosticSwitches.UnsplitGemmEpilogue
                     && p.Macros["Y_STRIDE"] == p.N.ToString(CultureInfo.InvariantCulture) && DenseRowsOf(epilogue.Output, p.N)
            ? epilogue
            : null;
        Func<Bindings, bool>? served = null;
        // #1745: the store applies the group on the accumulator registers where their element layout is known (no shared-memory staging).
        bool direct = DiagnosticSwitches.UnsplitGemmEpilogueDirect && (_compiler.CompilesCuda(_opt.Target) || _opt.Has(DeviceFeatures.MatrixMmaLayout));
        Dictionary<string, string> StoreMacros(Dictionary<string, string> macros) => direct ? new(macros) { ["MM_EPI_DIRECT"] = "1" } : macros;
        if (p.WorkgroupMatrix)
        {
            gemmVariants =
            [
                new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == 1, Lib("matmul.slang", "gemm_nv2", halfMacros),
                    b => new Grid(Grid.Div(p.N, NvTileColumns), Grid.Div(p.RowCount(b), NvTileTokens))),
            ];
        }
        else
        {
            var notDense = OutsideMultiGemmDense(p.Node);
            Func<Bindings, bool> gemmRows = b => p.RowCount(b) >= p.GemmMinRows && notDense(b) && !(sliced?.Invoke(p.RowCount(b)) ?? false);
            // #1708: the unsplit store also writes the f16 copy of the group's output that the next f16 GEMM reads (MM_EPI_F16), from the
            // row count from which every reader takes it without the f32 values the range fixup does not read (MM_EPI_F16 2). Not for members
            // of a multi-output group, whose dense GEMM (no copy) may serve some bindings instead.
            // #1748: and where the split-K reduction applies the group (splitk_reduce), it writes the copy there.
            bool reduceCopy = stored is not null && SplitReduceWritesHalfCopy(p, stored);
            storedHalf = stored is null || !_opt.Has(DeviceFeatures.SubgroupOps) || _multiGemmOf.ContainsKey(p.Node) ? null
                : EpilogueHalfCopy(stored.OutputValue, stored.Output,
                    rows => rows >= p.GemmMinRows && !(elsewhere?.Invoke(rows) ?? false) && (p.SplitRows(rows) == 1 || reduceCopy));
            if (storedHalf is not null)
            {
                storedFlags = _rangeScales.ContainsKey(storedHalf) ? RangeFlags(p.X.Shape[0] * rowsPerLead) : null;
                var copyOf = stored!.OutputValue;
                long skipFrom = long.MaxValue;
                _deferredCopyChecks.Add(() => skipFrom = ReadersUseCopyFrom(copyOf, p.GemmMinRows));
                if (reduceCopy)
                {
                    reduceHalf = new ReduceHalfStore(storedHalf, storedFlags, stored.Output, () => skipFrom);
                }

                List<KernelVariant> Forms(int mode) => [.. Unless([.. Gemm2Variants(p, halfMacros, gemmRows, macros =>
                    {
                        var m = new Dictionary<string, string>(StoreMacros(macros)) { ["MM_EPI_F16"] = mode.ToString(CultureInfo.InvariantCulture) };
                        if (storedFlags is not null)
                        {
                            m["MM_EPI_F16_RANGE"] = "1";
                        }

                        return MatMulEpilogueKernel(stored, "gemm_cm2", m);
                    })], mode == 2 ? b => p.RowCount(b) >= skipFrom : b => p.RowCount(b) < skipFrom)];
                gemmVariants = [.. Forms(1), .. Forms(2)];
            }
            else
            {
                gemmVariants = Gemm2Variants(p, halfMacros, gemmRows,
                    stored is null ? null : macros => MatMulEpilogueKernel(stored, "gemm_cm2", StoreMacros(macros)));
            }

            if (stored is not null)
            {
                var condition = _launchCondition;
                served = b => (condition?.Invoke(b) ?? true) && gemmRows(b) && p.Split(b) == 1;
            }
        }

        var y = stored?.Output ?? p.Y;
        KernelArg[] copyArgs = storedHalf is null ? [] : storedFlags is null ? [Pointer(storedHalf)] : [Pointer(storedHalf), Pointer(storedFlags)];
        TensorRef[] copyWrites = storedHalf is null ? [] : storedFlags is null ? [storedHalf] : [storedHalf, storedFlags];
        Emit(MatMulLabel(p) + (stored?.Label ?? "") + (storedHalf is null ? "" : " f16 copy"), [p.Node, .. stored?.Group ?? []], gemmVariants,
            [Pointer(half), Pointer(p.W), Pointer(y), .. MatMulEpilogueArgs(stored), .. copyArgs, TokenArg(x, rowsPerLead)],
            [half, p.W, .. stored?.Args ?? []], [y, .. copyWrites]);
        if (storedHalf is not null && storedFlags is not null && served is not null)
        {
            EmitRangeFixup(MatMulLabel(p) + stored!.Label, [p.Node, .. stored.Group], stored.Output, storedHalf, storedFlags, p.N,
                b => p.RowCount(b), TokenArg(x, rowsPerLead), served, fromHalf: true);
        }
        if (served is null && _rangeScales.TryGetValue(half, out long scales))
        {
            // The rows of a row-ranged copy that were scaled leave scaled outputs; split-K undoes them in its reduction. With the store
            // epilogue gemm_cm2 undoes them itself: every batch with a launch here is then served by it (a multi-output group's unsplit
            // GEMM, which the condition leaves out, takes no row-ranged copy).
            Emit($"{MatMulLabel(p)} f16 range", [p.Node],
                [new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == 1 && !(sliced?.Invoke(p.RowCount(b)) ?? false),
                    Lib("data.slang", "f16_range_unscale", Macros(("N", p.N), ("Y_STRIDE", p.Macros["Y_STRIDE"]), ("X_RS", scales + "ull"))),
                    b => new Grid(Grid.Div(p.RowCount(b), 64)))],
                [Pointer(half), Pointer(p.Y), TokenArg(x, rowsPerLead)],
                [half, p.Y], [p.Y]);
        }

        return (half, halfMacros, served, reduceHalf);
    }

    /// <summary>
    /// Split-K for grids too small to fill the GPU (small N or few token tiles): partial sums into a shared
    /// scratch buffer, then a reduction. Both launches only run when the chosen split is greater than one.
    /// </summary>
    private Func<Bindings, bool>? EmitSplitKMatMul(MatMulPlan p, TensorRef activations, MatMulEpilogueCode? epilogue = null,
        MatMulEpilogueCode? multiBias = null, BlockSplitStore? blockStore = null, KvHalfCopy? kvStore = null, ReduceHalfStore? reduceHalf = null)
    {
        if (!p.Coop)
        {
            // gemm_sg's reduction applies the epilogue where SmallMatrixEpilogue holds (#1757); the SIMT GEMM's does not.
            return EmitSimtSplitKMatMul(p, activations, epilogue);
        }

        if (!DiagnosticSwitches.Gemm2)
        {
            return null;
        }

        long N = p.N;
        long rowsPerLead = p.RowsPerLead;
        long rowsMax = p.X.Shape[0] * rowsPerLead;
        long scratchBytes = 0;
        var splits = new SortedSet<int>();
        // Part: the probe's last 128-row tile is part-filled and takes the GEMM_SKIP kernel (Gemm2TileVariants).
        var tiledSplits = new SortedSet<(int TileRows, int Split, bool Part)>();
        // The split depends on rows only through the token tile size and count and whether the last 128-row tile is part-filled:
        // NextSplitProbe visits every such class at its largest row count, which bounds scratch.
        // Batch-invariant plans sum the K slices of larger batches in one workgroup (#1484): the split-K launch serves the batches below.
        bool slices = p.SliceMinRows > 0 && !p.WorkgroupMatrix && !p.TensorOpsSplit;
        // Where only some row counts occur (#1742: multiples of a ViT's 197 tokens), those; none where no batch reaches the GEMM.
        var probes = !RowsReach(p, p.GemmMinRows, rowsMax) ? []
            : RowCountsIn(p.X, rowsPerLead, p.GemmMinRows, rowsMax) ?? GemmSplitProbes(Math.Min(rowsMax, p.GemmMinRows), rowsMax);
        foreach (long rows in probes)
        {
            long probe = slices ? Math.Min(rows, p.SliceMinRows - 1) : rows;
            int split = probe >= 1 ? p.SplitRows(probe) : 1;
            if (split > 1)
            {
                splits.Add(split);
                int tileRows = p.WorkgroupMatrix ? NvTileTokens : p.TensorOpsSplit ? (int)SmallMatrixTiles[0].Rows : Gemm2TileRowsFor(p, probe);
                tiledSplits.Add((tileRows, split, !p.WorkgroupMatrix && !p.TensorOpsSplit && Gemm2SkipTile(tileRows, p.Macros) && probe % tileRows != 0));
                scratchBytes = Math.Max(scratchBytes, split * probe * N * 4);
            }

            if (probe < rows)
            {
                break;
            }
        }

        Func<Bindings, bool> splitBatch = slices ? b => !p.InWorkgroupSlices(p.RowCount(b)) : _ => true;
        if (slices)
        {
            EmitSliceSumMatMul(p, activations, epilogue);
        }

        if (splits.Count == 0)
        {
            if (slices)
            {
                var sliceCondition = _launchCondition;
                return b => (sliceCondition?.Invoke(b) ?? true) && p.InWorkgroupSlices(p.RowCount(b));
            }

            return null;
        }

        var partial = SplitScratch(scratchBytes);
        var splitMacros = (int split) => new Dictionary<string, string>(WithoutSplit(p.Macros)) { ["SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
        // The partial slices are dense rows of N (splitk_reduce reads them so); only the reduction stores rows of Y_STRIDE (a split weight's
        // product in its columns of the concatenation, #759).
        var partialMacros = (Dictionary<string, string> macros) => new Dictionary<string, string>(macros) { ["Y_STRIDE"] = N.ToString(CultureInfo.InvariantCulture) };
        // A member of a multi-output group (q / k / v) leaves the batches its group's GEMM serves to it.
        var notDense = OutsideMultiGemmDense(p.Node);
        Func<Bindings, bool> notMulti = notDense;
        if (MultiGemmCandidate(p))
        {
            var stored = epilogue ?? multiBias;
            var y0 = stored?.Output ?? p.Y;
            var condition0 = _launchCondition;
            var notSplitMulti = NoteMultiGemmPart(p.Node, new MultiGemmPart(false, activations, p.W, y0, EpilogueBias(stored), p.Macros,
                b => (condition0?.Invoke(b) ?? true) && p.RowCount(b) >= p.GemmMinRows && p.Split(b) > 1 && notDense(b), p.RowCount, rowsMax,
                TokenArg(p.X, rowsPerLead)));
            notMulti = b => notDense(b) && notSplitMulti(b);
            if (epilogue is not null && EpilogueBias(epilogue) is null && _multiGemmOf.TryGetValue(p.Node, out var group))
            {
                group.Usable = false;
            }
        }

        // Decode batches of f16 projections on the hand-written f16 GEMM's decode form, and prompt batches of narrow ones on its narrow
        // form (#1283): one launch for the split GEMM and its reduction.
        var notMultiAlone = notMulti;
        // Not for batch-invariant plans (#1471): their split rows keep gemm_cm2's partials at every row count.
        var decode = p.BatchInvariant ? null : EmitNativeF16DecodeGemm(p, activations, epilogue, b => notMultiAlone(b) && p.RowCount(b) >= p.GemmMinRows && p.Split(b) > 1);
        // K-quant projections likewise on the hand-written K-quant decode GEMM.
        decode ??= p.BatchInvariant ? null : EmitNativeKQuantDecodeGemm(p, activations, epilogue, b => notMultiAlone(b) && p.RowCount(b) >= p.GemmMinRows && p.Split(b) > 1);
        // #1960: f16 products whose tiles the decode form leaves to gemm_cm2 on its K-split form, with the epilogue and the reduction's f16 copy.
        var unclaimed = decode;
        var sliced = blockStore is null && kvStore is null
            ? EmitNativeF16SlicedDecode(p, activations, epilogue, reduceHalf,
                b => notMultiAlone(b) && p.RowCount(b) >= p.GemmMinRows && p.Split(b) > 1 && !(unclaimed?.Invoke(b) ?? false))
            : null;
        if (sliced is not null)
        {
            decode = unclaimed is null ? sliced : b => unclaimed(b) || sliced(b);
        }

        if (decode is not null)
        {
            notMulti = b => notMultiAlone(b) && !decode(b);
        }

        if (FusedSplitKUsable(p))
        {
            EmitFusedSplitKMatMul(p, activations, epilogue, tiledSplits, partial, notMulti);
            var fusedCondition = _launchCondition;
            return b => (fusedCondition?.Invoke(b) ?? true) && p.RowCount(b) >= p.GemmMinRows && p.Split(b) > 1;
        }

        var partialVariants = tiledSplits.SelectMany(ts => p.TensorOpsSplit
            ? [new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == ts.Split,
                TensorOpsSplitKernel(p, ts.Split, null), b => SmallMatrixGrid(p, b, (uint)ts.Split, SmallMatrixTiles[0]))]
            : p.WorkgroupMatrix
            ? [new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == ts.Split,
                Lib("matmul.slang", "gemm_nv2", partialMacros(splitMacros(ts.Split))),
                b => new Grid(Grid.Div(N, NvTileColumns), Grid.Div(p.RowCount(b), NvTileTokens), (uint)ts.Split))]
            : Gemm2TileVariants(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == ts.Split && Gemm2TileRowsFor(p, p.RowCount(b)) == ts.TileRows
                                     && notMulti(b) && splitBatch(b),
                new Dictionary<string, string>(Gemm2Macros(p.Macros, ts.TileRows, ts.Split, InvariantDeepK(p, ts.TileRows, ts.Split)))
                {
                    ["SPLITK"] = ts.Split.ToString(CultureInfo.InvariantCulture),
                    ["Y_STRIDE"] = N.ToString(CultureInfo.InvariantCulture),
                },
                ts.TileRows, p.RowCount, macros => Lib("matmul.slang", "gemm_cm2", macros), b => Gemm2Grid(p, b, (uint)ts.Split), ts.Part));
        KernelArg[] scaleArgs = p.WeightScales is { } weightScales ? [Pointer(weightScales)] : [];
        TensorRef[] scaleReads = p.WeightScales is { } scaleRead ? [scaleRead] : [];
        Emit($"{MatMulLabel(p)} split-k", [p.Node],
            [.. partialVariants],
            [Pointer(activations), Pointer(p.WeightParts ?? p.W), Pointer(partial), .. scaleArgs, TokenArg(p.X, rowsPerLead)],
            [activations, p.WeightParts ?? p.W, .. scaleReads], [partial]);

        CompiledKernel Reduce(Dictionary<string, string> macros)
            => epilogue is null ? Lib("matmul.slang", "splitk_reduce", macros) : MatMulEpilogueKernel(epilogue, "splitk_reduce", macros);
        // #1837: the f16 operand rows of a tensor-operation RelativeAttention (k, v, positions), without f32 rows where the reduction runs.
        var relative = blockStore is null && kvStore is null && reduceHalf is null && !slices
            ? SplitReduceRelativeOperand(p, epilogue?.OutputValue ?? p.Node.Output, epilogue?.Output ?? p.Y) : null;
        if (relative is { } served)
        {
            kvStore = served.Copy;
            var relativeCondition = _launchCondition;
            served.Operand.Served.Add(b => (relativeCondition?.Invoke(b) ?? true) && p.RowCount(b) >= p.GemmMinRows && p.Split(b) > 1 && notMulti(b));
        }

        var reduceVariants = blockStore is { } store
            ? splits.SelectMany(split => new[]
            {
                // The reduction also writes the output's block-split rows (#429; Y_SPLIT 2: those only), four columns per thread.
                new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b) && !store.SplitOnly(),
                    Reduce(store.With(splitMacros(split), 1)), b => new Grid(Grid.Div(p.RowCount(b) * N / 4, 256))),
                new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b) && store.SplitOnly(),
                    Reduce(store.With(splitMacros(split), 2)), b => new Grid(Grid.Div(p.RowCount(b) * N / 4, 256))),
            })
            : relative is { } rel
            ? splits.Select(split => new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b),
                Reduce(rel.Copy.With(splitMacros(split), 2)), b => new Grid(Grid.Div(p.RowCount(b) * N, 256))))
            : kvStore is { } kv
            ? splits.SelectMany(split => (KernelVariant[])
            [
                // The reduction also writes the f16 K / V rows attention reads (#1705; Y_HALF 2: their f32 rows not; #1720: nor the
                // queries' where every query reader takes the copy too).
                new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b) && !kv.HalfOnly,
                    Reduce(kv.With(splitMacros(split), 1)), b => new Grid(Grid.Div(p.RowCount(b) * N, 256))),
                new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b) && kv.HalfOnly && !kv.QueriesHalfAt(b),
                    Reduce(kv.With(splitMacros(split), 2)), b => new Grid(Grid.Div(p.RowCount(b) * N, 256))),
                .. kv.HasQueries
                    ? (KernelVariant[])[new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b) && kv.HalfOnly && kv.QueriesHalfAt(b),
                        Reduce(kv.With(splitMacros(split), 2, queries: true)), b => new Grid(Grid.Div(p.RowCount(b) * N, 256)))]
                    : [],
            ])
            : reduceHalf is { } rh
            ? splits.SelectMany(split => (KernelVariant[])
            [
                // The reduction also writes the f16 copy of the group's output the next f16 GEMM reads (#1748; MM_EPI_F16 2 from the row
                // count on which every reader takes it: the f32 rows only where the f16 values reach 2^15).
                new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b) && splitBatch(b) && p.RowCount(b) < rh.SkipFrom(),
                    Reduce(rh.With(splitMacros(split), 1)), b => new Grid(Grid.Div(p.RowCount(b) * N, 256))),
                new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b) && splitBatch(b) && p.RowCount(b) >= rh.SkipFrom(),
                    Reduce(rh.With(splitMacros(split), 2)), b => new Grid(Grid.Div(p.RowCount(b) * N, 256))),
            ])
            : splits.Select(split => new KernelVariant(b => p.RowCount(b) >= p.GemmMinRows && p.Split(b) == split && notMulti(b) && splitBatch(b),
                Reduce(splitMacros(split)), b => new Grid(Grid.Div(p.RowCount(b) * N, 256))));
        var y = epilogue?.Output ?? p.Y;
        // w: unused by the reduction, except that a row-ranged f16 copy of the activations (X_RS) goes there for its row scales;
        // the lookup grid of an IQ weight still leads the arguments (the kernel is built for the weight's format).
        bool ranged = p.Macros.ContainsKey("X_RS");
        KernelArg weightArg = Pointer(p.WeightParts ?? p.W);
        KernelArg[] storeArgs = blockStore is { } copyStore ? [Pointer(copyStore.Copy)] : kvStore is { } kvCopy ? [Pointer(kvCopy.Copy)]
            : reduceHalf is { } halfStore ? [.. halfStore.Writes.Select(w => Pointer(w))] : [];
        KernelArg[] reduceArgs = [Pointer(partial), ranged ? Pointer(activations) : weightArg, Pointer(y), .. MatMulEpilogueArgs(epilogue), .. storeArgs, TokenArg(p.X, rowsPerLead)];
        if (ranged && UsesGrid((p.WeightParts ?? p.W).Type))
        {
            reduceArgs = [WithGridArgument([weightArg])[0], .. reduceArgs];
        }

        TensorRef[] reduceWrites = blockStore is { } copyWrite ? [y, copyWrite.Copy] : kvStore is { } kvWrite ? [y, kvWrite.Copy]
            : reduceHalf is { } halfWrite ? [y, .. halfWrite.Writes] : [y];
        Emit($"matmul {p.Node.Output.Name} split-k reduce{epilogue?.Label}{(blockStore is null ? "" : " →block-split")}{(relative is not null ? " →f16 relattn" : kvStore is null ? "" : " →f16 k/v")}{(reduceHalf is null ? "" : " f16 copy")}",
            [p.Node, .. epilogue?.Group ?? []],
            [.. reduceVariants], reduceArgs,
            ranged ? [partial, activations, .. epilogue?.Args ?? []] : [partial, .. epilogue?.Args ?? []], reduceWrites);
        var condition = _launchCondition;
        if (reduceHalf is { Flags: { } reduceFlags } && epilogue is not null)
        {
            // The copy's flagged rows (values reaching 2^15) after the reduction.
            EmitRangeFixup($"matmul {p.Node.Output.Name} split-k reduce{epilogue.Label}", [p.Node, .. epilogue.Group], reduceHalf.Output, reduceHalf.Copy, reduceFlags, N,
                b => p.RowCount(b), TokenArg(p.X, rowsPerLead),
                b => (condition?.Invoke(b) ?? true) && p.RowCount(b) >= p.GemmMinRows && p.Split(b) > 1 && notMulti(b) && splitBatch(b), fromHalf: true);
        }

        return b => (condition?.Invoke(b) ?? true) && p.RowCount(b) >= p.GemmMinRows && p.Split(b) > 1;
    }

    /// <summary>
    /// The batches of batch-invariant plan <paramref name="p"/> from <see cref="MatMulPlan.SliceMinRows"/> rows on (#1484): gemm_cm2 with
    /// <c>GEMM_SLICES</c> = the fixed split, which sums the split-K launch's slices in its registers in slice order and stores as
    /// <c>splitk_reduce</c> does (the row-ranged copy's row scales, <paramref name="epilogue"/>), on 32- or 64-row tiles
    /// (<see cref="MatMulPlan.SliceTileRowsFor"/>).
    /// </summary>
    private void EmitSliceSumMatMul(MatMulPlan p, TensorRef activations, MatMulEpilogueCode? epilogue)
    {
        int slices = p.SplitRows(p.SliceMinRows);
        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        var tiles = new SortedSet<int> { p.SliceTileRowsFor(p.SliceMinRows) };
        if (rowsMax >= p.SliceMinRows)
        {
            tiles.Add(p.SliceTileRowsFor(rowsMax));
        }

        var y = epilogue?.Output ?? p.Y;
        var variants = tiles.SelectMany(tileRows => Gemm2TileVariants(
            b => p.InWorkgroupSlices(p.RowCount(b)) && p.SliceTileRowsFor(p.RowCount(b)) == tileRows,
            new Dictionary<string, string>(Gemm2Macros(p.Macros, tileRows, slices)) { ["GEMM_SLICES"] = slices.ToString(CultureInfo.InvariantCulture) },
            tileRows, p.RowCount,
            m => epilogue is null ? Lib("matmul.slang", "gemm_cm2", m) : MatMulEpilogueKernel(epilogue, "gemm_cm2", m),
            b => new Grid(Grid.Div(p.N, Gemm2Columns(tileRows)), Grid.Div(p.RowCount(b), tileRows))));
        Emit($"{MatMulLabel(p)} {slices} slices{epilogue?.Label}", [p.Node, .. epilogue?.Group ?? []], [.. variants],
            [Pointer(activations), Pointer(p.W), Pointer(y), .. MatMulEpilogueArgs(epilogue), TokenArg(p.X, p.RowsPerLead)],
            [activations, p.W, .. epilogue?.Args ?? []], [y]);
    }

    /// <summary>
    /// The decode form of the hand-written f16 GEMM for the batches of <see cref="NativeF16DecodeMinRows"/> to 64 rows that
    /// <paramref name="serves"/> (the split-K batches its multi-output group leaves to it), and its narrow form for the larger batches of
    /// narrow products it is estimated faster for (<see cref="UseNativeF16Narrow"/>, <see cref="NativeF16NarrowFaster"/>; #1283), when the
    /// matmul reads the f16 copy of x with f16 weights (<see cref="UseNativeF16Decode"/>) into dense rows and its epilogue is none or a lone
    /// bias row, which the store adds (and undoes a row-ranged copy's row scales). Returns the batches it serves, or null.
    /// </summary>
    private Func<Bindings, bool>? EmitNativeF16DecodeGemm(MatMulPlan p, TensorRef activations, MatMulEpilogueCode? epilogue, Func<Bindings, bool> serves)
    {
        var bias = EpilogueBias(epilogue);
        if (!MultiGemmCandidate(p) || p.RowsPerLead != 1 || p.WeightParts is not null || (epilogue is not null && bias is null))
        {
            return null;
        }

        bool decodeForm = UseNativeF16Decode(p.W.Type, p.N, p.K, p.Macros);
        bool narrowForm = UseNativeF16Narrow(p.W.Type, p.N, p.K, p.Macros);
        var y = epilogue?.Output ?? p.Y;
        if ((!decodeForm && !narrowForm) || !DenseRowsOf(y, p.N) || y.ByteOffset % 8 != 0)
        {
            return null;
        }

        Func<Bindings, bool> decode = b => decodeForm && serves(b) && p.RowCount(b) >= NativeF16DecodeMinRows && p.RowCount(b) <= NativeF16DecodeTileRows;
        Func<Bindings, bool> narrow = b => narrowForm && serves(b) && NativeF16NarrowFaster(p.RowCount(b), p.N, p.K, Gemm2TileRowsFor(p, p.RowCount(b)),
            Gemm2Columns(Gemm2TileRowsFor(p, p.RowCount(b))));
        long? rangeScales = _rangeScales.TryGetValue(activations, out long xrs) ? xrs : null;
        var variants = new List<KernelVariant>();
        int decodeColumns = NativeF16DecodeColumns(p.N);
        bool decodeStreamK = decodeForm && NativeF16DecodeStreamK(p.N, decodeColumns);
        if (decodeForm && !decodeStreamK)
        {
            variants.Add(NativeF16DecodeVariant(p.N, p.K, decode, p.RowCount, bias is not null, rangeScales));
        }

        if (narrowForm)
        {
            variants.Add(NativeF16DecodeVariant(p.N, p.K, narrow, p.RowCount, bias is not null, rangeScales, columns: NativeF16NarrowColumns,
                kChunk: NativeF16NarrowKChunk));
        }

        KernelArg[] biasArgs = bias is null ? [] : [Pointer(bias)];
        TensorRef[] biasReads = bias is null ? [] : [bias];
        string form = decodeForm && narrowForm ? "decode/narrow" : decodeForm ? "decode" : "narrow";
        string label = $"{MatMulLabel(p)} native {form}{epilogue?.Label}";
        KernelArg[] args = [Pointer(activations), Pointer(p.W), Pointer(y), .. biasArgs, TokenArg(p.X, p.RowsPerLead)];
        Node[] nodes = [p.Node, .. epilogue?.Group ?? []];
        if (variants.Count > 0)
        {
            Emit(label, nodes, [.. variants], args, [activations, p.W, .. biasReads], [y]);
        }

        if (decodeStreamK)
        {
            EmitStreamK(label, nodes, [NativeF16DecodeVariant(p.N, p.K, decode, p.RowCount, bias is not null, rangeScales, streamK: true)], args,
                [activations, p.W, .. biasReads], [y], NativeF16DecodeStreamKSlotBytes(decodeColumns));
        }

        return b => decode(b) || narrow(b);
    }

    /// <summary>
    /// True when the split-K launches of <paramref name="p"/> reduce in the GEMM's last workgroup per tile (splitk.slang,
    /// SPLITK_FUSED) instead of a <c>splitk_reduce</c> launch: gemm_cm2 on f16 activations, not the split-f16 or expert forms.
    /// </summary>
    private bool FusedSplitKUsable(MatMulPlan p) => !p.BatchInvariant && DiagnosticSwitches.SplitKFused && _opt.CrossWorkgroupFences && MultiGemmCandidate(p);

    /// <summary>True for the split-K GEMMs whose kernel has the fused and multi-output forms: gemm_cm2 on f16 activations, not split-f16 or expert forms.</summary>
    private static bool MultiGemmCandidate(MatMulPlan p)
        => !p.WorkgroupMatrix && !p.SplitHalf && !p.Macros.ContainsKey("MOE") && !p.Macros.ContainsKey("DUAL");

    /// <summary>
    /// The split-K GEMM of <paramref name="p"/> with the reduction (and <paramref name="epilogue"/>) in the last workgroup of each
    /// output tile: one launch instead of the partial GEMM and <c>splitk_reduce</c>, bit-identical to them (same slice order).
    /// </summary>
    private void EmitFusedSplitKMatMul(MatMulPlan p, TensorRef activations, MatMulEpilogueCode? epilogue, SortedSet<(int TileRows, int Split, bool Part)> tiledSplits,
        TensorRef partial, Func<Bindings, bool> notMulti)
    {
        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        long tiles = tiledSplits.Max(ts => Grid.Div(p.N, Gemm2Columns(ts.TileRows)) * Grid.Div(rowsMax, ts.TileRows));
        var arrivals = SplitArrivals(tiles);
        var y = epilogue?.Output ?? p.Y;
        var variants = tiledSplits.SelectMany(ts =>
        {
            var macros = new Dictionary<string, string>(Gemm2Macros(p.Macros, ts.TileRows, ts.Split))
            {
                ["SPLITK"] = ts.Split.ToString(CultureInfo.InvariantCulture),
                ["SPLITK_FUSED"] = "1",
            };
            AddCrossWorkgroupMacros(macros);
            return Gemm2TileVariants(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == ts.Split && Gemm2TileRowsFor(p, p.RowCount(b)) == ts.TileRows
                                          && notMulti(b),
                macros, ts.TileRows, p.RowCount,
                m => epilogue is null ? Lib("matmul.slang", "gemm_cm2", m) : MatMulEpilogueKernel(epilogue, "gemm_cm2", m),
                b => Gemm2Grid(p, b, (uint)ts.Split), ts.Part);
        });
        Emit($"{MatMulLabel(p)} split-k{epilogue?.Label}", [p.Node, .. epilogue?.Group ?? []], [.. variants],
            [Pointer(activations), Pointer(p.W), Pointer(partial), .. MatMulEpilogueArgs(epilogue), Pointer(y), Pointer(arrivals), TokenArg(p.X, p.RowsPerLead)],
            [activations, p.W, .. epilogue?.Args ?? []], [partial, y, arrivals]);
    }

    /// <summary>
    /// Adds the macros of a kernel whose workgroups hand results to other workgroups of the launch (<see cref="LoweringOptions.CrossWorkgroupFences"/>):
    /// on SPIR-V the Vulkan memory model, which its coherent accesses (common.slang, <c>XWG_LOAD</c> / <c>XWG_STORE</c>) need; on Metal
    /// (<see cref="DeviceFeatures.CoherentDeviceMemory"/>) <c>coherent(device)</c> accesses and device-scope fences (<c>XWG_FENCE</c>). Every
    /// fused reduction hands off with <c>XWG_FENCE</c> (decode #934; splitk.slang and gemm_kq.slang #1232). On Metal run split-K decode and
    /// the fused split-K <c>gemm_sg</c> (#1436, <see cref="SmallMatrixSplitKFusedUsable"/>); the others are cooperative-matrix GEMMs
    /// (<see cref="DeviceFeatures.MatrixF16"/>, <see cref="DeviceFeatures.MatrixFp8"/>, <see cref="DeviceFeatures.MatrixMmaLayout"/>) that
    /// Metal's 8x8 fragments don't serve, so their gates keep requiring <see cref="LoweringOptions.CrossWorkgroupFences"/>.
    /// </summary>
    private void AddCrossWorkgroupMacros(Dictionary<string, string> macros)
    {
        if (_opt.Target == ShaderTarget.SpirV)
        {
            macros[SlangCompiler.VulkanMemoryModelMacro] = "1";
        }
        else if (_opt.Target == ShaderTarget.Metal)
        {
            macros["SL_METAL_COHERENT"] = "1";
        }
    }

    /// <summary>
    /// Arrival counters ([output tiles] u32) of the fused split-K reduction (splitk.slang) of the next split matmul: zero when created,
    /// and every launch leaves them zero. One buffer per split-K scratch slot (<see cref="SplitScratch(long, DataType?)"/>), so sibling matmuls
    /// count in different buffers; matmuls on the same slot are ordered by their scratch.
    /// </summary>
    private TensorRef SplitArrivals(long tiles)
    {
        int slot = (_splitScratchNext - 1 + _splitScratch.Length) % _splitScratch.Length;
        long bytes = Math.Max(16, tiles * 4);
        if (_splitArrivals[slot] is not { } buffer || buffer.Bytes < bytes)
        {
            buffer = _splitArrivals[slot] = NewBuffer(BufferKind.Weight, "const:splitk-arrivals" + slot, bytes, init: new byte[bytes]);
        }

        return new TensorRef(buffer, 0, DataType.U32, [bytes / 4], [1], null);
    }

    /// <summary>
    /// The split-K partial sums of the next matmul: <paramref name="bytes"/> of <paramref name="elements"/> elements (null: f32). Consecutive matmuls get
    /// different buffers (three in rotation, each grown to its largest use), so sibling matmuls of one dependency level (Q/K/V, gate/up)
    /// do not order each other through the scratch and can share barriers.
    /// <para>
    /// On a device that orders every launch anyway (<see cref="LoweringOptions.OrdersEveryDispatch"/>) the partials are a scratch
    /// allocation of the activation arena instead (#2453), held until the unit and the multi-output launches emitted after it are
    /// lowered (<see cref="FreeSplitScratch"/>): they are live only from a matmul's partial launch to its reduction, so the arena
    /// needs the largest sum of live activations and one unit's partials instead of a buffer of the largest partials beside it. The
    /// split launches of one unit share the allocation, as all launches shared the one buffer before.
    /// </para>
    /// </summary>
    private TensorRef SplitScratch(long bytes, DataType? elements = null)
    {
        var type = elements ?? DataType.F32;
        long count = bytes / type.ByteSize(1);
        if (_opt.OrdersEveryDispatch)
        {
            _splitScratchNext++;
            long needed = Math.Max(16, bytes);
            if (_unitSplitScratch is not { } held || held.Bytes < needed)
            {
                // The launches on the smaller allocation are emitted and done before any launch of the larger one runs.
                FreeSplitScratch();
                var key = new object();
                held = (key, _alloc.Allocate(key, needed, scratch: true), needed);
                _unitSplitScratch = held;
            }

            var partials = new TensorRef(_arena, held.Offset, type, [count], [1], null);
            _unitSplitRefs.Add(partials);
            return partials;
        }

        int slot = _splitScratchNext++ % _splitScratch.Length;
        var buffer = _splitScratch[slot] ??= NewBuffer(BufferKind.Activations, "splitk" + slot, 0);
        buffer.Bytes = Math.Max(buffer.Bytes, bytes);
        return new TensorRef(buffer, 0, type, [count], [1], null);
    }

    /// <summary>
    /// Releases the arena allocation of the split-K partials (<see cref="SplitScratch(long, DataType?)"/> under
    /// <see cref="LoweringOptions.OrdersEveryDispatch"/>) once every launch of the unit that uses it is emitted. Its bytes do not count
    /// as freshly freed: where every launch is ordered, the next writer waits for nothing it would not wait for anyway, and the next
    /// matmul's partials should take the same place rather than one beside it.
    /// </summary>
    private void FreeSplitScratch()
    {
        if (_unitSplitScratch is { } held)
        {
            _alloc.Free(held.Key, fresh: false);
            _unitSplitScratch = null;
            _releasedSplitRefs.UnionWith(_unitSplitRefs);
            _unitSplitRefs.Clear();
        }
    }

    /// <summary>
    /// Throws when launch <paramref name="name"/> accesses split-K partials whose arena bytes are released already
    /// (<see cref="FreeSplitScratch"/>): a launch emitted after its unit, which another allocation's launches could overwrite.
    /// </summary>
    private void CheckSplitScratchHeld(string name, IEnumerable<TensorRef> reads, IEnumerable<TensorRef> writes)
    {
        if (_releasedSplitRefs.Count > 0 && reads.Concat(writes).Any(_releasedSplitRefs.Contains))
        {
            throw new InvalidOperationException($"Launch '{name}' uses split-K partials after their arena allocation was released.");
        }
    }

    /// <summary>The row counts <see cref="NextSplitProbe"/> visits from <paramref name="first"/> to <paramref name="rowsMax"/>.</summary>
    private static IEnumerable<long> GemmSplitProbes(long first, long rowsMax)
    {
        for (long rows = first; rows <= rowsMax; rows = NextSplitProbe(rows, rowsMax))
        {
            yield return rows;
        }
    }

    /// <summary>
    /// Next row count to probe when searching the split factors: the largest row count of each small token tile (32, 48), then
    /// every multiple of 64 (the tile heights are 64, up to <see cref="SplitHalfTile64MaxRows"/> rows for the split-f16 form, and 128,
    /// so this visits the largest row count of every tile count of both) and the largest batches whose last 128-row tile holds at most
    /// <see cref="PartTileMaxRows"/> rows or fewer than 128 (they take other splits and kernels, <see cref="PartTileWaveFactor"/>,
    /// <see cref="Gemm2TileVariants"/>), finishing at <paramref name="rowsMax"/>. A (tile, split) pair
    /// no probe finds gets no partial launch, and the reduction then sums stale scratch (#479: 128-row steps missed the 64-token tiles'
    /// 129-192 rows).
    /// </summary>
    private static long NextSplitProbe(long rows, long rowsMax)
    {
        // The next row count above rows that leaves `remainder` rows in its last 128-row tile.
        static long NextWithRemainder(long rows, long remainder)
            => rows % Gemm2TileRows < remainder ? rows - rows % Gemm2TileRows + remainder : rows - rows % Gemm2TileRows + Gemm2TileRows + remainder;

        long next = rows < 32 ? 32 : rows < 48 ? 48
            : Math.Min((rows / 64 + 1) * 64, Math.Min(NextWithRemainder(rows, PartTileMaxRows), NextWithRemainder(rows, Gemm2TileRows - 1)));
        return rows == rowsMax ? rowsMax + 1 : Math.Min(rowsMax, next);
    }

    /// <summary>
    /// Tensor-core GEMM tiles assumed to run at once (<c>wave</c> of <see cref="ChooseSplit"/>): one per compute unit
    /// the device reports (<see cref="LoweringOptions.ComputeUnits"/>; a 128x128 tile takes most of a unit's shared memory, so
    /// units ≈ concurrent tiles), else <see cref="DefaultGemmWaveTiles"/>. <c>SHARPLIGHT_GEMM_WAVE=n</c> forces n,
    /// <c>fixed</c> the earlier 192 (other splits round the partial sums differently, so greedy output differs). RTX PRO 4500
    /// (82 SMs) against 192: pp2048 Gemma-3-1B +17 %, Llama-3.2-1B +9 %, Qwen3-0.6B +7 %, Mistral-7B +2.5 %, Qwen3-8B +2 %.
    /// </summary>
    private long GemmWaveTiles => DiagnosticSwitches.GemmWaveTiles ?? (_opt.ComputeUnits > 0 ? _opt.ComputeUnits : DefaultGemmWaveTiles);

    /// <summary>Concurrent GEMM tiles assumed when the device does not report its compute units (tuned on a 188-SM GPU).</summary>
    private const long DefaultGemmWaveTiles = 192;

    /// <summary>
    /// K split of a grid of one token tile row (decode-sized batches, whose GEMMs stream their weights): the split with the fewest
    /// estimated K steps per workgroup times waves of <paramref name="wave"/> workgroups, so that the last wave is nearly full (e.g. 32
    /// column tiles of 32 K steps: 4 splits run 128 workgroups in two waves of 82 with 8 steps each, 5 splits 160 workgroups in two
    /// waves with 7 steps each). The smallest such split, keeping at least 2 K steps per workgroup.
    /// </summary>
    private static int WaveFillSplit(long tiles, long steps, long wave)
    {
        int best = 1;
        long bestCost = long.MaxValue;
        for (int split = 1; split <= 32 && steps / split >= 2; split++)
        {
            long cost = (tiles * split + wave - 1) / wave * ((steps + split - 1) / split);
            if (cost < bestCost)
            {
                bestCost = cost;
                best = split;
            }
        }

        return best;
    }

    /// <summary>
    /// Cost of a K split's partials and reduction in <see cref="ChooseSplit"/>'s many-tile rule, in K steps of a whole wave per pass over a
    /// wave's worth of f32 outputs (the reduction reads both halves' partials and stores the sum: three passes). Calibrated on the RTX 4090
    /// (#1691, ViT-B/16 fp16 [768 → 3072] at 1,576 rows: the reduction took 35 µs next to 91 µs for the split GEMM's 60 half-wave steps,
    /// 7.3 passes of a wave's outputs: ~3 steps each). <c>SHARPLIGHT_SPLIT_REDUCE_COST=0</c> leaves it out (the earlier rule).
    /// </summary>
    private const long SplitReduceWaveSteps = 3;

    /// <summary>
    /// K split for the tensor-core GEMM tiles: aim for about 4/3 waves of <paramref name="wave"/> concurrent tiles, keep at least
    /// 4 K blocks per split and no empty splits. <paramref name="reduceCost"/>: grids of a wave and more count the reduction's cost
    /// (<see cref="SplitReduceWaveSteps"/>, #1691).
    /// </summary>
    private static int ChooseSplit(long N, long K, long rows, long blockRows = Gemm2TileRows, long blockColumns = Gemm2TileColumns, long blockK = 32,
        long wave = DefaultGemmWaveTiles, bool reduceCost = false)
    {
        if (rows <= MatvecMaxRows)
        {
            return 1;
        }

        long tiles = (N + blockColumns - 1) / blockColumns * ((rows + blockRows - 1) / blockRows);
        long steps = K / blockK;
        if (tiles >= wave)
        {
            // Many tiles: split only when two K halves take clearly less time in whole waves (each half wave costs half a tile's
            // steps): e.g. 234 tiles of a 192-tile wave, 2 waves → 3 half waves; Gemma 4 31B's [21504 → 5376] at 512 rows, 168 tiles
            // of an 82-tile wave, 3 waves → 5 half waves (1.72 → 1.47 ms, benchmarks.md section 81). SHARPLIGHT_GEMM_SPLIT_FILL=1: the
            // earlier rule (two halves fill the last wave 15 points better), which kept 168 tiles unsplit (68 → 82 %).
            if (steps < 8 || tiles >= 4 * wave)
            {
                return 1;
            }

            long Waves(long count) => (count + wave - 1) / wave;
            if (DiagnosticSwitches.GemmSplitFillRule)
            {
                double Fill(long count) => (double)count / (Waves(count) * wave);
                return Fill(2 * tiles) > Fill(tiles) + 0.15 ? 2 : 1;
            }

            // #1691: the split's f32 partials and their reduction (SplitReduceWaveSteps K steps of a whole wave per pass over a wave's
            // outputs: two partial reads and the store) count against the half waves saved, which only long K amortizes: an f16 ViT-B/16's
            // [768 → 3072] / [768 → 2304] at 1,576 rows (Vulkan, RTX 4090, 128 SMs; 312 / 234 tiles of 12 K steps) took 91 + 35 µs split vs 99 µs unsplit.
            // Not for the split-f16 GEMM of f32 weights (reduceCost false): its products left unsplit sum the whole K in one MMA accumulator,
            // whose f32 sums do not round to nearest; DINOv2-L fp32's relative error to onnxruntime rose 0.0014 -> 0.0051 (o and q / k / v, K 1,024).
            long reduceSteps = reduceCost && DiagnosticSwitches.SplitReduceCost ? SplitReduceWaveSteps * 3 * tiles / wave : 0;
            return (Waves(2 * tiles) * steps + 2 * reduceSteps) * 10 < Waves(tiles) * 2 * steps * 9 ? 2 : 1;
        }

        if (DiagnosticSwitches.SplitWaveFill && rows <= blockRows)
        {
            return WaveFillSplit(tiles, steps, wave);
        }

        int split = 1;
        while (split < 32 && tiles * split < wave * 4 / 3 && steps / (split * 2) >= 4)
        {
            split *= 2;
        }

        while (split > 1 && (split - 1) * ((steps + split - 1) / split) >= steps)
        {
            split /= 2;
        }

        return split;
    }
}
