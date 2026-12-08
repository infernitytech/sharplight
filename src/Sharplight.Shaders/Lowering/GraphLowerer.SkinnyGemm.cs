using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Smallest activation row count served by the skinny GEMM: 2 (single rows stay on the bandwidth-bound matvec), or above
    /// the row-invariant range (<see cref="InvariantRows"/>), whose rows keep the single-row matvec's arithmetic.
    /// </summary>
    private long SkinnyMinRows => Math.Max(2, InvariantRows + 1);

    /// <summary>
    /// <see cref="SkinnyMinRows"/> for [.., <paramref name="k"/>] weights of <paramref name="type"/>: above the rows it leaves to the f32
    /// matvec (<see cref="PlainMatvecRows"/>). A matmul with a fused <paramref name="epilogue"/> keeps the skinny GEMM, which applies it in
    /// its store.
    /// </summary>
    private long SkinnyMinRowsFor(DataType type, long k, bool dual, bool epilogue)
        => epilogue ? SkinnyMinRows : Math.Max(SkinnyMinRows, PlainMatvecRows(type, k, dual) + 1);

    /// <summary>
    /// Rows up to which small batches of [.., <paramref name="k"/>] weights of <paramref name="type"/> run the f32 split-K matvec's
    /// multi-column buckets (<see cref="MatvecBucketRows"/>, the kernels of row-invariant rows) instead of the skinny GEMM; 0 for none.
    /// Blackwell (<c>block_scaled_fp8</c>) with CUDA C++, whose transposed subgroup sums (<c>MV_XSUM</c>) made them faster there, and FP8 on
    /// Blackwell's Vulkan with the same sums (<see cref="SpirVPlainMatvecRows"/>, #617).
    /// Block-scaled FP8, RTX PRO 6000 (188 SMs), Qwen3-8B-FP8 at 2 / 3 / 4 rows: 7.62 → 7.08 / 7.74 → 7.66 / 7.84 → 8.18 ms with all
    /// matmuls moved, so 2 rows there; the gate / up pairs of Qwen3.8 27B (K = 5120) lose 1-2 % at 2 rows, its single matmuls are level,
    /// hence the bound for pairs. RTX PRO 4500 (82 SMs, section 280.4): Qwen3-8B-FP8 2 / 3 / 4 rows -8 / -6 / -4 %; Qwen3-14B-FP8 single
    /// matmuls at K = 5120 gain, its down projection (K = 17408) loses 0.5 / 2 % at 3 / 4 rows, and its gate / up pairs (K = 5120) gain
    /// (2 rows -3 % more), so up to 4 rows for K ≤ 12288 and pairs up to K = 5120 there. 16-bit weights take those rows on every
    /// Blackwell GPU: on 82 SMs (#609) Qwen2.5-1.5B and Qwen3-8B bf16 at 2-4 rows -4 / -2 %; on the RTX PRO 6000 (188 SMs, #619,
    /// benchmarks/619.md) Qwen2.5-1.5B -7 / -7 / -6 % at 2 / 3 / 4 rows, Qwen3-8B -4 / -3 / -3 %, Qwen3-14B (pairs at K = 5120, down
    /// projection K = 17408) -3 % at 2 rows, 3-4 rows level to -1 %. The bounds depend on K alone so that matmuls sharing x keep sharing
    /// its f16 copy.
    /// <c>SHARPLIGHT_FP8_MATVEC_ROWS</c>, <c>SHARPLIGHT_HALF_MATVEC_ROWS</c> (benchmarks.md section 280).
    /// </summary>
    private long PlainMatvecRows(DataType type, long k, bool dual)
    {
        bool fp8 = IsFp8Weight(type);
        bool spirV = _opt.Target == ShaderTarget.SpirV && TransposedMatvecSums;
        if ((_opt.Target != ShaderTarget.Ptx && !spirV) || k < 1024 || k % 32 != 0 || !(fp8 || type == DataType.F16 || type == DataType.BF16))
        {
            return 0;
        }

        if ((fp8 ? DiagnosticSwitches.Fp8MatvecRows : DiagnosticSwitches.HalfMatvecRows) is { Length: > 0 } forced)
        {
            return Math.Clamp(dual ? forced[^1] : forced[0], 0L, MatvecMaxRows);
        }

        if (spirV)
        {
            return fp8 && _opt.Has(DeviceFeatures.AlignedSkinnyLoads) ? SpirVPlainMatvecRows : 0;
        }

        if (!_opt.Has(DeviceFeatures.BlockScaledFp8))
        {
            return 0;
        }

        if (!fp8 || _opt.ComputeUnits is > 0 and <= PlainMatvecSmallUnits)
        {
            return dual ? (k <= PlainMatvecSmallDualMaxK ? 4 : 0) : (k <= PlainMatvecSingleMaxK ? 4 : 2);
        }

        return fp8 && !(dual && k > PlainMatvecDualMaxK) ? 2 : 0;
    }

    /// <summary>
    /// Rows up to which plain SPIR-V compiles on NVIDIA Blackwell (<see cref="DeviceFeatures.SubgroupSumTree"/> and the skinny GEMM's
    /// <see cref="DeviceFeatures.AlignedSkinnyLoads"/>) run block-scaled FP8 matmuls and gate / up pairs at any K on the f32 split-K matvec
    /// (#617, benchmarks/617.md, RTX PRO 6000): Qwen3-8B-FP8 2 / 3 rows -8 / -5 to -9 %, Qwen3.8-27B-FP8 -9 / -4 to -6 % (its pairs at
    /// K = 5120 and down projection at K = 17408 included); 4 rows level (-1 to +1 %), so they keep the skinny GEMM.
    /// </summary>
    private const long SpirVPlainMatvecRows = 3;

    /// <summary>Largest K of a gate / up pair whose 2-row batches leave the skinny GEMM above <see cref="PlainMatvecSmallUnits"/> (<see cref="PlainMatvecRows"/>).</summary>
    private const long PlainMatvecDualMaxK = 4096;

    /// <summary>Largest K of a gate / up pair whose batches of up to 4 rows leave the skinny GEMM on at most <see cref="PlainMatvecSmallUnits"/> compute units (16-bit weights: on any).</summary>
    private const long PlainMatvecSmallDualMaxK = 5120;

    /// <summary>Largest K for which batches of 3-4 rows leave the skinny GEMM too, on at most <see cref="PlainMatvecSmallUnits"/> compute units (16-bit weights: on any).</summary>
    private const long PlainMatvecSingleMaxK = 12288;

    /// <summary>Compute units up to which FP8 batches of 3-4 rows leave the skinny GEMM too (<see cref="PlainMatvecRows"/>; 16-bit weights on any count, #619).</summary>
    private const int PlainMatvecSmallUnits = 128;

    /// <summary>
    /// Largest activation row count the skinny GEMM serves at any output width. Up to 16 rows it reads the weights at the 1-row
    /// matvec's speed; above, its per-subgroup tiles make it slower than gemm_cm2's shared tiles (Blackwell, FP8 [5120→17408]:
    /// 80 vs 74 µs at 32 rows, 172 vs 106 µs at 64).
    /// </summary>
    private static long SkinnyMaxRows => DiagnosticSwitches.SkinnyGemmMaxRows ?? 16;

    /// <summary>
    /// Largest activation row count the skinny GEMM serves for <paramref name="n"/> output rows (below
    /// <see cref="SkinnyMinRows"/>: none). Its grid has one workgroup per 16-32 output rows and each walks all of K, so
    /// narrow matrices leave the GPU idle and take a fixed ~20 µs at K = 5120, where the split-K matvec (up to 8 rows) and
    /// the split-K gemm_cm2 (9+ rows) spread K over many workgroups. Blackwell, FP8 at K = 5120, skinny vs those: N = 48
    /// 24 vs 8 µs at 4 rows; N = 1024 23 vs 20 µs at 4 rows, 23 vs 35 µs at 8 rows, 21 vs 12 µs at 16 rows; N = 2048
    /// 21 vs 16 µs at 16 rows; N = 4096 even at 16 rows. 16-bit weights (<paramref name="w"/> f16 / bf16), whose small batches
    /// otherwise take the f32 split-K matvec, use it up to 8 rows from 256 outputs: that matvec re-reads the weights per row (RTX
    /// PRO 4500, bf16 [2880→512] at 2 / 4 / 8 rows: 12 / 16 / 24 µs against 8 µs on the skinny GEMM).
    /// </summary>
    /// <remarks>
    /// K-quant weights that the hand-written K-quant decode GEMM serves (<see cref="UsesNativeKQuantDecode"/>) leave the batches past the
    /// matvec to it, the dual gate / up form included (two K-quant GEMM launches and the activation product): decode steps at 16
    /// sequences (CUDA, GPU ms) Qwen3-8B 9.87 → 8.35, Qwen3.8 27B 35.75 → 30.05, Gemma 4 31B 43.64 → 38.12 (benchmarks.md §77).
    /// Block-scaled E4M3 weights in the hand-written FP8 GEMM's row groups (<see cref="UsesNativeFp8Decode"/>) likewise leave batches from
    /// <see cref="NativeFp8DecodeMinRows"/> rows to its decode form, which then also takes the dual gate / up pair with the epilogue in
    /// its store: Qwen3-8B-FP8 gate / up at 16 rows 139 → 131 µs per layer, decode step at 16 sequences 12.57 → 12.28 ms (RTX PRO 4500,
    /// benchmarks.md §84).
    /// </remarks>
    private long SkinnyMaxRowsFor(long n, TensorRef w) => DiagnosticSwitches.SkinnyGemmMaxRows
        ?? (UsesNativeKQuantDecode(w.Type) ? Math.Min(MatvecMaxRows, SkinnyRowsFor(n, w.Type))
            : UsesNativeFp8Decode(w.Type) ? Math.Min(NativeFp8DecodeMinRows - 1, SkinnyRowsFor(n, w.Type))
            : UsesNativeFp4(w.Buffer.Weight, w.Type) ? Math.Min(NativeFp4MinRows - 1, SkinnyRowsFor(n, w.Type)) : SkinnyRowsFor(n, w.Type));

    /// <summary>
    /// True when the hand-written FP8 GEMM's decode form takes batches from <see cref="NativeFp8DecodeMinRows"/> rows of
    /// <paramref name="type"/> weights (the grouped E4M3 layout of <see cref="WeightRepack.Fp8B128Grouped"/>, the feature, its decode form
    /// on), so the skinny GEMM leaves those batches to it.
    /// </summary>
    private bool UsesNativeFp8Decode(DataType type)
        => type == ShaderTypes.F8E4M3_B128G && NativeGemmFp8 && NativeFp8DecodeColumns != NativeFp8Tile && DiagnosticSwitches.NativeGemmMinRows is null;

    /// <summary>The skinny GEMM's largest row count for <paramref name="n"/> outputs by width and type alone (see <see cref="SkinnyMaxRowsFor"/>).</summary>
    private static long SkinnyRowsFor(long n, DataType type)
        => n >= 4096 ? SkinnyMaxRows : n >= 1024 || (n >= 256 && (type == DataType.F16 || type == DataType.BF16)) ? 8 : 0;

    /// <summary>
    /// Subgroups a skinny GEMM launch aims for in total: below this, workgroups get 8 subgroups instead of 4, which keeps
    /// enough weight loads in flight when there are few output rows (Blackwell, FP8 [17408→5120] at 4-16 rows: 70-80 µs
    /// with 8 subgroups vs 84-92 µs with 4).
    /// </summary>
    private const long SkinnyTargetSubgroups = 1536;

    /// <summary>
    /// Output rows from which a single (not dual) skinny GEMM gives each workgroup two weight fragments (32 rows) instead of
    /// one: below, one fragment per workgroup doubles the grid (Blackwell, FP8 at 16 rows: [17408→5120] 80 vs 95 µs,
    /// [5120→6144] 31 vs 39 µs); from here the grid is large anyway and two fragments share the staged activations
    /// ([5120→12288] 56 vs 64 µs, [5120→10240] 46 vs 51 µs).
    /// </summary>
    private const long SkinnyTwoFragmentMinN = 10240;

    /// <summary>
    /// Shared memory the skinny GEMM's staged slices may use, at most the device's limit: 64-value K blocks with 8 subgroups
    /// need 37 KB.
    /// </summary>
    private long SkinnySharedBytes => Math.Min(_opt.MaxSharedMemory, 48 * 1024);

    /// <summary>
    /// Token fragments (16 rows each) of the skinny GEMM variants; each serves rows up to 16 x its count (2 and 4 are only
    /// reached with a larger <c>SHARPLIGHT_SKINNY_MAX_ROWS</c>).
    /// </summary>
    private static readonly int[] s_skinnyTokenFragments = [1, 2, 4];

    /// <summary>
    /// True when the skinny tensor-core GEMM (<c>matmul_skinny.slang</c>) can serve the small batches of a matmul with
    /// weights of this plan (for formats with an integer-dot matvec, the rows above its range): the f16 tensor-core path is
    /// usable (<see cref="MatMulPlan.Coop"/>, which needs <see cref="DeviceFeatures.MatrixF16"/>, <see cref="DeviceFeatures.Float16"/> and 32-wide subgroups) and K splits into
    /// 32-value blocks. Weights are decoded to f16 as in gemm_cm2, so every format gemm_cm2 reads works here too.
    /// </summary>
    private static bool UseSkinnyGemm(MatMulPlan p) => DiagnosticSwitches.SkinnyGemm && p.Coop && !p.SplitHalf && p.K % 32 == 0;

    /// <summary>
    /// True when <paramref name="rows"/> activation rows are in the skinny GEMM's range for <paramref name="n"/> output rows,
    /// starting at <paramref name="minRows"/>.
    /// </summary>
    private bool InSkinnyRange(long rows, long n, TensorRef w, long minRows) => rows >= minRows && rows <= SkinnyMaxRowsFor(n, w);

    /// <summary>
    /// Smallest row count for which the skinny GEMM reads an f16 copy of x (shared with the matmul's siblings) rather than
    /// converting the f32 rows while staging. Every workgroup re-reads x, about T / 8 of the weight bytes in f32, so the copy
    /// pays from 2 rows (Blackwell, FP8 [17408→5120] at 2-4 rows: 60 µs with the copy vs 75 µs from f32 rows).
    /// <c>SHARPLIGHT_SKINNY_X16=0</c> reads f32 rows at every row count.
    /// </summary>
    private long SkinnyHalfMinRows => DiagnosticSwitches.SkinnyGemmHalfActivations == false ? long.MaxValue : SkinnyMinRows;

    /// <summary>
    /// Emits the skinny GEMM launches of a matmul (or of a dual matmul when <paramref name="weights"/> holds two matrices and
    /// <paramref name="compile"/> builds the kernel from a source with the <c>epi2</c> epilogue), conditioned on the row count
    /// being in the skinny range from <paramref name="minRows"/> (2, or above the int-dot matvec range): one reading f32 x
    /// below <see cref="SkinnyHalfMinRows"/>, one reading <paramref name="half"/>
    /// (an f16 copy of x covering its rows) or, when that is null, the shared f16 copy of <paramref name="source"/>'s rows. Block-scaled
    /// E4M3 weights of the hand-written FP8 GEMM (<see cref="SkinnyFp8Decode"/>; a pair with <paramref name="cudaEpilogue"/>, the CUDA C++ form of
    /// its epilogue) run those rows on the FP8 decode GEMM over E4M3 rows of x instead.
    /// </summary>
    private void EmitSkinnyGemm(long minRows, string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead, TensorRef[] weights,
        TensorRef y, long n, long k, Dictionary<string, string> baseMacros, Func<Dictionary<string, string>, CompiledKernel> compile, TensorRef? half = null,
        MatMulEpilogueCode? epilogue = null, string? cudaEpilogue = null)
    {
        if (epilogue is not null)
        {
            // The matmul's epilogue in the store: the launches write the group's output.
            label += epilogue.Label;
            nodes = [.. nodes, .. epilogue.Group];
            y = epilogue.Output;
            compile = macros => MatMulEpilogueKernel(epilogue, "gemm_sk", macros);
        }

        long rowsMax = x.Shape[0] * rowsPerLead;
        long maxRows = Math.Min(SkinnyMaxRowsFor(n, weights[0]), rowsMax);
        if (epilogue is null && SkinnyFp8Decode(weights, n, k, cudaEpilogue, maxRows) && minRows <= maxRows)
        {
            var quantized = QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, minRows, maxRows, ActivationCode.Fp8);
            if (DenseScaleCapacityOf(quantized) > 0)
            {
                EmitSkinnyFp8Decode(label, nodes, quantized, x, rowsPerLead, weights, y, n, k, baseMacros, cudaEpilogue, minRows, maxRows);
                return;
            }
        }

        long halfMin = Math.Max(minRows, SkinnyHalfMinRows);
        if (minRows < halfMin && minRows <= maxRows)
        {
            EmitSkinnyLaunch(label, nodes, x, rowsPerLead, x, xStride, false, minRows, Math.Min(maxRows, halfMin - 1), weights, y, n, k, baseMacros, compile,
                epilogue);
        }

        if (halfMin <= maxRows)
        {
            var activations = half ?? QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, halfMin, maxRows, ActivationCode.F16);
            EmitSkinnyLaunch(label, nodes, x, rowsPerLead, activations, k, true, halfMin, maxRows, weights, y, n, k, baseMacros, compile, epilogue);
        }
    }

    /// <summary>One skinny GEMM launch for <paramref name="minRows"/> to <paramref name="maxRows"/> rows, with a variant per token-fragment count.</summary>
    private void EmitSkinnyLaunch(string label, Node[] nodes, TensorRef x, long rowsPerLead, TensorRef activations, long activationStride, bool half,
        long minRows, long maxRows, TensorRef[] weights, TensorRef y, long n, long k, Dictionary<string, string> baseMacros,
        Func<Dictionary<string, string>, CompiledKernel> compile, MatMulEpilogueCode? epilogue = null)
    {
        Func<Bindings, long> rows = b => Rows(b, x) * rowsPerLead;
        var variants = new List<KernelVariant>();
        long previous = minRows - 1;
        foreach (int fm in s_skinnyTokenFragments)
        {
            long bucketMax = Math.Min(16L * fm, maxRows);
            if (bucketMax <= previous)
            {
                continue;
            }

            bool direct = UseDirectSkinny(weights[0].Type, half, fm, k);
            var (fn, sg, bk) = SkinnyConfig(n, k, fm, weights.Length, SkinnySharedBytes, direct, direct && DirectSkinnyWide(weights[0].Type, weights.Length, k));
            var macros = new Dictionary<string, string>(baseMacros)
            {
                ["X_STRIDE"] = activationStride.ToString(CultureInfo.InvariantCulture),
                ["X_F16"] = half ? "1" : "0",
                ["SK_FM"] = fm.ToString(CultureInfo.InvariantCulture),
                ["SK_FN"] = fn.ToString(CultureInfo.InvariantCulture),
                ["SK_SG"] = sg.ToString(CultureInfo.InvariantCulture),
                ["SK_BK"] = bk.ToString(CultureInfo.InvariantCulture),
                ["SK_DIRECT"] = direct ? "1" : "0",
            };
            foreach (var (name, value) in DiagnosticSwitches.GemmExtraMacros)
            {
                macros[name] = value;
            }

            if (half)
            {
                WithRangeScales(macros, activations);
            }

            long low = previous;
            long high = bucketMax;
            int rowsPerWorkgroup = fn * 16;
            variants.Add(new KernelVariant(b => rows(b) > low && rows(b) <= high, compile(macros), _ => new Grid(Grid.Div(n, rowsPerWorkgroup))));
            previous = bucketMax;
        }

        Emit($"{label} skinny{(half ? "" : " f32")}", nodes, variants,
            [Pointer(activations), .. weights.Select(Pointer), Pointer(y), .. MatMulEpilogueArgs(epilogue), TokenArg(x, rowsPerLead)],
            [activations, .. weights, .. epilogue?.Args ?? []], [y]);
    }

    /// <summary>
    /// True when the skinny GEMM launch for <paramref name="fm"/> token fragments loads its operands straight into the fragment
    /// registers (<c>SK_DIRECT</c> in <c>matmul_skinny.slang</c>): the device's fragments have the MMA element layout
    /// (<see cref="DeviceFeatures.MatrixMmaLayout"/>), one token fragment (up to 16 rows) reading the f16 copy of x, K divisible
    /// by 64. Blackwell, FP8 at 16 rows: [5120→17408]x2 gate/up 141 → 127 µs, [17408→5120] 83 → 70 µs (with the aligned FP8
    /// layout). Without the feature, or with <c>SHARPLIGHT_SKINNY_DIRECT=0</c>, the operands are staged in shared memory.
    /// Only for <see cref="s_directSkinnyFormats"/>.
    /// </summary>
    private bool UseDirectSkinny(DataType type, bool half, int fm, long k)
        => DiagnosticSwitches.SkinnyGemmDirect && _opt.Has(DeviceFeatures.MatrixMmaLayout) && s_directSkinnyFormats.Contains(type) && half && fm == 1
           && k % 64 == 0;

    /// <summary>
    /// Weight formats the direct skinny GEMM serves: those it reads faster than the staged path (Blackwell, 16 rows: FP8
    /// [17408→5120] 84 → 72 µs, Q8_0 80 → 67 µs). f16 / bf16 weights already stream near bandwidth when staged (no gain),
    /// and the K-quants' decode is not tuned for it; they keep the staged path and its rounding.
    /// </summary>
    private static readonly HashSet<DataType> s_directSkinnyFormats =
        [DataType.F8E4M3_B128, DataType.F8E4M3_B32, ShaderTypes.F8E4M3_B128R, ShaderTypes.F8E4M3_B128G, ShaderTypes.F8E4M3_B32R, DataType.Q8_0, ShaderTypes.Q8_0R, ShaderTypes.MXFP4R];

    /// <summary>
    /// True when the direct skinny GEMM splits K over 16 subgroups instead of 8: from 96 64-value K blocks, 64 for the dual gate / up
    /// form (<paramref name="matrices"/> 2). Each workgroup then reads a 1 KB stripe of its 16 weight rows per step instead of 512 bytes, and the dual
    /// form, whose two B fragments per subgroup leave room for one 8-subgroup workgroup per SM, keeps twice the warps resident. RTX 4090
    /// (Vulkan, 16 rows, minimum over 300 launches with 4 weight copies), 8 → 16 subgroups: FP8 [17408→5120] 166 → 128 µs (Q8_0 154 →
    /// 123), [25600→5120] 245 → 195, [12288→4096] 75 → 67, [6144→5120] 49 → 42; dual FP8 [5120→17408]x2 265 → 208 (Q8_0 248 → 209),
    /// [4096→12288]x2 139 → 119; the same at 2-8 rows. Shorter K gains nothing or loses: [5120→4096] 28 → 30 µs, dual [2048→8192]x2
    /// 44 → 45. This changes the order in which those products' K partials are summed. Not for the dual form of FP8 weights where the
    /// target compiles CUDA C++: its registers do not fit 512 threads per block, and capping them (<c>__launch_bounds__(512, 1)</c>)
    /// made the Qwen3-14B-FP8 steps at 2-8 rows slower (RTX 4090, 18.1 → 20.5 ms). From <see cref="DirectSkinnyWideMaxUnits"/>
    /// compute units only the dual form of the non-FP8 formats (Q8_0, MXFP4R): on the RTX PRO 6000 (188 SMs, 300 W cap) 16 subgroups
    /// made the Qwen3.8-27B decode steps slower for the single matrices (Q8_0 at 12 / 16 rows +1.2 % on Vulkan, +0.5 to +1.6 % on
    /// CUDA) and for the FP8 dual form (Vulkan, 2-16 rows +0.6 to +1.4 %), while the Q8_0 dual form gained 5-6 % on CUDA (12 / 16
    /// rows, 25.26 → 23.66 ms) and was neutral on Vulkan (benchmarks section 127).
    /// </summary>
    private bool DirectSkinnyWide(DataType type, int matrices, long k)
        => k / 64 >= (matrices > 1 ? 64 : 96) && !(matrices > 1 && IsFp8Weight(type) && _compiler.CompilesCuda(_opt.Target))
           && (_opt.ComputeUnits < DirectSkinnyWideMaxUnits || (matrices > 1 && !IsFp8Weight(type)));

    /// <summary>
    /// Compute units from which the direct skinny GEMM keeps 8 subgroups for long K except in the non-FP8 dual form
    /// (<see cref="DirectSkinnyWide"/>): 16 gained on every long-K shape at 128 SMs (RTX 4090), at 188 (RTX PRO 6000 Blackwell)
    /// only there. 0 (unknown) keeps the 128-SM rule.
    /// </summary>
    private const int DirectSkinnyWideMaxUnits = 160;

    /// <summary>The block-scaled E4M3 formats of the direct skinny GEMM (<see cref="s_directSkinnyFormats"/>).</summary>
    private static bool IsFp8Weight(DataType type)
        => type == DataType.F8E4M3_B128 || type == DataType.F8E4M3_B32 || type == ShaderTypes.F8E4M3_B128R || type == ShaderTypes.F8E4M3_B128G
           || type == ShaderTypes.F8E4M3_B32R;

    /// <summary>
    /// Skinny GEMM configuration for <paramref name="fm"/> token fragments: weight fragments per workgroup, subgroups splitting
    /// K inside the workgroup and the K block. One weight fragment per workgroup except for wide single matrices, more
    /// subgroups when there are few workgroups, so the launch keeps enough loads in flight; never more subgroups than K blocks.
    /// The K block shrinks (then the subgroups halve) until the staged slices fit <paramref name="sharedBytes"/>. With
    /// <paramref name="direct"/>, one fragment and 8 subgroups, 16 with <paramref name="wide"/> (the K block is not used).
    /// </summary>
    private static (int Fn, int Sg, int Bk) SkinnyConfig(long n, long k, int fm, int matrices, long sharedBytes, bool direct, bool wide = false)
    {
        int bk = k % 64 == 0 ? 64 : 32;
        int fn = matrices > 1 || fm > 2 || n < SkinnyTwoFragmentMinN ? 1 : 2;
        long workgroups = (n + fn * 16 - 1) / (fn * 16);
        int sg = 4;
        if (direct)
        {
            // The direct path keeps no slices in shared memory: one fragment, and 8 subgroups (the best or within 3 % of the best
            // of 2-8 for every 27B shape at 4 and 16 rows, Blackwell), or 16 with <paramref name="wide"/> (long K, depending on the compute units, see DirectSkinnyWide).
            fn = 1;
            sg = (int)Math.Clamp(k / 64, 1, wide ? 16 : 8);
        }

        while (!direct && sg < 8 && workgroups * sg < SkinnyTargetSubgroups && k / bk >= sg * 4)
        {
            sg *= 2;
        }

        if (DiagnosticSwitches.SkinnyGemmConfig is { Length: 3 } forced)
        {
            (fn, sg, bk) = (forced[0], forced[1], k % forced[2] == 0 ? forced[2] : 32);
        }

        // Shared memory: every subgroup stages fm + fn * matrices fragments of 16 rows x (bk + 8) halves (the direct path only
        // keeps the layout probe and the final reduction there).
        while (!direct && sg * (fm + fn * matrices) * 16 * (bk + 8) * 2 > sharedBytes)
        {
            if (bk > 32)
            {
                bk = 32;
            }
            else if (sg > 2)
            {
                sg /= 2;
            }
            else
            {
                break;
            }
        }

        return (fn, sg, bk);
    }
}
