using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Threads per block of <c>gemm_kq_native.cu</c> (2 x 4 warps).</summary>
    private const int NativeKQuantThreads = 256;

    /// <summary>Weight rows per block of <c>gemm_kq_native.cu</c> (and per workgroup of <c>gemm_kq.slang</c>, the cooperative-matrix form).</summary>
    internal const int NativeKQuantColumns = 64;

    /// <summary>Largest batch the hand-written K-quant decode GEMM serves (one token tile of 64 rows).</summary>
    private const long NativeKQuantMaxRows = 64;

    /// <summary>
    /// Largest batch the hand-written K-quant decode GEMM serves for [<paramref name="n"/>, <paramref name="k"/>] weights of
    /// <paramref name="type"/>: <see cref="NativeKQuantMaxRows"/>, or the row below the int8 GEMMs' first (<see cref="MmqMinRowsFor"/>) where
    /// those start earlier (Q4Z_G32 and Q4Z_G128 on Blackwell from 33 rows, <see cref="NativeQ4zMinRows"/>, #1652, #1943), so that the K-quant GEMM's single,
    /// multi-output and dual forms leave those rows to the int8 GEMM's.
    /// </summary>
    private long NativeKQuantMaxRowsFor(DataType type, long n, long k)
        => NativeMmqByDefault(type, n, k) ? Math.Clamp(MmqMinRowsFor(type, n, k) - 1, 0, NativeKQuantMaxRows) : NativeKQuantMaxRows;

    /// <summary>
    /// Fewest rows the hand-written K-quant decode GEMM serves (<c>SHARPLIGHT_NATIVE_KQ_MIN_ROWS</c>): from the first batch past the matvec.
    /// </summary>
    private static long NativeKQuantMinRows => DiagnosticSwitches.NativeKQuantMinRows ?? MatvecMaxRows + 1;

    /// <summary>
    /// Fewest rows the hand-written K-quant decode GEMM serves in place of the skinny GEMM, where the int-dot matvec leaves the rows from 5 to it
    /// (<see cref="KQuantSkinnyFromFiveRows"/>; <c>SHARPLIGHT_NATIVE_KQ_MIN_ROWS</c> of 9 or more keeps the skinny GEMM there).
    /// </summary>
    private static long NativeKQuantSkinnyMinRows => DiagnosticSwitches.NativeKQuantMinRows ?? CudaKQuantIntDotMaxRows + 1;

    /// <summary>
    /// The rows from <paramref name="skinnyMin"/> up to the skinny GEMM's range (at most <see cref="MatvecMaxRows"/>) that the hand-written
    /// K-quant decode GEMM (<c>gemm_kq_native.cu</c>) takes instead of the skinny GEMM for [<paramref name="n"/>, <paramref name="k"/>] weights of
    /// <paramref name="type"/>, or null: CUDA C++ compiles whose int-dot matvec stops at 4 rows (not row-invariant rows; on Ada the matvec stops there only where this GEMM applies, #601) and whose
    /// skinny GEMM reads the f16 copy of x. On the 82-SM RTX PRO 4500 its 16-row tile at 5-8 rows costs what it costs at 9 rows, and the skinny
    /// GEMM 25 % more per decode step (Qwen3-8B Q4_K_M at 8 rows 9.99 ms against 7.82 ms at 9, #599, benchmarks §276).
    /// No SM-count gate: on the 188-SM RTX PRO 6000 it still beats the skinny GEMM at every row of 5-8 (Qwen3-8B Q4_K_M at 8 rows 6.27 against
    /// 7.19 ms, Gemma 4 31B -15 %; #600, benchmarks §276.1).
    /// </summary>
    private (long Min, long Max)? NativeKQuantSkinnyRange(DataType type, long n, long k, long skinnyMin)
    {
        // All of the skinny GEMM's rows or none: the callers drop its whole range (SHARPLIGHT_NATIVE_KQ_MIN_ROWS of 6-8 or a
        // SHARPLIGHT_SKINNY_MAX_ROWS above 8 keep the skinny GEMM).
        long min = Math.Max(skinnyMin, NativeKQuantSkinnyMinRows);
        // SkinnyMaxRowsFor of formats the K-quant decode GEMM takes (UsesNativeKQuantDecode below).
        long max = DiagnosticSwitches.SkinnyGemmMaxRows ?? Math.Min(MatvecMaxRows, SkinnyRowsFor(n, type));
        if (min != skinnyMin || min > max || max > MatvecMaxRows || min > MatvecMaxRows || !_compiler.CompilesCuda(_opt.Target) || CoopKQuantDecode || !UsesNativeKQuantDecode(type)
            || min <= InvariantRows || Math.Max(SkinnyMinRows, SkinnyHalfMinRows) > min || k % 256 != 0 || n < NativeKQuantColumns
            || !KQuantDecodeFits(NativeKQuantBlockBytes(type), k))
        {
            return null;
        }

        return (min, max);
    }

    /// <summary>
    /// The hand-written K-quant decode GEMM for the rows of <see cref="NativeKQuantSkinnyRange"/> of a single matmul (no epilogue: K-quant
    /// weights with an int-dot matvec keep theirs as its own launch), reading the shared f16 copy of x <paramref name="half"/>.
    /// Returns the batches it serves, or null when it does not apply (the skinny GEMM then serves them).
    /// </summary>
    private Func<Bindings, bool>? EmitNativeKQuantSkinnyGemm(MatMulPlan p, TensorRef? half, long skinnyMin)
    {
        if (half is null || NativeKQuantSkinnyRange(p.W.Type, p.N, p.K, skinnyMin) is not { } range)
        {
            return null;
        }

        var macros = new Dictionary<string, string>(p.Macros)
        {
            ["X_F16"] = "1",
            ["X_STRIDE"] = p.K.ToString(CultureInfo.InvariantCulture),
        };
        var plan = new MatMulPlan
        {
            Node = p.Node,
            X = p.X,
            W = p.W,
            Y = p.Y,
            N = p.N,
            K = p.K,
            XStride = p.XStride,
            RowsPerLead = p.RowsPerLead,
            Macros = macros,
            Coop = p.Coop,
            WorkgroupMatrix = p.WorkgroupMatrix,
            SplitRows = p.SplitRows,
        };
        return EmitNativeKQuantDecodeGemm(plan, half, null, _ => true, range.Min, range.Max);
    }

    /// <summary>
    /// Bytes of 256 values of a format the hand-written decode GEMM reads (0: not one of them): the K-quant blocks, and on the CUDA C++ kernel
    /// (not the cooperative-matrix one) two Q4Z_G128 blocks of GPTQ / AWQ int4 weights (#1448) or eight Q4Z_G32 blocks (AWQ / compressed-tensors
    /// int4, #1652; <c>SHARPLIGHT_NATIVE_KQ_Q4Z=0</c> keeps both on gemm_cm2, the skinny GEMM and the int-dot matvec). Q4Z_G32 on the RTX PRO 6000,
    /// Qwen3.8-27B-AWQ-INT4 decode steps: 8 rows 21.1 → 16.9 ms, 16 rows 27.2 → 18.5-19.0, 32 rows 40.6 → 26.5-27.0 (docs/benchmarks/1652.md).
    /// Q4Z_G128: Qwen3-30B-A3B-GPTQ-Int4 on the RTX 4090, q / k / v + o per layer: 16 rows ~45 → 19.4 µs, 64 rows ~46.5 → 34.4 µs;
    /// decode steps at 16 / 64 sequences 10.45 → 9.71 / 18.36 → 17.22 GPU ms (docs/benchmarks/1448.md).
    /// </summary>
    private int NativeKQuantBlockBytes(DataType type)
        => type == DataType.Q4_K ? 144 : type == DataType.Q5_K ? 176 : type == DataType.Q6_K ? 210
            : DiagnosticSwitches.NativeKQuantQ4z && !CoopKQuantDecode
                ? (type == DataType.Q4Z_G128 ? 136 : type == DataType.Q4Z_G32 ? 160 : type == ShaderTypes.Q4Z_G32C ? WeightRepacker.Q4zCompactBlockBytes : 0) : 0;

    /// <summary>The <c>KQ_FMT</c> id of a format of <c>gemm_kq_native.cu</c>.</summary>
    private static int NativeKQuantFormat(DataType type)
        => type == DataType.Q4_K ? 4 : type == DataType.Q5_K ? 5 : type == DataType.Q4Z_G128 ? 62 : type == DataType.Q4Z_G32 ? 61 : type == ShaderTypes.Q4Z_G32C ? 161 : 6;

    /// <summary>
    /// Dynamic shared memory of one stage of <c>gemm_kq_native.cu</c>: <paramref name="tileRows"/> activation rows of 256 f16 values and
    /// the 16-byte windows of <paramref name="columns"/> weight rows' blocks (the block itself when every block starts 16-byte aligned, else
    /// 12 bytes more for 4-byte aligned blocks, 14 for Q6_K's 2-byte aligned ones; <c>KQ_WCH</c>).
    /// </summary>
    private static int NativeKQuantStageBytes(int tileRows, int blockBytes, long k, int columns = NativeKQuantColumns)
        => tileRows * 512 + columns * NativeKQuantWindowChunks(blockBytes, blockBytes, k) * 16;

    /// <summary>
    /// 16-byte chunks of one weight row's window of <paramref name="windowBytes"/> (one or two blocks of <paramref name="blockBytes"/>) for K =
    /// <paramref name="k"/> (<c>KQ_WCH</c>): the window itself when every window starts 16-byte aligned, else plus the up to 12 bytes before a
    /// 4-byte aligned window (Q4Z_G128, Q4Z_G32C) or 14 before Q6_K's 2-byte aligned one.
    /// </summary>
    private static int NativeKQuantWindowChunks(int windowBytes, int blockBytes, long k)
    {
        bool aligned = windowBytes % 16 == 0 && k / 256 * blockBytes % 16 == 0;
        return aligned ? windowBytes / 16 : (windowBytes + (windowBytes % 4 == 0 ? 12 : 14) + 15) / 16;
    }

    /// <summary>
    /// Stages of <c>gemm_kq_native.cu</c>'s copy ring for tiles of <paramref name="columns"/> weight rows: as many as fit the device's shared
    /// memory (2 to 4), at most 96 KiB so that the L1 cache keeps some room; 0 or 1 when two do not fit.
    /// </summary>
    private int NativeKQuantStages(int tileRows, int blockBytes, long k, int columns = NativeKQuantColumns)
    {
        int stage = NativeKQuantStageBytes(tileRows, blockBytes, k, columns);
        return (int)Math.Clamp(NativeKQuantSharedLimit / stage, 0, 4);
    }

    /// <summary>Dynamic shared memory the hand-written K-quant decode GEMM may take: the device's, at most 96 KiB.</summary>
    private long NativeKQuantSharedLimit => Math.Min(_opt.MaxSharedMemory, 96L * 1024);

    /// <summary>
    /// True when <paramref name="type"/> weights with K = <paramref name="k"/> may be copied in superblock pairs (<c>KQ_SS</c> 2, #2055): the Q4Z
    /// formats with K a multiple of 512 (<c>SHARPLIGHT_NATIVE_KQ_PAIRS=0</c>: never). Their K splits always cut at pairs (<c>KQ_SU</c>).
    /// Not the group-32 formats (Q4Z_G32, Q4Z_G32C) on compute capability 12.x (<see cref="KQuantPairsKeepTiling"/>, #2851): bench/s77_kq on
    /// the RTX PRO 6000 at 16 rows, same tiles, sustained µs single windows → pairs: Qwen3.8-27B down [17408 → 5120] split 2 43.4 → 46.1
    /// (Q4Z_G32C) and 43.6 → 48.0 (Q4Z_G32), dual gate / up [5120 → 17408] x 2 on 64-row tiles 82.4 → 88.2 (Q4Z_G32C), Qwen3-8B's
    /// [4096 → 12288] x 2 54.2 → 59.5 / 56.0 → 61.6; Q4Z_G128 gains a little (down 40.5 → 39.4, dual 51.1 → 50.4) and keeps them.
    /// </summary>
    private bool NativeKQuantPairs(DataType type, long k)
        => DiagnosticSwitches.NativeKQuantPairs && (type == DataType.Q4Z_G128 || type == DataType.Q4Z_G32 || type == ShaderTypes.Q4Z_G32C) && k % 512 == 0
           && !(KQuantPairsKeepTiling && type != DataType.Q4Z_G128);

    /// <summary>
    /// CUDA compute capability 12.x (Blackwell workstation / desktop, <see cref="DeepKBlackwell"/>): the pair form only where the single
    /// windows' tiling fits it, instead of choosing the tile among those the pair ring fits (#2851). There one round of 256-row tiles (whose
    /// ring holds no pairs) beats three rounds of 64-row tiles with pairs: bench/s77_kq on the RTX PRO 6000 (188 SMs, 300 W cap), 16 rows,
    /// dual gate / up sustained µs: Qwen3.8-27B [5120 → 17408] x 2 Q4Z_G32C 78.3 vs 88.2; Qwen3-8B [4096 → 12288] x 2 Q4Z_G128 45.2 vs 50.4,
    /// Q4Z_G32C 46.7 vs 59.5, Q4Z_G32 45.8 vs 61.6. On the RTX 4090 the 64-row tiles with pairs win (#2055: 60.2-61.6 vs 70.2; #2430).
    /// The RTX 5090 (also 12.x) is not measured.
    /// </summary>
    private bool KQuantPairsKeepTiling => DeepKBlackwell;

    /// <summary>Superblocks a block of the pair form streams at least (#2430): shallower blocks keep single windows.</summary>
    private const long NativeKQuantPairMinSteps = 16;

    /// <summary>
    /// The pair form's ring for tiles of <paramref name="tileRows"/> token rows and <paramref name="columns"/> weight rows: two pair stages of
    /// weights (one contiguous <c>2 blockBytes</c> window per row) and 2 or 3 activation stages, within <see cref="NativeKQuantSharedLimit"/>;
    /// null when two of each do not fit. bench/s77_kq on the RTX 4090, Qwen3-8B-AWQ at 16 rows, sustained µs (x / weight stages): dual gate / up
    /// 61.2 (2 / 2), 61.0 (3 / 2), 63.0 (3 / 3); [4096 → 12288] 33.5, 33.3, 36.0; down [12288 → 4096] split 2 33.1 (2 / 2), 34.2 (3 / 3): a
    /// deeper weight ring is slower.
    /// </summary>
    private (int XStages, int Bytes)? NativeKQuantPairRing(int tileRows, int blockBytes, long k, int columns)
    {
        int xBytes = tileRows * 512, wBytes = columns * NativeKQuantWindowChunks(2 * blockBytes, blockBytes, k) * 16;
        long left = NativeKQuantSharedLimit - 2L * wBytes;
        int xStages = (int)Math.Min(3, Math.Max(0, left) / xBytes);
        return xStages >= 2 ? (xStages, xStages * xBytes + 2 * wBytes) : null;
    }

    /// <summary>
    /// Weight rows per block (64, 128 or 256: <c>KQ_FN</c>) and K split of <c>gemm_kq_native.cu</c> for <paramref name="weightRows"/> weight
    /// rows (the dual form's interleaved rows of both matrices) in <paramref name="tokenTiles"/> token tiles of <paramref name="tileRows"/>
    /// rows over <paramref name="steps"/> superblocks (#2191). One block per SM streams its tile, so a second round of blocks costs about a
    /// round however few blocks it holds, and blocks that each stream more weight rows spend less power per byte at the 300 W cap of the RTX
    /// PRO 6000 (one activation fragment from shared memory feeds two or four MMAs, the activations are copied once per 128 or 256 weight
    /// rows). So the rule takes the smallest K split, then the narrowest tile, whose grid fills at least half the SMs in one round, then
    /// the largest split of that tile still in one round (#2375); failing that, 64-row tiles with <see cref="NativeKQuantSplit"/>. Tiles must not straddle a multi-output member (<paramref name="memberEnds"/>)
    /// and need two stages of shared memory. <paramref name="split"/> fixes the split (the dual form's: its matrices' own launches', so
    /// that its sums equal theirs bit for bit). <paramref name="pairs"/>: the weights may be copied in superblock pairs (<see cref="NativeKQuantPairs"/>).
    /// bench/s77_kq on the RTX PRO 6000 (188 SMs), 16 rows, sustained µs, Q4Z_G32 Qwen3.8-27B:
    /// [5120 → 16384] 48.9 → 38.2 (128-row tiles, 128 blocks), [5120 → 14336] 43.4 (split 2) → 35.8 (128-row tiles), dual gate / up
    /// [5120 → 17408] x 2 86.0 → 79.6 (256-row tiles); Q4Z_G128 / Q4_K / Q6_K [4096 → 12288] 29.8 / 31.5 / 29.8 → 24.2 / 24.3 / 24.4;
    /// 32 rows Q4Z_G32 [5120 → 16384] 64.5 → 57.3. <c>SHARPLIGHT_NATIVE_KQ_COLUMNS</c> forces the tile, <c>=64</c> the rule before #2191.
    /// </summary>
    private (int Columns, int Split, bool Pairs) NativeKQuantTiling(long weightRows, long tokenTiles, int tileRows, long steps, int blockBytes, long k,
        IReadOnlyList<long> memberEnds, bool multi, bool pairs, int? split = null)
    {
        // The pair form (#2055) where it fits the tiles the rule picks among those it fits and that grid fills the SMs: on the RTX 4090
        // the dual gate / up of Qwen3-8B-AWQ at 16 rows runs 70.7 µs on one round of 256-row tiles (the pair form does not fit them),
        // 61 µs in three rounds of 64-row tiles with pairs. Grids of fewer blocks than SMs keep single windows: [4096 → 4096] (64 blocks)
        // 13.9 µs, 14.5 with pairs. Nor do blocks of fewer than 16 superblocks (#2430): o [4096 → 4096] at split 2 (8 per block, 128 blocks)
        // 13.8 → 14.4 µs with pairs in Q4Z_G32C, 14.8 → 15.0 in Q4Z_G32, 12.9 → 13.0 in Q4Z_G128.
        // Compute capability 12.x (#2851): the tile the single windows take, with pairs only where their ring fits it.
        if (pairs && !CoopKQuantDecode && NativeKQuantPairRing(tileRows, blockBytes, k, NativeKQuantColumns) is not null)
        {
            var (columns, s) = NativeKQuantTiling(weightRows, tokenTiles, tileRows, steps, memberEnds, multi,
                c => KQuantPairsKeepTiling ? NativeKQuantStages(tileRows, blockBytes, k, c) >= 2 : NativeKQuantPairRing(tileRows, blockBytes, k, c) is not null, split);
            if (NativeKQuantPairRing(tileRows, blockBytes, k, columns) is not null && Grid.Div(weightRows, columns) * tokenTiles * s >= Math.Max(1, _opt.ComputeUnits)
                && steps >= NativeKQuantPairMinSteps * s)
            {
                return (columns, s, true);
            }
        }

        var (c1, s1) = NativeKQuantTiling(weightRows, tokenTiles, tileRows, steps, memberEnds, multi,
            c => NativeKQuantStages(tileRows, blockBytes, k, c) >= 2, split);
        return (c1, s1, false);
    }

    /// <summary>
    /// <see cref="NativeKQuantTiling(long, long, int, long, int, long, IReadOnlyList{long}, bool, bool, int?)"/> among the weight tiles whose ring
    /// <paramref name="ringFits"/>.
    /// </summary>
    private (int Columns, int Split) NativeKQuantTiling(long weightRows, long tokenTiles, int tileRows, long steps, IReadOnlyList<long> memberEnds,
        bool multi, Func<int, bool> ringFits, int? split)
    {
        bool Fits(int columns) => weightRows >= columns && memberEnds.All(end => end % columns == 0) && ringFits(columns);
        int Tiles64Split() => split ?? NativeKQuantSplit(Grid.Div(weightRows, NativeKQuantColumns * CoopKQuantWeightTiles(multi)) * tokenTiles, steps, tileRows);
        if (CoopKQuantDecode)
        {
            return (NativeKQuantColumns, Tiles64Split());
        }

        if (DiagnosticSwitches.NativeKQuantColumns is { } forced)
        {
            int columns = forced is 128 or 256 && Fits(forced) ? forced : NativeKQuantColumns;
            return (columns, split ?? (columns == NativeKQuantColumns ? Tiles64Split() : 1));
        }

        if (_opt.CrossWorkgroupFences && DiagnosticSwitches.NativeKQuantSplit is null
            && NativeKQuantOneRoundTiling(weightRows, tokenTiles, Math.Max(1, _opt.ComputeUnits), (int)Math.Max(1, Math.Min(4, steps / 2)), Fits, split) is { } tiling)
        {
            return tiling;
        }

        return (NativeKQuantColumns, Tiles64Split());
    }

    /// <summary>
    /// The core of <see cref="NativeKQuantTiling(long, long, int, long, int, long, IReadOnlyList{long}, bool, bool, int?)"/>: the smallest K split (up to <paramref name="maxSplit"/>, or exactly <paramref name="split"/>),
    /// then the narrowest weight tile of 64, 128 or 256 rows that <paramref name="fits"/>, whose grid over <paramref name="weightRows"/> rows and
    /// <paramref name="tokenTiles"/> token tiles holds between half and all of <paramref name="sms"/> blocks, then (split not fixed) the
    /// largest split of that tile whose grid still fits one round; null when none does. The second step (#2375): a grid of exactly half
    /// the SMs (64-row tiles of a 4096-row matrix on a 128-SM RTX 4090) leaves half the SMs idle for the whole launch, though the same
    /// tile split in two fills them in the same round — bench/s77_kq on the RTX 4090, Qwen3-8B-AWQ at 16 rows, sustained µs: down
    /// [12288 → 4096] 39.0 at split 1 → 32.9 at split 2 (with pair copies, which a full grid takes), o [4096 → 4096] 13.1 → 12.9-13.0.
    /// Grids above half (q / k / v [4096 → 6144], 96 blocks: 17.4-17.9 at split 1, 19.1-19.6 at split 2) and the RTX PRO 6000's choices
    /// of #2191 stay as they were, since splitting them would take a second round. <c>SHARPLIGHT_NATIVE_KQ_FILL=0</c>: no second step.
    /// </summary>
    internal static (int Columns, int Split)? NativeKQuantOneRoundTiling(long weightRows, long tokenTiles, long sms, int maxSplit, Func<int, bool> fits,
        int? split = null)
    {
        for (int s = split ?? 1; s <= (split ?? maxSplit); s++)
        {
            foreach (int columns in (int[])[NativeKQuantColumns, 2 * NativeKQuantColumns, 4 * NativeKQuantColumns])
            {
                long tiles = Grid.Div(weightRows, columns) * tokenTiles;
                if (fits(columns) && tiles * s <= sms && tiles * s * 2 >= sms)
                {
                    // #2375: then as many SMs as one round of that tile can hold — the largest split (up to maxSplit) still in one round.
                    int filled = s;
                    while (split is null && DiagnosticSwitches.NativeKQuantFillRound && filled < maxSplit && tiles * (filled + 1) <= sms)
                    {
                        filled++;
                    }

                    return (columns, filled);
                }
            }
        }

        return null;
    }

    /// <summary>
    /// True when this target runs the K-quant decode batches on the cooperative-matrix K-quant decode GEMM (<c>gemm_kq.slang</c>) instead
    /// of the CUDA C++ one: a target without CUDA C++ (Vulkan) whose 16x16 f16 fragments have the MMA element layout
    /// (<see cref="DeviceFeatures.MatrixMmaLayout"/>, verified by the kernel), with f16 arithmetic; <c>SHARPLIGHT_COOP_KQ=0</c> keeps gemm_cm2.
    /// </summary>
    private bool CoopKQuantDecode => DiagnosticSwitches.CoopKQuant && !_compiler.CompilesCuda(_opt.Target) && _opt.Has(DeviceFeatures.MatrixMmaLayout)
                                     && _opt.Has(DeviceFeatures.MatrixF16) && _opt.Has(DeviceFeatures.Float16);

    /// <summary>
    /// 64-row weight tiles per workgroup of the cooperative-matrix K-quant decode GEMM
    /// (<c>KQ_NT</c>, <c>SHARPLIGHT_COOP_KQ_NT</c>): 1 on the CUDA C++ kernel and for the multi-output form.
    /// </summary>
    private int CoopKQuantWeightTiles(bool multi)
        => !CoopKQuantDecode || multi ? 1 : DiagnosticSwitches.CoopKQuantWeightTiles ?? 1;

    /// <summary>True when one of the K-quant decode GEMMs serves this target: the CUDA C++ one (<see cref="DeviceFeatures.NativeGemmKQuant"/>) or the cooperative-matrix one.</summary>
    private bool KQuantDecodeAvailable => (_opt.Has(DeviceFeatures.NativeGemmKQuant) && _compiler.CompilesCuda(_opt.Target)) || CoopKQuantDecode;

    /// <summary>
    /// Shared memory of the cooperative-matrix K-quant decode GEMM (<c>gemm_kq.slang</c>) with <paramref name="tileRows"/> token rows: the
    /// activation stage (512 bytes per row), the weight windows of 64 rows at the kernel's padded row stride, and a flag word.
    /// </summary>
    private static int CoopKQuantSharedBytes(int tileRows, int blockBytes, long k)
    {
        bool aligned = blockBytes % 16 == 0 && k / 256 * blockBytes % 16 == 0;
        int chunks = aligned ? blockBytes / 16 : (blockBytes + 14 + 15) / 16;
        int stride = (chunks % 8) switch
        {
            2 or 6 => chunks,
            1 or 5 => chunks + 1,
            3 or 4 => chunks + 6 - chunks % 8,
            _ => chunks + 10 - chunks % 8,
        };
        return tileRows * 512 + NativeKQuantColumns * stride * 16 + 16;
    }

    /// <summary>True when the K-quant decode GEMM of this target fits the device for <paramref name="blockBytes"/>-byte blocks and K = <paramref name="k"/> at its largest tile.</summary>
    private bool KQuantDecodeFits(int blockBytes, long k)
        => CoopKQuantDecode ? CoopKQuantSharedBytes(NativeKQuantTileRows(NativeKQuantMaxRows), blockBytes, k) <= _opt.MaxSharedMemory
            : NativeKQuantStages(NativeKQuantTileRows(NativeKQuantMaxRows), blockBytes, k) >= 2;

    /// <summary>
    /// Token rows of the hand-written K-quant decode GEMM's tile for <paramref name="rows"/> rows (<c>SHARPLIGHT_NATIVE_KQ_BM</c>): 16 up to 16
    /// rows (four stages), 32 up to 32 (three), 48 up to 48 (two), else 64 (two). bench/s77_kq, RTX PRO 4500, sustained µs (Q4_K [4096 → 12288] / Q6_K
    /// [12288 → 4096]): 16 rows 43.8 / 58.8 on 16-row tiles against 58.2 / 65.6 on 32-row tiles; 32 rows 52.4 / 60.4 on 32-row tiles
    /// against 67.0 / 93.1 on 16-row tiles and 96.3 / 106.6 on 64-row tiles; 48 rows 63.6 / 73.1 on 48-row tiles against 86.7 / 97.3 on
    /// 64-row tiles (benchmarks.md §79); 64 rows 82.1 / 89.7 on 64-row tiles against 89.5 / 115.1 on two 32-row tiles (each reads the weights).
    /// </summary>
    private static int NativeKQuantTileRows(long rows) => DiagnosticSwitches.NativeKQuantTileRows ?? (rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 48 ? 48 : 64);

    /// <summary>
    /// Warps along the token rows of the hand-written K-quant decode GEMM's tile of <paramref name="tileRows"/> rows
    /// (<c>SHARPLIGHT_NATIVE_KQ_WM</c>, <c>KQ_WM</c>): 2 for 64-row tiles, where eight warps reading every token row's activations from
    /// shared memory cost more than dequantizing each weight value twice; 1 otherwise.
    /// </summary>
    private static int NativeKQuantWarpRows(int tileRows) => NativeKQuantWarpRows(tileRows, DiagnosticSwitches.NativeKQuantWarpRows);

    /// <summary>
    /// Warps along the token rows for a tile of <paramref name="tileRows"/> rows when <paramref name="requested"/> asks for some
    /// (<c>SHARPLIGHT_NATIVE_KQ_WM</c>): 2 only where each warp's half of the tile is a whole number of 16-row fragments (32- and 64-row
    /// tiles; gemm_kq_native rejects <c>KQ_TM</c> = 24 of a 48-row tile, #1578); 1 for every other tile or request.
    /// </summary>
    internal static int NativeKQuantWarpRows(int tileRows, int? requested)
        => requested == 2 && tileRows >= 32 && tileRows / 2 % 16 == 0 ? 2 : 1;

    /// <summary>
    /// True when a K-quant decode GEMM (<c>gemm_kq_native.cu</c> on CUDA, <c>gemm_kq.slang</c> on other targets with the MMA fragment
    /// layout) can take decode batches of <paramref name="type"/> weights on this device (the format and the feature; the shape is checked
    /// per matmul, <see cref="UseNativeKQuantDecode"/>), so the skinny GEMM leaves those batches to it.
    /// </summary>
    private bool UsesNativeKQuantDecode(DataType type)
        => NativeKQuantBlockBytes(type) > 0 && KQuantDecodeAvailable && NativeKQuantMinRows <= MatvecMaxRows + 1;

    /// <summary>
    /// The generated GEMM's K split for a plan whose decode batches the hand-written K-quant GEMM takes: at least 2 for those batches, so
    /// the unsplit gemm_cm2 launch leaves them to the split-K emission, where the K-quant GEMM serves them (it does not use the split);
    /// <paramref name="split"/> otherwise. Qwen3.8 27B Q4_K_M at 16 rows: gate / up [5120 → 17408] 165 µs each on unsplit gemm_cm2.
    /// </summary>
    private int NativeKQuantPlanSplit(DataType type, long n, long k, long rows, bool splitHalf, int split)
        => !splitHalf && split < 2 && UsesNativeKQuantDecode(type) && k % 256 == 0 && n >= NativeKQuantColumns && rows >= NativeKQuantMinRows
           && rows <= NativeKQuantMaxRowsFor(type, n, k) ? 2 : split;

    /// <summary>
    /// True when K-quant weights of <paramref name="type"/> [<paramref name="n"/>, <paramref name="k"/>] read by the f16 copy of x
    /// (<paramref name="macros"/>) run their decode batches on a K-quant decode GEMM: Q4_K, Q5_K, Q6_K (or Q4Z_G128 / Q4Z_G32 on CUDA C++), whole blocks per row, on a target
    /// that takes CUDA C++ with room for two stages (<see cref="DeviceFeatures.NativeGemmKQuant"/>, <c>gemm_kq_native.cu</c>), or on one
    /// whose fragments have the MMA layout with room for the cooperative-matrix form's stage (<see cref="CoopKQuantDecode"/>).
    /// </summary>
    private bool UseNativeKQuantDecode(DataType type, long n, long k, IReadOnlyDictionary<string, string> macros)
        => KQuantDecodeAvailable && NativeKQuantBlockBytes(type) > 0 && k % 256 == 0
           && n >= NativeKQuantColumns && macros.GetValueOrDefault("X_F16") == "1" && macros.GetValueOrDefault("X_STRIDE") == k.ToString(CultureInfo.InvariantCulture)
           && KQuantDecodeFits(NativeKQuantBlockBytes(type), k);

    /// <summary>
    /// K split of the hand-written K-quant decode GEMM for <paramref name="tiles"/> blocks of <paramref name="steps"/> superblocks
    /// (<c>SHARPLIGHT_NATIVE_KQ_SPLIT</c>), one block per SM (a block takes most of an SM's shared memory): grids of less than half the SMs
    /// split to fill them (at most 4 ways), grids whose last wave would hold less than a quarter of the SMs split in two; otherwise none
    /// (the blocks stream their weights, so a partly filled last wave runs faster than a full one). bench/s77_kq, sustained µs at 16 / 32
    /// rows: Q6_K [21504 → 5376] (84 blocks on 82 SMs) 220.4 / 217.3 → 182.5 / 179.7 split in two; Q4_K [4096 → 12288] (192 blocks)
    /// 43.8 / 52.4 unsplit against 44.9 / 55.4; [4096 → 4096] (64 blocks) 14.1 / 17.8 against 17.5 / 20.8.
    /// </summary>
    /// <remarks>
    /// The cooperative-matrix GEMM's 16-row tiles fit two workgroups per compute unit (115 registers, 18 KiB on the RTX PRO 4500), so
    /// the rule counts two slots per unit there (Q6_K [12288 → 4096] at 16 rows: 64 tiles, 71 → 61 µs split in two; Q4_K [12288 → 4096] 63 →
    /// 51); its larger tiles take one (32 rows, the same matrices split in two: 81 → 88 and 75 → 100 µs).
    /// </remarks>
    private int NativeKQuantSplit(long tiles, long steps, int tileRows)
    {
        if (!_opt.CrossWorkgroupFences)
        {
            return 1;   // the split's slices are summed by the last workgroup of a tile
        }

        if (DiagnosticSwitches.NativeKQuantSplit is { } forced)
        {
            return forced;
        }

        long sms = Math.Max(1, _opt.ComputeUnits) * (CoopKQuantDecode && tileRows <= 16 ? 2 : 1);
        int split = tiles * 2 <= sms ? (int)Math.Min(4, sms / tiles) : tiles >= sms && tiles % sms != 0 && tiles % sms * 4 < sms ? 2 : 1;
        return (int)Math.Max(1, Math.Min(split, steps / 2));
    }

    /// <summary>
    /// The hand-written K-quant decode GEMM for the batches of <see cref="NativeKQuantMinRows"/> to <see cref="NativeKQuantMaxRows"/> rows that
    /// <paramref name="serves"/> (the split-K batches its multi-output group leaves to it), when the matmul reads the f16 copy of x with
    /// K-quant weights (<see cref="UseNativeKQuantDecode"/>) into dense rows and its epilogue is none or a lone bias row, which the store
    /// adds (and undoes a row-ranged copy's row scales). One launch per batch: its K split reduces in the last block of each tile.
    /// <paramref name="minRows"/> / <paramref name="maxRows"/> narrow the rows (the 5-8-row form of <see cref="EmitNativeKQuantSkinnyGemm"/>).
    /// Returns the batches it serves, or null.
    /// </summary>
    private Func<Bindings, bool>? EmitNativeKQuantDecodeGemm(MatMulPlan p, TensorRef activations, MatMulEpilogueCode? epilogue, Func<Bindings, bool> serves,
        long minRows = 0, long maxRows = NativeKQuantMaxRows)
    {
        long rowsMin = minRows > 0 ? minRows : NativeKQuantMinRows;
        var bias = EpilogueBias(epilogue);
        if (!MultiGemmCandidate(p) || p.RowsPerLead != 1 || p.WeightParts is not null || (epilogue is not null && bias is null)
            || !UseNativeKQuantDecode(p.W.Type, p.N, p.K, p.Macros) || p.W.ByteOffset % 16 != 0 || activations.ByteOffset % 16 != 0)
        {
            return null;
        }

        var y = epilogue?.Output ?? p.Y;
        if (!DenseRowsOf(y, p.N))
        {
            return null;
        }

        long rowsMax = Math.Min(Math.Min(maxRows, NativeKQuantMaxRowsFor(p.W.Type, p.N, p.K)), p.X.Shape[0]);
        if (rowsMax < rowsMin)
        {
            return null;
        }

        long? rangeScales = _rangeScales.TryGetValue(activations, out long xrs) ? xrs : null;
        Func<Bindings, bool> decode = b => serves(b) && p.RowCount(b) >= rowsMin && p.RowCount(b) <= rowsMax;
        var (variants, scratch, arrivals) = NativeKQuantVariants(p.W.Type, p.N, p.K, rowsMin, rowsMax, bias is not null, rangeScales, null, decode, p.RowCount);
        KernelArg[] biasArgs = bias is null ? [] : [Pointer(bias)];
        TensorRef[] biasReads = bias is null ? [] : [bias];
        Emit($"{MatMulLabel(p)} native kquant decode{epilogue?.Label}", [p.Node, .. epilogue?.Group ?? []], variants,
            [Pointer(activations), Pointer(p.W), Pointer(y), .. biasArgs, Pointer(scratch), Pointer(arrivals), TokenArg(p.X, p.RowsPerLead)],
            [activations, p.W, .. biasReads], [y, scratch, arrivals]);
        return decode;
    }

    /// <summary>
    /// The multi-output form of the hand-written K-quant decode GEMM over the group's concatenated weight rows (q / k / v of one format:
    /// each block's weight tile in one member's matrix, storing to that member's output with its bias) for the decode batches the
    /// multi-output GEMM serves (<paramref name="serves"/>), when every member takes it and every member boundary is a multiple of its
    /// 64-row weight tiles. Returns the batches it serves, or null.
    /// </summary>
    private Func<Bindings, bool>? EmitNativeKQuantMultiGemm(MultiGemmGroup group, List<MultiGemmPart> parts, long[] widths, long k, Func<Bindings, bool> serves)
    {
        var first = parts[0];
        long n = widths.Sum();
        if (parts.Count > 3 || parts.Any(pt => pt.Weight.Type != first.Weight.Type || !UseNativeKQuantDecode(pt.Weight.Type, n, k, pt.Macros) || pt.Weight.ByteOffset % 16 != 0)
            || first.Activations.ByteOffset % 16 != 0 || widths.SkipLast(1).Any(w => w % NativeKQuantColumns != 0))
        {
            return null;
        }

        long rowsMax = Math.Min(NativeKQuantMaxRowsFor(first.Weight.Type, n, k), first.RowsMax);
        if (rowsMax < NativeKQuantMinRows)
        {
            return null;
        }

        bool bias = first.Bias is not null;
        var rowsOf = first.Rows;
        Func<Bindings, bool> decode = b => serves(b) && rowsOf(b) >= NativeKQuantMinRows && rowsOf(b) <= rowsMax;
        var multi = new Dictionary<string, string>
        {
            ["MULTI"] = parts.Count.ToString(CultureInfo.InvariantCulture),
            ["MULTI_O1"] = widths[0].ToString(CultureInfo.InvariantCulture),
            ["MULTI_O2"] = (parts.Count > 2 ? widths[0] + widths[1] : n).ToString(CultureInfo.InvariantCulture),
        };
        long? rangeScales = _rangeScales.TryGetValue(first.Activations, out long xrs) ? xrs : null;
        var (variants, scratch, arrivals) = NativeKQuantVariants(first.Weight.Type, n, k, NativeKQuantMinRows, rowsMax, bias, rangeScales, multi, decode, rowsOf);
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        KernelArg[] firstBias = bias ? [Pointer(first.Bias!)] : [];
        KernelArg[] biases = bias ? [.. parts.Skip(1).Select(pt => Pointer(pt.Bias!))] : [];
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} native kquant decode", group.Members, variants,
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), .. firstBias, .. weights, .. outputs, .. biases, Pointer(scratch),
                Pointer(arrivals), first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight), .. bias ? parts.Select(pt => pt.Bias!) : []], [.. parts.Select(pt => pt.Output), scratch, arrivals]);
        return decode;
    }

    /// <summary>
    /// The dual gate / up form of the hand-written K-quant decode GEMM for two matmuls sharing x whose products feed one elementwise
    /// group (<paramref name="epilogue"/>, the group's CUDA form from <see cref="DualEpilogueCudaSource"/>; on the cooperative-matrix GEMM
    /// <paramref name="coopEpilogue"/>, its <c>epi2</c> source including <c>gemm_kq.slang</c>): one launch over the
    /// interleaved rows of both matrices, each block 32 outputs of both, applying the group in its store, for the decode batches of
    /// <see cref="NativeKQuantMinRows"/> to <see cref="NativeKQuantMaxRows"/> rows above <paramref name="fusedBelow"/> (instead of two
    /// K-quant GEMM launches and the elementwise launch); with <paramref name="skinnyRows"/> from <paramref name="fusedBelow"/> + 1 rows
    /// whatever <see cref="NativeKQuantMinRows"/> says (in place of the dual skinny GEMM, <see cref="NativeKQuantSkinnyRange"/>).
    /// Where an f16 GEMM reads the group's <paramref name="output"/> as x (the down projection's K-quant decode GEMM), the CUDA form's store
    /// also writes that GEMM's (row-ranged) f16 copy (<c>KQ_Y16</c>, #2056; <see cref="ProducerHalfCopy"/>), so its <c>to_f16_ranged</c>
    /// launch does not run at the steps this form serves: the store flags rows reaching 2^15 and <c>f16_range_fixup</c> completes the
    /// copy (scale words, rescaled flagged rows), as after the dual gemm_cm2. Returns the row counts it serves, or null when it does not apply.
    /// </summary>
    private Func<long, bool>? EmitNativeKQuantDualGemm(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead,
        TensorRef weightA, TensorRef weightB, TensorRef y, long n, long k, string? epilogue, string? coopEpilogue, long fusedBelow, bool skinnyRows = false,
        Value? output = null)
    {
        if (!DiagnosticSwitches.NativeKQuantDual || weightA.Type != weightB.Type || !UsesNativeKQuantDecode(weightA.Type) || k % 256 != 0
            || n < NativeKQuantColumns || rowsPerLead != 1 || weightA.ByteOffset % 16 != 0 || weightB.ByteOffset % 16 != 0 || !y.IsDense
            || !DiagnosticSwitches.Gemm2 || !DiagnosticSwitches.GemmHalfActivations
            || !KQuantDecodeFits(NativeKQuantBlockBytes(weightA.Type), k) || (CoopKQuantDecode ? coopEpilogue is null : epilogue is null))
        {
            return null;
        }

        long minRows = skinnyRows ? fusedBelow + 1 : Math.Max(NativeKQuantMinRows, fusedBelow + 1);
        long rowsMax = Math.Min(NativeKQuantMaxRowsFor(weightA.Type, n, k), x.Shape[0]);
        if (rowsMax < minRows)
        {
            return null;
        }

        var half = QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, minRows, rowsMax, ActivationCode.F16);
        if (half.ByteOffset % 16 != 0)
        {
            return null;
        }

        var tx = x;
        Func<Bindings, long> rowsOf = b => Rows(b, tx);
        Func<Bindings, bool> decode = b => rowsOf(b) >= minRows && rowsOf(b) <= rowsMax;
        long? rangeScales = _rangeScales.TryGetValue(half, out long xrs) ? xrs : null;
        var dualMacros = new Dictionary<string, string> { ["KQ_DUAL"] = "1" };
        // The down projection's f16 copy of the products, written by the store at the steps this form serves (#2056).
        var y16 = output is not null && DiagnosticSwitches.KQuantDualHalfCopy && !CoopKQuantDecode && n % 8 == 0 && DenseRowsOf(y, n)
            ? ProducerHalfCopy(output, y, r => r >= minRows && r <= rowsMax) : null;
        var flags = y16 is not null && _rangeScales.ContainsKey(y16) ? RangeFlags(rowsMax) : null;
        if (y16 is not null)
        {
            dualMacros["KQ_Y16"] = flags is null ? "1" : "2";
        }

        var (variants, scratch, arrivals) = NativeKQuantVariants(weightA.Type, n, k, minRows, rowsMax, false, rangeScales, dualMacros,
            decode, rowsOf, CoopKQuantDecode ? coopEpilogue! : epilogue!.Replace("F8N_EPI2", "KQ_EPI2", StringComparison.Ordinal), dual: true);
        KernelArg[] copyArgs = y16 is null ? [] : flags is null ? [Pointer(y16)] : [Pointer(y16), Pointer(flags)];
        TensorRef[] copyWrites = y16 is null ? [] : flags is null ? [y16] : [y16, flags];
        Emit($"{label} native kquant decode", nodes, variants,
            [Pointer(half), Pointer(weightA), Pointer(y), Pointer(weightB), Pointer(scratch), Pointer(arrivals), .. copyArgs, TokenArg(x, rowsPerLead)],
            [half, weightA, weightB], [y, scratch, arrivals, .. copyWrites]);
        if (flags is not null)
        {
            // The rows reaching 2^15: rescaled, every row's scale word written, the flags cleared.
            EmitRangeFixup(label, nodes, y, y16!, flags, n, x, rowsPerLead, b => decode(b));
        }

        return r => r >= minRows && r <= rowsMax;
    }

    /// <summary>
    /// The launch variants of <c>gemm_kq_native.cu</c> for [<paramref name="n"/>, <paramref name="k"/>] weights of <paramref name="type"/> at
    /// the batches <paramref name="decode"/> of <paramref name="rowsMin"/> to <paramref name="rowsMax"/> rows: one per (token tile rows, K split), with the bias
    /// store, the row scales of a row-ranged copy of x at byte <paramref name="rangeScales"/> and the <paramref name="extra"/> macros (the
    /// multi-output form's); the split-K partial slices and the arrival counters they use. The <paramref name="dual"/> form's tiles cover
    /// the interleaved rows of two matrices (2 <paramref name="n"/> rows) with the K split of one matrix's launch, its source starting with
    /// <paramref name="prefix"/> (the epilogue).
    /// </summary>
    private (KernelVariant[] Variants, TensorRef Scratch, TensorRef Arrivals) NativeKQuantVariants(DataType type, long n, long k, long rowsMin, long rowsMax, bool bias,
        long? rangeScales, IReadOnlyDictionary<string, string>? extra, Func<Bindings, bool> decode, Func<Bindings, long> rowsOf, string prefix = "",
        bool dual = false)
    {
        int blockBytes = NativeKQuantBlockBytes(type);
        long tileRowsTotal = dual ? 2 * n : n;
        bool multi = extra?.ContainsKey("MULTI") == true;
        long columns = Grid.Div(tileRowsTotal, NativeKQuantColumns * CoopKQuantWeightTiles(multi));
        long steps = k / 256;
        bool pairs = !CoopKQuantDecode && NativeKQuantPairs(type, k);
        // Multi-output members end at MULTI_O1 (and MULTI_O2 of three): a weight tile must not straddle them.
        long[] memberEnds = multi
            ? [.. new[] { "MULTI_O1", extra!["MULTI"] == "3" ? "MULTI_O2" : null }.OfType<string>().Select(key => long.Parse(extra[key], CultureInfo.InvariantCulture))]
            : [];
        // The dual form splits K as each of its matrices would on its own launch (n rows, not 2 n), so its sums equal the separate
        // launches' bit for bit (#387: at 40 rows on the RTX PRO 4500 the separate Q4_K [1024 → 2048] launches split in two, the dual
        // grid of twice their tiles not at all).
        (int Columns, int Split, bool Pairs) Tiling(long rows)
        {
            int tileRows = NativeKQuantTileRows(rows);
            long tokenTiles = Grid.Div(rows, tileRows);
            int? single = dual ? NativeKQuantTiling(n, tokenTiles, tileRows, steps, blockBytes, k, memberEnds, multi, pairs).Split : null;
            return NativeKQuantTiling(tileRowsTotal, tokenTiles, tileRows, steps, blockBytes, k, memberEnds, multi, pairs, single);
        }

        // One variant per (token tile rows, weight tile rows, split) over the served batches; those depend on rows only through the token tiles.
        var configs = new SortedSet<(int TileRows, int Columns, int Split, bool Pairs)>();
        for (long rows = rowsMin; rows <= rowsMax; rows++)
        {
            var (tileColumns, split, tilePairs) = Tiling(rows);
            configs.Add((NativeKQuantTileRows(rows), tileColumns, split, tilePairs));
        }

        long scratchBytes = Math.Max(16, configs.Max(c => c.Split > 1 ? c.Split * rowsMax * tileRowsTotal * 4 : 0));
        var scratch = SplitScratch(scratchBytes);
        var arrivals = SplitArrivals(columns * Grid.Div(rowsMax, configs.Min(c => c.TileRows)));
        var variants = configs.Select(c =>
        {
            bool coop = CoopKQuantDecode;
            var ring = c.Pairs ? NativeKQuantPairRing(c.TileRows, blockBytes, k, c.Columns) : null;
            int stages = coop ? 1 : ring?.XStages ?? NativeKQuantStages(c.TileRows, blockBytes, k, c.Columns);
            int sharedBytes = ring?.Bytes ?? stages * NativeKQuantStageBytes(c.TileRows, blockBytes, k, c.Columns);
            var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("KQ_FMT", NativeKQuantFormat(type)), ("KQ_BM", c.TileRows), ("KQ_SPLIT", c.Split));
            if (!coop)
            {
                int warpRows = NativeKQuantWarpRows(c.TileRows);
                macros["KQ_STAGES"] = stages.ToString(CultureInfo.InvariantCulture);
                if (ring is not null)
                {
                    macros["KQ_SS"] = "2";
                    macros["KQ_WST"] = "2";
                }

                macros["KQ_WM"] = warpRows.ToString(CultureInfo.InvariantCulture);
                if (c.Columns != NativeKQuantColumns)
                {
                    macros["KQ_FN"] = (c.Columns / NativeKQuantColumns * warpRows).ToString(CultureInfo.InvariantCulture);
                }
            }
            else if (CoopKQuantWeightTiles(multi) > 1)
            {
                macros["KQ_NT"] = CoopKQuantWeightTiles(multi).ToString(CultureInfo.InvariantCulture);
            }

            if (coop && c.Split > 1)
            {
                AddCrossWorkgroupMacros(macros);
            }

            if (bias)
            {
                macros["H_BIAS"] = "1";
            }

            if (rangeScales is { } scales)
            {
                macros["H_XRS"] = scales.ToString(CultureInfo.InvariantCulture) + "ull";
            }

            foreach (var (name, value) in extra ?? new Dictionary<string, string>())
            {
                macros[name] = value;
            }

            foreach (var (name, value) in coop ? DiagnosticSwitches.CoopKQuantExtraMacros : new Dictionary<string, string>())
            {
                macros[name] = value;
            }

            var kernel = !coop
                ? _compiler.CompileCuda("gemm_kq_native.cu", prefix, "gemm_kq_native", NativeKQuantThreads, sharedBytes,
                    _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken)
                : dual ? _compiler.Compile("gemm_kq_dual.slang", prefix, "gemm_kq", _opt.Target, macros, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken)
                : Lib("gemm_kq.slang", "gemm_kq", macros);
            Func<Bindings, bool> pick = b => decode(b) && NativeKQuantTileRows(rowsOf(b)) == c.TileRows && Tiling(rowsOf(b)) == (c.Columns, c.Split, c.Pairs);
            uint tiles = (uint)Grid.Div(tileRowsTotal, c.Columns * CoopKQuantWeightTiles(multi));
            return new KernelVariant(pick, kernel, b => new Grid(Grid.Div(rowsOf(b), c.TileRows), tiles, (uint)c.Split));
        }).ToArray();
        return (variants, scratch, arrivals);
    }
}
