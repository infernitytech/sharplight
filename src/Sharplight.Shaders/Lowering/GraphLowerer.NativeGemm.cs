using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Cache of <see cref="HasGroupedFp8Weights"/>.</summary>
    private bool? _groupedFp8Weights;

    /// <summary>Threads per block of <c>gemm_fp8_native.cu</c> (2 x 4 warps).</summary>
    private const int NativeFp8Threads = 256;

    /// <summary>Token rows and weight rows of a <c>gemm_fp8_native.cu</c> tile.</summary>
    private const int NativeFp8Tile = 128;

    /// <summary>Dynamic shared memory of <c>gemm_fp8_native.cu</c>: three stages of 128 + 128 rows of 128 codes and one scale each.</summary>
    private const int NativeFp8SharedBytes = 3 * (256 * 128 + 256 * 4);

    /// <summary>
    /// Fewest activation rows a matmul runs on a hand-written provider GEMM with (<c>SHARPLIGHT_NATIVE_GEMM_MIN_ROWS</c>, default
    /// 256): below that the generated GEMMs' 64-row tiles and K splits fill the GPU better.
    /// </summary>
    private static long NativeGemmMinRows => DiagnosticSwitches.NativeGemmMinRows ?? 65;

    /// <summary>
    /// True when matmuls of block-scaled E4M3 weights [<paramref name="n"/>, <paramref name="k"/>] run on the hand-written FP8 GEMM
    /// (<see cref="DeviceFeatures.NativeGemmFp8"/>, <c>gemm_fp8_native.cu</c>) from <see cref="NativeGemmMinRows"/> rows: weights in
    /// the 128-row groups of <see cref="WeightRepack.Fp8B128Grouped"/> (see <see cref="NativeFp8GroupedWeight"/>), on a target that
    /// takes CUDA C++.
    /// </summary>
    private bool UseNativeFp8Gemm(DataType type, long n, long k)
        => NativeGemmFp8 && _opt.MaxSharedMemory >= NativeFp8SharedBytes && type == ShaderTypes.F8E4M3_B128G && k % 512 == 0 && n % WeightRepacker.Fp8GroupRows == 0;

    /// <summary>True when the device runs the hand-written FP8 GEMM (feature and a CUDA C++ target).</summary>
    private bool NativeGemmFp8 => _opt.Has(DeviceFeatures.NativeGemmFp8) && _compiler.CompilesCuda(_opt.Target);

    /// <summary>
    /// True when a block-scaled E4M3 weight is stored in the 128-row groups of <see cref="WeightRepack.Fp8B128Grouped"/> for the
    /// hand-written FP8 GEMM: a [N, K] matrix (N % 128 == 0, K % 512 == 0) that only matmuls read as their weight. Every generated
    /// kernel reading FP8 weights decodes that layout too (<c>FP8_GROUPED</c>, <c>F8_GROUPED</c>), so the smaller batches and
    /// decode keep their kernels. Weights of a weight-only format (<see cref="LowPrecisionActivationsAllowed"/>) keep it too: the
    /// hand-written GEMM quantizes the activations, and the block-scaled mode would requantize the weights.
    /// <c>SHARPLIGHT_REPACK_FP8=0</c> keeps the stored block layout.
    /// </summary>
    private bool NativeFp8GroupedWeight(Value weight)
    {
        var w = weight.Weight!;
        if (!(DiagnosticSwitches.Fp8Grouped ?? NativeGemmFp8) || DiagnosticSwitches.NoWeightRepack || !DiagnosticSwitches.Fp8Repack || w.Type != DataType.F8E4M3_B128
            || !LowPrecisionActivationsAllowed(w)
            || w.Shape.Rank != 2 || w.Shape.Dims.Any(d => d.IsSymbolic) || w.Shape[0].Fixed % WeightRepacker.Fp8GroupRows != 0
            || w.Shape[1].Fixed % 512 != 0)
        {
            return false;
        }

        bool any = false;
        foreach (var node in _seg.Nodes)
        {
            for (int i = 0; i < node.Inputs.Length; i++)
            {
                if (node.Inputs[i] != weight)
                {
                    continue;
                }

                if (node.Op.Name != "MatMul" || i != 1)
                {
                    return false;
                }

                any = true;
            }
        }

        return any;
    }

    /// <summary>
    /// Row capacity of the dense copy of the E4M3 activation scales (<c>[K / 128][xcap]</c> f32 after <c>xcap</c> rows, see
    /// <c>gemm_fp8_native.cu</c>) that the writers of activation rows for <paramref name="rows"/> rows add when the device runs the
    /// hand-written FP8 GEMM, or 0 (no copy).
    /// </summary>
    private long DenseScaleCapacity(long rows) => NativeGemmFp8 ? (rows + 127) / 128 * 128 : 0;

    /// <summary>
    /// Rows of activation-row tensors of <paramref name="rows"/> rows of [K codes][K / 128 scales] (<paramref name="rowBytes"/>
    /// bytes) with room for the dense scale copy after <see cref="DenseScaleCapacity"/> rows.
    /// </summary>
    private long Fp8ActivationRows(long rows, long rowBytes)
    {
        long cap = DenseScaleCapacity(rows);
        // The copy: cap * K / 32 bytes, less than cap / 32 rows of K + K / 32 bytes.
        return cap == 0 ? rows : cap + (cap * (rowBytes / 33) + rowBytes - 1) / rowBytes;
    }

    /// <summary>Row capacities of the dense scale copies of E4M3 activation rows, by buffer and offset (see <see cref="Fp8ActivationRows"/>).</summary>
    private readonly Dictionary<(BufferDecl Buffer, long Offset), long> _denseScaleCaps = [];

    /// <summary>Records that E4M3 activation rows <paramref name="quantized"/> for <paramref name="rows"/> rows carry the dense scale copy.</summary>
    private void NoteDenseScales(TensorRef quantized, long rows)
    {
        if (DenseScaleCapacity(rows) is > 0 and var cap)
        {
            _denseScaleCaps[(quantized.Buffer, quantized.ByteOffset)] = cap;
        }
    }

    /// <summary>The dense scale copy's row capacity of E4M3 activation rows <paramref name="quantized"/>, or 0 when they have none.</summary>
    private long DenseScaleCapacityOf(TensorRef quantized) => _denseScaleCaps.GetValueOrDefault((quantized.Buffer, quantized.ByteOffset));

    /// <summary>
    /// Relative time of a block of the hand-written FP8 GEMM with 128 token rows against one with 64, fitted to the tile choice that
    /// was faster for the Qwen3-8B shapes at 80-384 rows on the RTX PRO 4500 Blackwell (64-row tiles faster at 160, 192 and 320
    /// rows, 128-row tiles at 256 and 384: a ratio between 1.6 and 1.875).
    /// </summary>
    private const double NativeFp8TallBlockCost = 1.75;

    /// <summary>
    /// <see cref="NativeFp8TallBlockCost"/> when the 128-row tiles run on <c>gemm_fp8_tma.cu</c> (64-row tiles keep
    /// <c>gemm_fp8_native.cu</c>): fitted to Qwen3-8B-FP8 prefill (8192 rows in 1024-row passes: 9,971 tok/s at 1.75, 10,515 at 1.3,
    /// 10,486 at 1.0; 512 and 2048 rows within 1 %).
    /// </summary>
    private const double NativeFp8TmaTallBlockCost = 1.3;

    /// <summary>
    /// Token rows of the hand-written FP8 GEMM's tile for a batch (64 or 128): the one with the fewest estimated block waves times
    /// block time on the GPU's SMs (one block per SM: both use the 99 KB of shared memory). The 128-row tiles of a single matrix on
    /// tensor copies count their stream-K walk where it is faster (<see cref="NativeFp8StreamK"/>). On tensor copies the two heights
    /// are different kernels (128 rows <c>gemm_fp8_tma.cu</c>, 64 rows <c>gemm_fp8_native.cu</c>) that round differently, so a dual
    /// gate / up pair takes the tile height of its separate GEMMs and stays bit-identical to them (#144: 266 / 300 rows of
    /// [1024 → 8192] on 188 SMs had 128-row dual and 64-row single tiles; the estimates of the two heights are within 3 % there).
    /// </summary>
    /// <paramref name="tensorCopies"/> false: the 128-row tiles of <c>gemm_fp8_native.cu</c> even where the device runs tensor copies
    /// (the fixed K split of batch-invariant products, <see cref="BatchInvariantFp8Split"/>).
    private int NativeFp8TileRows(long rows, long n, long k, bool dual, bool tensorCopies = true)
    {
        tensorCopies &= NativeFp8TensorCopies;
        if (dual && tensorCopies)
        {
            return NativeFp8TileRows(rows, n, k, dual: false);
        }

        long sms = Math.Max(1, _opt.ComputeUnits);
        long columns = Grid.Div(n, dual ? NativeFp8Tile / 2 : NativeFp8Tile);
        double tallCost = DiagnosticSwitches.NativeFp8TallCost ?? (tensorCopies ? NativeFp8TmaTallBlockCost : NativeFp8TallBlockCost);
        double wide = (Grid.Div(rows, 64) * columns + sms - 1) / sms;
        long tallTiles = Grid.Div(rows, NativeFp8Tile) * columns;
        double tall = tensorCopies && !dual
            ? BestTileWalkSteps(tallTiles, Grid.Div(rows, NativeFp8Tile), k / NativeFp8Tile, s_fp8StreamKCost, NativeFp8FewerStreamKBlocks) / (k / NativeFp8Tile) : (tallTiles + sms - 1) / sms;
        return wide <= tall * tallCost ? 64 : 128;
    }

    /// <summary>
    /// True when a batch of <paramref name="rows"/> rows of a single (or multi-output) FP8 GEMM of [<paramref name="n"/>, <paramref name="k"/>]
    /// weights on the 128-row tensor-copy tiles runs stream-K (gemm_fp8_tma.cu <c>F8N_SK</c>, <see cref="UseStreamK"/>).
    /// </summary>
    private bool NativeFp8StreamK(long rows, long n, long k)
        => !BatchInvariantGemmForms && UseStreamK(Grid.Div(rows, NativeFp8Tile) * Grid.Div(n, NativeFp8Tile), Grid.Div(rows, NativeFp8Tile), k / NativeFp8Tile, s_fp8StreamKCost,
            NativeFp8FewerStreamKBlocks);

    /// <summary>
    /// True when the FP8 tensor-copy GEMM's stream-K launches may run on fewer blocks than SMs (<see cref="StreamKBlocks(long, long, long, bool)"/>,
    /// #898: on the RTX PRO 4500's 82 SMs [4096 → 1024] / [4096 → 512] at 138-512 rows 25-28 → 20-24 µs, [3072 → 768] 21-24 → 19-21 µs
    /// on 128-row tiles instead of 64-row ones; benchmarks.md section 311); <c>SHARPLIGHT_STREAM_K_FEWER_FP8=0</c> off.
    /// </summary>
    private static bool NativeFp8FewerStreamKBlocks => DiagnosticSwitches.StreamKFewerBlocksFp8 ?? true;

    /// <summary>
    /// True when some batch of <paramref name="minRows"/> to <paramref name="maxRows"/> rows runs the 128-row tiles of a single (or multi-output)
    /// FP8 GEMM stream-K (<see cref="NativeFp8StreamK"/>; probed at <see cref="NativeFp8ProbeRows"/>), so that launches never taking it
    /// compile no stream-K variants.
    /// </summary>
    private bool NativeFp8StreamKUsed(long n, long k, long minRows, long maxRows)
        => NativeFp8ProbeRows(minRows, maxRows).Any(r => NativeFp8TileRows(r, n, k, false) == NativeFp8Tile && NativeFp8StreamK(r, n, k));

    /// <summary>
    /// The row counts of <paramref name="minRows"/> to <paramref name="maxRows"/> at which the FP8 GEMM's tile choices
    /// (<see cref="NativeFp8TileRows"/>, <see cref="NativeFp8StreamK"/>) are probed to decide which variants to compile: both ends of every
    /// 64-row range (64 j + 1 and 64 j + 64) within the bounds, and the bounds. The estimates read the rows only as whole 64- and 128-row
    /// token tiles, so one row per range would do today; both ends keep every choice compiled if an estimate ever tells a part tile from
    /// whole ones (#1321: the f16 GEMM's did, and the stream-K configuration 128 rows select had no launch; #1848).
    /// </summary>
    private static IEnumerable<long> NativeFp8ProbeRows(long minRows, long maxRows)
    {
        if (maxRows < minRows)
        {
            yield break;
        }

        yield return minRows;
        for (long r = minRows / 64 * 64 + 1; r <= maxRows; r += 64)
        {
            if (r > minRows)
            {
                yield return r;
            }

            if (r + 63 > minRows && r + 63 < maxRows)
            {
                yield return r + 63;
            }
        }

        if (maxRows > minRows)
        {
            yield return maxRows;
        }
    }

    /// <summary>
    /// The token tile heights (<see cref="NativeFp8TileRows"/>) the batches of <paramref name="minRows"/> to <paramref name="maxRows"/> rows
    /// select outside the decode form's rows (<paramref name="decode"/>), probed at <see cref="NativeFp8ProbeRows"/>.
    /// </summary>
    private SortedSet<int> NativeFp8UsedTiles(long n, long k, long minRows, long maxRows, bool dual, bool tensorCopies, Func<long, bool> decode)
        => [.. NativeFp8ProbeRows(minRows, maxRows).Where(r => !decode(r)).Select(r => NativeFp8TileRows(r, n, k, dual, tensorCopies))];

    /// <summary>
    /// Test hook (#1848): the row counts of <paramref name="minRows"/> to <paramref name="maxRows"/> whose FP8 GEMM tile choice (above the
    /// decode form's rows when <paramref name="decodeForm"/>) or stream-K walk no compiled variant serves, given the probes of
    /// <see cref="NativeFp8Variants"/> and <see cref="NativeFp8StreamKUsed"/>; empty when every batch has its launch.
    /// </summary>
    internal static List<long> UnservedFp8Rows(GraphSegment segment, SlangCompiler compiler, LoweringOptions options, long n, long k, long minRows, long maxRows, bool dual,
        bool decodeForm)
    {
        var lowerer = new GraphLowerer(segment, compiler, options, DiagnosticSwitches.ArenaRule, []);
        bool Decode(long r) => decodeForm && r <= NativeFp8DecodeFormMaxRows;
        bool tensorCopies = lowerer.NativeFp8TensorCopies;
        var used = lowerer.NativeFp8UsedTiles(n, k, minRows, maxRows, dual, tensorCopies, Decode);
        bool streamKUsed = !dual && lowerer.NativeFp8StreamKUsed(n, k, minRows, maxRows);
        var unserved = new List<long>();
        for (long r = minRows; r <= maxRows; r++)
        {
            if (Decode(r))
            {
                continue;
            }

            int tile = lowerer.NativeFp8TileRows(r, n, k, dual, tensorCopies);
            if (!used.Contains(tile) || (!dual && tensorCopies && tile == NativeFp8Tile && lowerer.NativeFp8StreamK(r, n, k) && !streamKUsed))
            {
                unserved.Add(r);
            }
        }

        return unserved;
    }

    /// <summary>
    /// Launch variants of the hand-written FP8 GEMM for [<paramref name="n"/>, <paramref name="k"/>] weights (single, or dual with
    /// <paramref name="dualEpilogue"/>) reading activation rows whose dense scale copy has <paramref name="xcap"/> rows, for batches of
    /// <paramref name="minRows"/> to <paramref name="maxRows"/> rows: one per token tile height (<see cref="NativeFp8TileRows"/>).
    /// </summary>
    /// <paramref name="residual"/> (#1149): the prompt tiles add the residual rows (the argument after y) in their store (<c>F8N_RES</c>); only
    /// for launches above the decode forms' rows. With <paramref name="kSplit"/> too (#1648, batch-invariant serving): the store adds the
    /// residual to the slices' total.
    /// <paramref name="kSplit"/> above 1 (#1508, <see cref="BatchInvariantFp8Split"/>): the tiles sum that many K slices in each block
    /// (<c>F8N_SLICES</c>; the 128-row tiles on <c>gemm_fp8_tma.cu</c> where it has the slice form, <see cref="NativeFp8TmaSlices"/>, else on
    /// <c>gemm_fp8_native.cu</c>; the decode form's tiles above <see cref="BatchInvariantFp8SplitLaunchMaxRows"/> rows); the rows up to that
    /// are left to the split launch of <see cref="EmitNativeFp8SplitDecode"/> (no variants for them here).
    /// <paramref name="qcap"/> above 0 (#2348, <see cref="Fp8DecodeStoreMaxRows"/>; dual only): only the decode forms' variants (rows up to
    /// <see cref="NativeFp8DecodeFormMaxRows"/>), storing the E4M3 rows of their outputs (dense scale copy of that many rows) beside the f32 rows.
    private KernelVariant[] NativeFp8Variants(long n, long k, string? dualEpilogue, long xcap, long minRows, long maxRows, Func<Bindings, long> rows,
        bool uniformScales = false, bool? streamK = null, long y16Min = 0, bool residual = false, int kSplit = 1, ResidualBf16Rows res16 = default,
        long qcap = 0)
    {
        bool dual = dualEpilogue is not null;
        if (qcap > 0 && (!dual || residual || y16Min > 0 || kSplit > 1 || streamK is not null))
        {
            throw new InvalidOperationException("The FP8 decode forms store E4M3 rows only in the plain dual form.");
        }

        Dictionary<string, string>? nativeStore = null, decodeStore = null;
        if (qcap > 0)
        {
            string cap = qcap.ToString(CultureInfo.InvariantCulture);
            nativeStore = new() { ["F8N_QSTORE"] = "1", ["QCAP"] = cap };
            decodeStore = new() { ["F8D_QSTORE"] = "1", ["QCAP"] = cap };
        }

        if (residual && (dual || y16Min > 0 || minRows <= NativeFp8DecodeFormMaxRows))
        {
            throw new InvalidOperationException("The FP8 GEMMs add residual rows only in the single-matrix f32 form of their prompt tiles.");
        }

        if (kSplit > 1 && (dual || y16Min > 0 || NativeFp8DecodeColumns == NativeFp8Tile))
        {
            throw new InvalidOperationException("The FP8 GEMM sums K slices only in the single-matrix f32 form with a decode form.");
        }

        bool tensorCopies = NativeFp8TensorCopies && (kSplit == 1 || NativeFp8TmaSlices);
        Dictionary<string, string>? tileRes = residual || kSplit > 1 ? [] : null;
        if (residual)
        {
            tileRes!["F8N_RES"] = "1";
            res16.AddMacros(tileRes);
        }

        if (kSplit > 1)
        {
            tileRes!["F8N_SLICES"] = kSplit.ToString(CultureInfo.InvariantCulture);
        }

        int decodeColumns = NativeFp8DecodeColumns;
        bool decodeForm = decodeColumns != NativeFp8Tile && minRows <= NativeFp8DecodeFormMaxRows;
        bool Decode(long r) => decodeForm && r <= NativeFp8DecodeFormMaxRows;
        var used = qcap > 0 ? new SortedSet<int>() : NativeFp8UsedTiles(n, k, minRows, maxRows, dual, tensorCopies, Decode);
        var variants = used.SelectMany(tileRows =>
        {
            bool Serves(Bindings b) => rows(b) >= minRows && !Decode(rows(b)) && NativeFp8TileRows(rows(b), n, k, dual, tensorCopies) == tileRows;
            // Every batch the tiles serve from the bf16 rows on: the kernel has no f32 store path (Y16_ALL; gemm_fp8_tma.cu: Y16_MIN = 1).
            long tileMin = decodeForm ? NativeFp8DecodeFormMaxRows + 1 : minRows;
            if (tileRows == NativeFp8Tile && tensorCopies)
            {
                return streamK is true && !NativeFp8StreamKUsed(n, k, minRows, maxRows)
                    ? [] : NativeFp8TmaVariants(n, k, dualEpilogue, xcap, Serves, rows, uniformScales: uniformScales, streamK: streamK,
                        y16Min: y16Min > 0 ? [TmaY16Min(y16Min, tileMin)] : null, residual: residual, kSplit: kSplit, res16: res16);
            }

            if (streamK is true)
            {
                return [];
            }

            return [NativeFp8Variant(n, k, dualEpilogue, xcap, tileRows, NativeFp8Tile, Serves, rows, tileRes, y16Min: y16Min, y16All: y16Min > 0 && y16Min <= tileMin)];
        }).ToList();
        if (decodeForm && streamK is not true && kSplit > 1)
        {
            // The rows above the split launch's: the decode form's tiles summing the slices in each block.
            long launchMax = BatchInvariantFp8SplitLaunchMaxRows;
            if (launchMax < NativeFp8ShortTileMaxRows)
            {
                variants.Add(NativeFp8Variant(n, k, dualEpilogue, xcap, 32, decodeColumns,
                    b => rows(b) >= minRows && rows(b) > launchMax && rows(b) <= NativeFp8ShortTileMaxRows, rows, tileRes));
            }

            if (launchMax < NativeFp8DecodeFormMaxRows)
            {
                variants.Add(NativeFp8Variant(n, k, dualEpilogue, xcap, 64, decodeColumns,
                    b => rows(b) >= minRows && Decode(rows(b)) && rows(b) > Math.Max(launchMax, NativeFp8ShortTileMaxRows), rows, tileRes));
            }
        }
        else if (decodeForm && streamK is not true)
        {
            variants.Add(NativeFp8Variant(n, k, dualEpilogue, xcap, 64, decodeColumns, b => rows(b) >= minRows && Decode(rows(b)) && rows(b) > NativeFp8ShortTileMaxRows, rows,
                nativeStore));
            bool streaming = UseFp8DecodeKernel(n, k);
            bool Streams(long r) => streaming && r <= Fp8DecodeKernelMaxRows;
            int deep = NativeFp8DeepStages(decodeColumns);
            bool Deep(long r) => deep > 0 && r <= NativeFp8DeepMaxRows;
            variants.Add(NativeFp8Variant(n, k, dualEpilogue, xcap, 32, decodeColumns,
                b => rows(b) >= minRows && Decode(rows(b)) && rows(b) <= NativeFp8ShortTileMaxRows && !Streams(rows(b)) && !Deep(rows(b)), rows, nativeStore));
            if (deep > 0 && !Streams(Math.Min(NativeFp8DeepMaxRows, NativeFp8ShortTileMaxRows)))
            {
                variants.Add(NativeFp8Variant(n, k, dualEpilogue, xcap, 32, decodeColumns,
                    b => rows(b) >= minRows && Decode(rows(b)) && Deep(rows(b)) && !Streams(rows(b)), rows, nativeStore, stages: deep));
            }
            if (streaming)
            {
                variants.AddRange(Fp8DecodeVariants(n, k, dualEpilogue, b => rows(b) >= minRows && Decode(rows(b)) && Streams(rows(b)), rows, decodeStore));
            }
        }

        return [.. variants];
    }

    /// <summary>
    /// Most rows of the deeper cp.async ring of <c>gemm_fp8_native.cu</c>'s 32-row decode tiles (<see cref="NativeFp8DeepStages"/>, #1638;
    /// <c>SHARPLIGHT_NATIVE_FP8_DEEP_MAX_ROWS=n</c>). Only the batches no other decode form serves take it: under batch-invariant serving the
    /// dual gate / up pairs (single products of these rows run the split launch, where four stages made Qwen3-8B's q / o / down slower,
    /// 21.5 → 25.6 µs at 1 row); without the option <c>gemm_fp8_decode.cu</c> serves these rows. RTX 4090, Qwen3-8B-FP8 with the option
    /// (benchmarks/1638.md): decode at 1 / 4 / 8 rows 10.15 / 10.43 / 10.75 → 10.08 / 10.37 / 10.70 ms, 16 and 32 rows within noise.
    /// </summary>
    private static long NativeFp8DeepMaxRows => DiagnosticSwitches.NativeFp8DeepMaxRows ?? 16;

    /// <summary>
    /// Stages of the cp.async ring of <c>gemm_fp8_native.cu</c>'s 32-row decode tiles over <paramref name="columns"/> weight rows for
    /// batches of at most <see cref="NativeFp8DeepMaxRows"/> rows (#1638): <c>SHARPLIGHT_NATIVE_FP8_DEEP_STAGES</c> (default
    /// <see cref="NativeFp8DeepStagesDefault"/>), capped by one block's shared memory; 0 (the three-stage ring) when that is 3 or fewer.
    /// Four stages (50.7 KB) leave one block per SM on 100 KB SMs; 5-8 measured no better. The stages change only when K blocks are
    /// copied, not the sums, so a batch-invariant product keeps its bits.
    /// </summary>
    private int NativeFp8DeepStages(int columns)
    {
        int fit = (int)Math.Min(_opt.MaxSharedMemory / ((32L + columns) * 132), 16);
        int stages = Math.Min(fit, DiagnosticSwitches.NativeFp8DeepStages ?? NativeFp8DeepStagesDefault);
        return stages > 3 ? stages : 0;
    }

    /// <summary>Default most stages of the deep decode ring (<see cref="NativeFp8DeepStages"/>).</summary>
    private const int NativeFp8DeepStagesDefault = 4;

    /// <summary>Most rows the hand-written FP8 GEMM's decode form (<see cref="NativeFp8DecodeColumns"/>, one 64-row token tile) serves.</summary>
    private const long NativeFp8DecodeFormMaxRows = 64;

    /// <summary>
    /// Weight rows per tile of the hand-written FP8 GEMM's decode form: batches of at most 64 rows (one token tile) on 64-row weight
    /// tiles, twice the blocks of the 128-row tiles for the same weights, so the last of the 2-5 block waves is shorter. RTX PRO 4500,
    /// Qwen3-8B-FP8 at 64 sequences (GPU µs per layer against the generated fp8 GEMM with split-K): gate / up 147.5 → 134.6, down
    /// 75.3 + 2.8 → 69.4, o 30.1 + 2.8 → 24.4; step 17.06 → 16.47 ms. 128-row weight tiles from 17 rows: 17.10 ms.
    /// <c>SHARPLIGHT_NATIVE_FP8_DECODE_BN=128</c> turns the decode form off.
    /// </summary>
    private static int NativeFp8DecodeColumns => DiagnosticSwitches.NativeFp8DecodeColumns ?? 64;

    /// <summary>
    /// Rows from which the hand-written FP8 GEMM's decode form (<see cref="NativeFp8DecodeColumns"/>) serves: below, the skinny GEMM.
    /// RTX PRO 4500, Qwen3-8B-FP8 decode steps (GPU ms): with 64-row token tiles from 32 rows (§63-67) 24 sequences 14.22 → 14.61
    /// (from 17 rows), 32: 14.90 → 14.71; with the 32-row token tiles (<see cref="NativeFp8ShortTileMaxRows"/>) from 9 rows, against
    /// the skinny GEMM and the generated fp8 GEMM's K split: 12 sequences 13.06-13.18 → 12.44-12.52, 16: 13.53-13.69 → 12.91-12.95,
    /// 20: 13.98 → 12.97, 24: 14.15-14.18 → 13.17-13.18 (with the q / k / v multi-output form), 32: 14.74-14.78 → 13.77-13.78.
    /// </summary>
    private const long NativeFp8DecodeMinRows = 9;

    /// <summary>
    /// Most rows the hand-written FP8 GEMM's decode form runs on 32-row token tiles (three stages, 38 KB: two blocks per SM) instead of
    /// 64-row tiles. bench/s57_gemm at 16 / 32 rows (µs, after an L2 flush, 64-row → 32-row token tiles): [4096 → 4096] 41 / 35 → 29 / 29,
    /// gate / up [4096 → 2 x 12288] 170 / 162 → 141 / 143, down [12288 → 4096] 92 / 84 → 84 / 82.
    /// </summary>
    private const long NativeFp8ShortTileMaxRows = 32;

    /// <summary>
    /// Rows from which the hand-written FP8 GEMM serves a matmul: from <see cref="NativeFp8DecodeMinRows"/> on its decode form when
    /// <paramref name="decode"/> (not a member of a multi-output q / k / v GEMM, which is faster at decode sizes: 43.4 against 51.8 µs per
    /// Qwen3-8B layer), else from <see cref="NativeGemmMinRows"/>.
    /// </summary>
    private static long NativeFp8MinRows(bool decode)
        => decode && NativeFp8DecodeColumns != NativeFp8Tile && DiagnosticSwitches.NativeGemmMinRows is null ? NativeFp8DecodeMinRows : NativeGemmMinRows;

    /// <summary>
    /// A launch variant of <c>gemm_fp8_native.cu</c> with tiles of <paramref name="tileRows"/> tokens and <paramref name="columns"/> weight
    /// rows, with the <paramref name="extra"/> macros (the multi-output form's); with <paramref name="y16Min"/> it stores its output as bf16
    /// at steps of that many rows or more (<c>Y16_MIN</c>, #1247; see <see cref="GemmOutputBf16MinRows"/>), at every step it serves with
    /// <paramref name="y16All"/> (<c>Y16_ALL</c>: no f32 store path; the RTX 4090 ran z's [1024 → 2048] at 2,048 rows 2 µs slower with the
    /// runtime branch).
    /// </summary>
    /// <paramref name="kSplit"/> above 1 (with <c>F8N_KS</c> in <paramref name="extra"/>): the grid's z covers the K slices.
    private KernelVariant NativeFp8Variant(long n, long k, string? dualEpilogue, long xcap, int tileRows, int columns, Func<Bindings, bool> serves,
        Func<Bindings, long> rows, IReadOnlyDictionary<string, string>? extra = null, long y16Min = 0, bool y16All = false, int kSplit = 1,
        int stages = 0)
    {
        bool dual = dualEpilogue is not null;
        if (y16Min > 0 && (dual || extra is not null))
        {
            throw new InvalidOperationException("gemm_fp8_native.cu stores bf16 outputs only in its single-matrix form.");
        }

        var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("XCAP", xcap), ("F8N_BM", tileRows), ("DUAL", dual ? 1 : 0));
        if (y16Min > 0)
        {
            macros["Y16_MIN"] = y16Min.ToString(CultureInfo.InvariantCulture);
            if (y16All)
            {
                macros["Y16_ALL"] = "1";
            }
        }

        foreach (var (name, value) in extra ?? new Dictionary<string, string>())
        {
            macros[name] = value;
        }

        if (columns != NativeFp8Tile)
        {
            macros["F8N_BN"] = columns.ToString(CultureInfo.InvariantCulture);
            if ((DiagnosticSwitches.Fp8L2Prefetch ?? NativeFp8DecodeL2Blocks) is > 0 and var l2)
            {
                macros["F8N_L2"] = l2.ToString(CultureInfo.InvariantCulture);
            }
        }

        if (NativeFp8BlockScaledTiles)
        {
            macros["F8N_BLOCK_SCALED"] = "1";
            macros["SL_FAMILY_ARCH"] = "1";
            if (DiagnosticSwitches.Fp8MmaAdd)
            {
                macros["F8N_KADD"] = "1";
            }
        }

        // The plain tiles and their E4M3 row store (#2348), not the K splits, slices or multi-output forms.
        bool plain = extra is null || extra.Keys.All(key => key is "F8N_QSTORE" or "QCAP");
        if (stages == 0 && tileRows == 64 && columns != NativeFp8Tile && plain && NativeFp8TwoBlockDecode(n / (dual ? columns / 2 : columns)))
        {
            stages = NativeFp8TwoBlockStages;
        }

        if (stages > 0)
        {
            macros["F8N_STAGES"] = stages.ToString(CultureInfo.InvariantCulture);
        }
        else
        {
            stages = NativeFp8DecodeStages(tileRows);
        }

        var kernel = _compiler.CompileCuda("gemm_fp8_native.cu", Fp8GroupStorePrefix(macros, dualEpilogue ?? ""), "gemm_fp8_native", NativeFp8Threads, stages * (tileRows + columns) * 132,
            _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
        if (y16Min > 0)
        {
            _bf16StoreKernels.Add(kernel);
        }

        return new KernelVariant(serves, kernel, b => new Grid(Grid.Div(rows(b), tileRows), Grid.Div(n, dual ? columns / 2 : columns), (uint)kSplit));
    }

    /// <summary>
    /// True when the 64-row decode tiles of <c>gemm_fp8_native.cu</c> over <paramref name="tiles"/> weight tiles run with
    /// <see cref="NativeFp8TwoBlockStages"/> stages, two blocks per SM, instead of the four-stage ring's one (#2027): where the blocks fill
    /// more than one wave of one block per SM but at most two waves of two, so every block is resident from the start and no SM waits
    /// for a second wave's start-up (every K block is copied as before: the same sums, bit for bit). Only the plain tiles (not the K
    /// splits, slices or multi-output forms). RTX 5090 at 64 rows (µs per launch, rotating cold weights in a CUDA graph, benchmarks/2027.md):
    /// Gemma 4 E4B gate / up [2560 → 2 x 10240] (320 tiles) 36.7 → 35.4, [2560 → 2 x 9728] (304) 35.1 → 33.8, [2048 → 2 x 6144] (192;
    /// tail split before) 21.0 → 18.5, [4096 → 12288] single (192) 44.9 → 34.6; above two waves the four stages stay faster (Qwen3-8B
    /// gate / up, 384 tiles: 81.3 against the tail split's 68.0). <c>SHARPLIGHT_FP8_DECODE_TWO_BLOCKS=0</c> turns it off.
    /// </summary>
    private bool NativeFp8TwoBlockDecode(long tiles)
    {
        long units = _opt.ComputeUnits;
        long stageBytes = NativeFp8TwoBlockStages * (64L + NativeFp8DecodeColumns) * 132;
        return (DiagnosticSwitches.Fp8DecodeTwoBlocks ?? true) && units > 0 && tiles > units && tiles <= 2 * units
            && (_opt.MaxSharedMemory + 1024) / (stageBytes + 1024) >= 2;
    }

    /// <summary>Stages of the 64-row decode tiles' ring in two blocks per SM (<see cref="NativeFp8TwoBlockDecode"/>).</summary>
    private const int NativeFp8TwoBlockStages = 2;

    /// <summary>Default stages of the cp.async ring of <c>gemm_fp8_native.cu</c>'s tiles of <paramref name="tileRows"/> tokens (its F8N_STAGES default).</summary>
    private static int NativeFp8DecodeStages(int tileRows) => tileRows == 64 ? 4 : 3;

    /// <summary>
    /// K blocks of its weight rows each block of the decode form asks L2 for before it waits for the launch that writes x (when it runs
    /// as that launch's programmatic dependent): 0 for none.
    /// </summary>
    private const int NativeFp8DecodeL2Blocks = 0;

    /// <summary>
    /// Most rows the register-streaming FP8 decode GEMM (<c>gemm_fp8_decode.cu</c>) serves: 16 rows on two 8-token fragments
    /// (<c>SHARPLIGHT_FP8_DECODE_MAX_ROWS=32</c>: up to 32 on four). #1109, RTX 5090: four token fragments do not pay. Per launch
    /// (BenchTests.MatMulPrefill at 32 rows against the 32-row token tiles of <c>gemm_fp8_native.cu</c>) gate / up [4096 → 2 x 12288]
    /// 79 → 71 µs, [5120 → 2 x 17408] 122 → 121, but single and q / k / v products of K 4096-6144 slower ([4096 → 4096] 13 → 18,
    /// [4096 → 6144] 20 → 25); with the dual pairs alone on it, Qwen3-8B-FP8 decode steps at 24 / 32 rows 7.43 / 7.89 → 7.53-7.66 /
    /// 7.75-7.79 ms (the kernel's time hardly depends on the rows, the 32-row tiles' grows with them).
    /// </summary>
    private static long Fp8DecodeKernelMaxRows => DiagnosticSwitches.Fp8DecodeMaxRows is 32 ? 32 : 16;

    /// <summary>
    /// Warps the register-streaming FP8 decode GEMM aims for: enough weight loads in flight on every SM. Configurations that would
    /// have fewer with four weight fragments per warp keep two (<see cref="Fp8DecodeConfig"/>).
    /// </summary>
    private const long Fp8DecodeKernelWarps = 512;

    /// <summary>
    /// True when batches of at most <see cref="Fp8DecodeKernelMaxRows"/> rows of the hand-written FP8 GEMM's decode form run on
    /// <c>gemm_fp8_decode.cu</c>: weight rows streamed into registers by every warp, no shared-memory stages, K split across the warps
    /// of a block. Single matmuls and the dual gate / up pair (#1109: RTX 5090 at 16 rows, µs per launch with the split of
    /// <see cref="Fp8DecodeConfig"/>, against the 32-row token tiles of <c>gemm_fp8_native.cu</c>: Qwen3-8B gate / up [4096 → 2 x 12288]
    /// 85 → 66, Qwen3.8-27B [5120 → 2 x 17408] 135 → 114; benchmarks.md §345). <c>SHARPLIGHT_FP8_DECODE_KERNEL=0</c> keeps
    /// <c>gemm_fp8_native.cu</c>.
    /// </summary>
    private bool UseFp8DecodeKernel(long n, long k) => !BatchInvariantGemmForms && (DiagnosticSwitches.Fp8DecodeKernel ?? true) && n % 128 == 0 && k % 512 == 0;

    /// <summary>
    /// The configuration of <c>gemm_fp8_decode.cu</c> for [<paramref name="n"/>, <paramref name="k"/>] weights (<paramref name="dual"/>:
    /// a gate / up pair, n outputs of both) on <paramref name="tokenFragments"/> 8-token fragments: K split over the most warps of a row
    /// tile up to 8 (a divisor of the K blocks), four weight fragments per warp (64 rows; dual 32 outputs of both matrices) while the
    /// launch keeps <see cref="Fp8DecodeKernelWarps"/> warps and the split's partial sums fit in shared memory, else two. With a split of
    /// 1, up to 4 row tiles per block. #1109, RTX 5090 at 16 rows (µs back to back over weight copies, bench/s84_fp8dec, against the
    /// split to ~512 warps of two fragments before): down [12288 → 4096] 40.8 → 34.3, [17408 → 5120] 68.0 → 58.0, [6144 → 5120]
    /// 24.6 → 22.0, gate / up [5120 → 2 x 17408] 130.8 → 113.4, [4096 → 2 x 12288] 70.2 → 65.9, q / k / v [5120 → 16384] 63.5 → 53.9.
    /// At 32 rows four fragments of weights with four of tokens overflow the split's 48 KB and run slower with a split of 4
    /// ([12288 → 4096] 55.8 against 35.1 µs with two fragments and a split of 8).
    /// </summary>
    private static (int Fragments, int Split, int RowTilesPerBlock) Fp8DecodeConfig(long n, long k, bool dual, int tokenFragments)
    {
        long blocksK = k / 128;
        int split = new[] { 8, 6, 4, 3, 2, 1 }.First(s => blocksK % s == 0);
        int fragments = tokenFragments <= 2 && n / (dual ? 32 : 64) * split >= Fp8DecodeKernelWarps ? 4 : 2;
        long rowTiles = n / (dual ? 8 * fragments : 16 * fragments);
        int rowTilesPerBlock = split == 1 ? 4 : 1;
        while (rowTiles % rowTilesPerBlock != 0)
        {
            rowTilesPerBlock /= 2;
        }

        return (fragments, split, rowTilesPerBlock);
    }

    /// <summary>
    /// The launch variants of <c>gemm_fp8_decode.cu</c> for the batches <paramref name="serves"/> accepts: two token fragments up to 16
    /// rows, four above (<see cref="Fp8DecodeKernelMaxRows"/>), each in the configuration of <see cref="Fp8DecodeConfig"/>, with the
    /// <paramref name="extra"/> macros (the multi-output form's).
    /// </summary>
    private KernelVariant[] Fp8DecodeVariants(long n, long k, string? dualEpilogue, Func<Bindings, bool> serves, Func<Bindings, long> rows,
        IReadOnlyDictionary<string, string>? extra = null)
        => [Fp8DecodeVariant(n, k, dualEpilogue, 2, b => serves(b) && rows(b) <= 16, extra),
            .. Fp8DecodeKernelMaxRows > 16 ? [Fp8DecodeVariant(n, k, dualEpilogue, 4, b => serves(b) && rows(b) > 16, extra)] : (KernelVariant[])[]];

    /// <summary>
    /// A launch variant of <c>gemm_fp8_decode.cu</c> on <paramref name="tokenFragments"/> 8-token fragments in the configuration of
    /// <see cref="Fp8DecodeConfig"/>, with the <paramref name="extra"/> macros (the multi-output form's).
    /// </summary>
    private KernelVariant Fp8DecodeVariant(long n, long k, string? dualEpilogue, int tokenFragments, Func<Bindings, bool> serves,
        IReadOnlyDictionary<string, string>? extra)
    {
        bool dual = dualEpilogue is not null;
        var (fragments, split, rowTilesPerBlock) = Fp8DecodeConfig(n, k, dual, tokenFragments);
        // One-fragment launches (the skinny GEMM's rows, #2193) stream their weights through cp.async rings where K allows.
        var streamed = tokenFragments == 1 ? Fp8DecodeStreamed(k) : null;
        int sharedBytes = 0;
        if (streamed is { } s)
        {
            (fragments, split, rowTilesPerBlock, sharedBytes) = (s.Fragments, s.Split, 1, s.SharedBytes);
        }

        long rowTiles = n / (dual ? 8 * fragments : 16 * fragments);
        var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("DUAL", dual ? 1 : 0), ("F8D_NT", tokenFragments), ("F8D_RF", fragments),
            ("F8D_KS", split), ("F8D_RT", rowTilesPerBlock));
        if (streamed is { } ring)
        {
            macros["F8D_SMEM"] = "1";
            macros["F8D_SB"] = ring.StageBlocks.ToString(CultureInfo.InvariantCulture);
            macros["F8D_STAGES"] = ring.Stages.ToString(CultureInfo.InvariantCulture);
        }
        foreach (var (name, value) in extra ?? new Dictionary<string, string>())
        {
            macros[name] = value;
        }

        if (DiagnosticSwitches.Fp8L2Prefetch is > 0 and var l2)
        {
            macros["F8D_L2"] = l2.ToString(CultureInfo.InvariantCulture);
        }

        var kernel = _compiler.CompileCuda("gemm_fp8_decode.cu", Fp8GroupStorePrefix(macros, dualEpilogue?.Replace("F8N_EPI2", "F8D_EPI2", StringComparison.Ordinal) ?? ""), "gemm_fp8_decode",
            32 * split * rowTilesPerBlock, sharedBytes, _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
        uint tiles = (uint)(rowTiles / rowTilesPerBlock);
        return new KernelVariant(serves, kernel, _ => new Grid(tiles));
    }

    /// <summary>Threads per block of <c>gemm_fp8_tma.cu</c>: 2 x 4 computing warps and the copy warp.</summary>
    private const int NativeFp8TmaThreads = 288;

    /// <summary>
    /// True when the grouped E4M3 weight <paramref name="weight"/>, read whole as <paramref name="w"/>, has one scale per K block for each
    /// of its 128-row groups (<see cref="Sharplight.Models.WeightInfo.ScaleRowBlock"/> a multiple of 128: checkpoints with 128 x 128 scale blocks), so the
    /// FP8 GEMM may read one weight scale per group (<c>F8N_WUNI</c>).
    /// </summary>
    private static bool UniformFp8ScaleGroups(Value? weight, TensorRef w)
        => weight?.Weight is { ScaleRowBlock: > 0 } info && info.ScaleRowBlock % WeightRepacker.Fp8GroupRows == 0 && w.Type == ShaderTypes.F8E4M3_B128G
           && info.Shape.Rank == 2 && w.Rank == 2 && w.Shape[0] == info.Shape[0].Fixed;

    /// <summary>Threads per block of <c>gemm_fp8_tma.cu</c> with <c>F8N_WG</c>: 2 x 4 computing warps and the copy warpgroup.</summary>
    private const int NativeFp8TmaWarpgroupThreads = 384;

    /// <summary>
    /// True when <c>gemm_fp8_tma.cu</c> runs with a copy warpgroup (<c>F8N_WG</c>, <see cref="DeviceFeatures.RegisterReallocation"/>):
    /// the four copy warps keep 40 registers and hand the rest to the eight computing warps (232 instead of the 168 per thread that a
    /// 288-thread block gets, since the register file is split by warps per scheduler). The promotion's accumulators then leave room
    /// for the E4M3 store (<see cref="Fp8StoreMinRows"/>) with the f32 scales too. <c>SHARPLIGHT_FP8_WG=0</c> keeps the 9-warp form (see
    /// <see cref="DiagnosticSwitches.Fp8CopyWarpgroup"/>).
    /// </summary>
    private bool NativeFp8CopyWarpgroup => DiagnosticSwitches.Fp8CopyWarpgroup && NativeFp8TensorCopies && _opt.Has(DeviceFeatures.RegisterReallocation);

    /// <summary>
    /// True when the 128-row tiles of a batch-invariant FP8 product with a fixed K split (<see cref="BatchInvariantFp8Split"/>) run on
    /// <c>gemm_fp8_tma.cu</c> with <c>F8N_SLICES</c> (#1640) instead of <c>gemm_fp8_native.cu</c>'s 128-row tiles: with the copy warpgroup only
    /// (<see cref="NativeFp8CopyWarpgroup"/>), since the slices' running total holds another 64 floats per thread beside the accumulators,
    /// which the 168 registers of the 9-warp form cannot. Both kernels' sliced tiles give the same bits. <c>SHARPLIGHT_FP8_TMA_SLICES=0</c> off.
    /// </summary>
    private bool NativeFp8TmaSlices => DiagnosticSwitches.NativeFp8TmaSlices && NativeFp8CopyWarpgroup;

    /// <summary>Dynamic shared memory of <c>gemm_fp8_tma.cu</c>: three stages of 256 rows of 128 codes, two slots of 256 scales, eight barriers.</summary>
    private const int NativeFp8TmaSharedBytes = 3 * 256 * 128 + 2 * 256 * 4 + 64;

    /// <summary>
    /// True when the hand-written FP8 GEMM's 128-row tiles run on its warp-specialized form with tensor copies (<c>gemm_fp8_tma.cu</c>,
    /// <see cref="DeviceFeatures.TensorCopies"/>): persistent blocks, a copy warp and full / empty barriers instead of per-thread
    /// asynchronous copies and a block barrier per K block (Qwen3-8B-FP8 prefill +8-9 % at 512-8192 rows on the RTX PRO 4500
    /// Blackwell, benchmarks.md section 57). Disabling <c>tensor_copies</c> or <c>SHARPLIGHT_FP8_TMA=0</c> keeps
    /// <c>gemm_fp8_native.cu</c>.
    /// </summary>
    private bool NativeFp8TensorCopies => DiagnosticSwitches.NativeFp8Tma && _opt.Has(DeviceFeatures.TensorCopies) && _opt.MaxSharedMemory >= NativeFp8TmaSharedBytes;

    /// <summary>
    /// Rows from which the dual FP8 GEMM stores E4M3 rows (<see cref="Fp8StoreMinRows"/>) under batch-invariant serving (#1697, benchmarks/1697.md): the store walks pairs of 64-output
    /// tiles, half as many work units as the f32 form, and its tiles took Qwen3-8B-FP8's gate / up 165 → 197 µs at 512 rows (2.3 waves of
    /// pairs on the RTX 5090's 170 SMs) against the ~15 µs of down's quantize_fp8 it saves; whole steps 768 rows +0.5 ms, 1,024-1,280
    /// about even, 1,536 / 1,792 / 2,048 rows -0.7 / -1.2 / -0.5 ms.
    /// </summary>
    private const long BatchInvariantFp8StoreMinRows = 1536;

    /// <summary>
    /// The smallest step from which the dual FP8 GEMM of a gate / up pair writing <paramref name="output"/> (f32 rows <paramref name="y"/>
    /// of <paramref name="n"/> values) stores E4M3 activation rows for the FP8 GEMMs reading it instead of f32 rows that a separate
    /// <c>quantize_fp8</c> launch turns into the same codes and scales (<c>QOUT</c> of <c>gemm_fp8_tma.cu</c>: bit for bit the same, so
    /// the next GEMM's inputs do not change; the f32 round trip and the launch go). Only in the block-scaled mode
    /// (<see cref="Fp8BlockScaled"/>) or with the copy warpgroup (<see cref="NativeFp8CopyWarpgroup"/>): the 9-warp promoting form holds
    /// the first tile's outputs next to its per-block accumulators and spills at the 168 registers per thread that 288-thread blocks get
    /// (Qwen3-8B-FP8 gate / up at 2,048 rows 1,494 → 1,713 µs, benchmarks.md section 86). long.MaxValue when that does not apply: without a
    /// CUDA epilogue, when a reader is not an FP8 GEMM or the value is a segment output, or with <c>SHARPLIGHT_FP8_QSTORE_MIN_ROWS=0</c>.
    /// The caller checks that the 128-row tiles run on tensor copies.
    /// </summary>
    private long Fp8StoreMinRows(Value? output, TensorRef y, long n, string? cudaEpilogue)
    {
        // Plain compiles: from the hand-written GEMM's rows, at the steps Fp8StoreServes selects (#1779).
        long min = DiagnosticSwitches.Fp8StoreMinRows ?? (BatchInvariantGemmForms ? BatchInvariantFp8StoreMinRows : NativeGemmMinRows);
        // Batch-invariant serving (#1697): the store's codes and scales are quantize_fp8's on the same f32 outputs (f8n_qscale / f8n_e4m3 =
        // e4m3_group_scale / e4m3_code; a group's maximum does not depend on the order it is taken in), and every tile form sums the
        // outputs alike, so the decode rows' quantize_fp8 and the prompt rows' store agree bit for bit.
        if (min <= 0 || (BatchInvariantGemmForms && !DiagnosticSwitches.BatchInvariantFp8Store) || !(Fp8BlockScaled || NativeFp8CopyWarpgroup)
            || !Fp8StorableOutput(output, y, n, cudaEpilogue))
        {
            return long.MaxValue;
        }

        return Math.Max(min, NativeGemmMinRows);
    }

    /// <summary>
    /// True when the dual FP8 pair's output <paramref name="output"/> (f32 rows <paramref name="y"/> of <paramref name="n"/> values) may be
    /// stored as its readers' E4M3 rows (<see cref="Fp8StoreMinRows"/>, <see cref="Fp8DecodeStoreMaxRows"/>): a CUDA epilogue, dense f32 rows in
    /// the arena, n a multiple of 128, no other copy registered, not a segment output, and FP8 GEMMs as its only readers.
    /// </summary>
    private bool Fp8StorableOutput([NotNullWhen(true)] Value? output, TensorRef y, long n, [NotNullWhen(true)] string? cudaEpilogue)
        => output is not null && cudaEpilogue is not null && n % 128 == 0 && y.Type == DataType.F32 && y.IsDense && y.Buffer == _arena
            && RootOf(output) == output && !_fp8Copies.ContainsKey(output) && !_seg.Outputs.Any(o => RootOf(o) == output)
            && PrefillCopyCode(output, n)?.Code == ActivationCode.Fp8;

    /// <summary>
    /// Most rows at which the decode forms of the dual FP8 pair of [<paramref name="n"/>, <paramref name="k"/>] store their readers' E4M3 rows
    /// beside the f32 rows (#2348, benchmarks/2348.md; <c>F8N_QSTORE</c> / <c>F8D_QSTORE</c>, <c>fp8_group_store.cu</c>), 0 for none: the block
    /// completing a 128-value group quantizes it from the f32 rows it reads back from L2, so the codes and scales are quantize_fp8's bit for
    /// bit and the readers' quantize_fp8 launch goes. By default the rows of <c>gemm_fp8_decode.cu</c> (<see cref="Fp8DecodeKernelMaxRows"/>),
    /// whose small blocks share the SMs and hide each block's arrival (Gemma 4 E4B FP8 on the RTX 4090 at 16 rows: the pair +1.2 µs, down's
    /// quantize_fp8 -1.8 µs per layer); <c>gemm_fp8_native.cu</c>'s decode tiles and tail split (up to <see cref="NativeFp8DecodeFormMaxRows"/>,
    /// <c>SHARPLIGHT_FP8_DECODE_QSTORE=2</c>) run one or two blocks per SM in waves: their blocks only signal and a designated block per group
    /// quantizes it (#2421, benchmarks/2421.md), but the split groups' pass at the end of the last wave still costs more than down's
    /// quantize_fp8 saves (64 rows: the pair +2.7 µs against -2.4 µs, the step +0.03 ms; 24-32 rows level). The RTX PRO 6000 (188 SMs,
    /// #2466, benchmarks/2466.md) keeps it off on every form: plain 32-row tiles (Gemma 4 E4B, 24-32 rows) +0.5 ms per step (down's GEMM as a
    /// dependent launch of the storing pair), the two-block form (40-64 rows) level to +0.06 ms, the tail split (Qwen3-8B) +0.2 ms at 40-64
    /// rows and -0.19 ms at 24-32 rows only by avoiding a dependent-launch loss of the default (#2975). Not under batch-invariant serving nor without the decode form; the output
    /// conditions of <see cref="Fp8StorableOutput"/>. <c>SHARPLIGHT_FP8_DECODE_QSTORE=0</c> turns it off.
    /// </summary>
    private long Fp8DecodeStoreMaxRows(Value? output, TensorRef y, long n, long k, string? cudaEpilogue)
    {
        int mode = DiagnosticSwitches.Fp8DecodeStore ?? 1;
        if (mode <= 0 || BatchInvariantGemmForms || NativeFp8DecodeColumns == NativeFp8Tile || !Fp8StorableOutput(output, y, n, cudaEpilogue))
        {
            return 0;
        }

        return mode >= 2 ? NativeFp8DecodeFormMaxRows : UseFp8DecodeKernel(n, k) ? Fp8DecodeKernelMaxRows : 0;
    }

    private BufferDecl? _fp8StoreArrivals;

    /// <summary>
    /// The decode store's group counters (<see cref="Fp8DecodeStoreMaxRows"/>) for outputs of <paramref name="n"/> values: one u32 per 128-value
    /// group, zero at load; the block completing a group resets its counter, so the launches (one after the other) share the buffer.
    /// </summary>
    private TensorRef Fp8StoreArrivals(long n)
    {
        long bytes = Math.Max(16, n / 128 * 4);
        if (_fp8StoreArrivals is not { } buffer || buffer.Bytes < bytes)
        {
            buffer = _fp8StoreArrivals = NewBuffer(BufferKind.Weight, "const:fp8-qstore-arrivals", bytes, init: new byte[bytes]);
        }

        return new TensorRef(buffer, 0, DataType.U32, [bytes / 4], [1], null);
    }

    /// <summary>
    /// The CUDA source placed in front of an FP8 decode kernel compiled with the E4M3 row store (<c>F8N_QSTORE</c> / <c>F8D_QSTORE</c> in
    /// <paramref name="macros"/>, see <see cref="Fp8DecodeStoreMaxRows"/>): <c>fp8_group_store.cu</c>, then <paramref name="prefix"/>.
    /// </summary>
    private static string Fp8GroupStorePrefix(IReadOnlyDictionary<string, string> macros, string prefix)
        => macros.ContainsKey("F8N_QSTORE") || macros.ContainsKey("F8D_QSTORE") ? KernelLibrary.ReadSource("fp8_group_store.cu") + "\n" + prefix : prefix;

    /// <summary>
    /// Waves of the dual FP8 pair's f32 walk from which its E4M3 store (<see cref="Fp8StoreMinRows"/>) pays even where the tile-pair walk
    /// takes one more wave (<see cref="Fp8StoreServes"/>; #1779, benchmarks/1779.md).
    /// </summary>
    private const long Fp8StoreTailWaves = 12;

    /// <summary>
    /// True when the dual FP8 pair of <paramref name="n"/> outputs stores its readers' E4M3 rows at a step of <paramref name="rows"/> rows
    /// (from <see cref="Fp8StoreMinRows"/> on). The store (<c>QOUT</c> of <c>gemm_fp8_tma.cu</c>) walks pairs of 64-output tiles, half
    /// as many work units of about twice the time as the f32 form's, on one persistent block per SM: with P = ceil(rows / 128) · n / 128 pairs
    /// on S SMs it takes 2 · ceil(P / S) f32-unit waves against the f32 walk's ceil(2 P / S). Where those are equal (the pair walk's last
    /// wave more than half full) the store only saves (the f32 round trip and down's quantize_fp8); where the pair walk takes one wave
    /// more, that wave outweighs the saving until the f32 walk has <see cref="Fp8StoreTailWaves"/> waves (Qwen3-8B-FP8 gate / up on the
    /// RTX 5090's 170 SMs, BatchBench prompt steps: 192 / 256 / 512 / 768 / 1,152 rows (f32 walk 3 / 3 / 5 / 7 / 11 waves) +1.2 / +0.8 /
    /// +0.35 / +0.15 / +0.0 ms with the store, 1,408 / 1,664 / 2,048 rows (13 / 15 / 19 waves) -0.4 / -0.3 / -0.7 ms; where the walks
    /// are even, 96 / 128 / 384 / 640 / 896 / 1,280 / 1,920 rows -0.3 / -0.4 / -0.3 / -0.35 / -0.45 / -0.5 / -0.8 ms; benchmarks/1779.md). Steps from the row count the
    /// <c>SHARPLIGHT_FP8_QSTORE_MIN_ROWS</c> override sets and batch-invariant steps (<see cref="BatchInvariantFp8StoreMinRows"/>) skip the rule.
    /// </summary>
    private bool Fp8StoreServes(long rows, long n)
    {
        if (DiagnosticSwitches.Fp8StoreMinRows is not null || BatchInvariantGemmForms)
        {
            return true;
        }

        long sms = Math.Max(1, _opt.ComputeUnits);
        long pairs = Grid.Div(rows, NativeFp8Tile) * Grid.Div(n, NativeFp8Tile);
        long unitWaves = Grid.Div(2 * pairs, sms);
        return 2 * Grid.Div(pairs, sms) <= unitWaves || unitWaves >= Fp8StoreTailWaves;
    }

    /// <summary>
    /// One row count per 128-row band of <paramref name="minRows"/> to <paramref name="maxRows"/> (and the bounds): <see cref="Fp8StoreServes"/>
    /// reads the rows only as whole 128-row tiles.
    /// </summary>
    private static IEnumerable<long> Fp8StoreProbeRows(long minRows, long maxRows)
    {
        if (maxRows < minRows)
        {
            yield break;
        }

        yield return minRows;
        for (long r = (minRows + 127) / 128 * 128 + 1; r <= maxRows; r += 128)
        {
            yield return r;
        }

        yield return maxRows;
    }

    /// <summary>
    /// True when the 128-row tiles of the FP8 GEMM run on the block-scaled MMA (<c>gemm_fp8_tma.cu</c> with <c>F8N_BLOCK_SCALED</c>,
    /// <see cref="DeviceFeatures.BlockScaledFp8"/>):
    /// the products accumulate in the tensor cores over the whole of K, with the scales as UE8M0 exponents. That needs power-of-two scales,
    /// so in this mode every E4M3 activation row gets them (<c>E4M3_UE8M0</c>, e4m3.slang) and the grouped E4M3 weights are requantized to
    /// them at load (<see cref="WeightRepack.Fp8B128GroupedUe8m0"/>; rows whose blocks share one scale keep it exactly and the GEMM's
    /// epilogue applies its mantissa, #1339); every other kernel reads the same values, so decode and prompt steps agree. A numerics change (benchmarks.md sections 86.3 and 89.4), on by default since 2026-11-23 wherever it applies: a device with
    /// the feature and the hand-written FP8 GEMM, and a segment with matrices of block-scaled E4M3 weights in 128-value scale groups that
    /// the GEMM reads (<see cref="NativeFp8GroupedWeight"/>); segments without such weights compile as before. Turned off per load by
    /// disabling the feature (<c>TaskLoadOptions.BlockScaledFp8</c> = false) or for the process by <c>SHARPLIGHT_FP8_BLOCK_SCALED=0</c>.
    /// </summary>
    /// <remarks>
    /// Batch-invariant serving (<see cref="BatchInvariantFp8"/>, #1507) keeps the mode: <c>gemm_fp8_native.cu</c>'s tiles, which serve its
    /// decode rows (and every row of a product with a fixed K split), then run the block-scaled MMA too (<see cref="NativeFp8BlockScaledTiles"/>),
    /// so each output sums its K blocks alike on every tile form of both kernels.
    /// </remarks>
    private bool Fp8BlockScaled => (DiagnosticSwitches.Fp8BlockScaled ?? true) && NativeGemmFp8 && NativeFp8TensorCopies
        && _opt.Has(DeviceFeatures.BlockScaledFp8) && HasGroupedFp8Weights;

    /// <summary>
    /// True when the tiles of <c>gemm_fp8_native.cu</c> run the block-scaled MMA (<c>F8N_BLOCK_SCALED</c>, #1507): under batch-invariant serving
    /// in the block-scaled mode (<see cref="Fp8BlockScaled"/>), where they must sum each output as the block-scaled tiles of <c>gemm_fp8_tma.cu</c>
    /// do (the decode rows next to the prompt rows). Elsewhere they keep the promoting form on the same power-of-two scales (decode and prompt
    /// forms need not agree bit for bit there).
    /// </summary>
    private bool NativeFp8BlockScaledTiles => Fp8BlockScaled && BatchInvariantGemmForms;

    /// <summary>True when some matmul of the segment reads a weight in the FP8 GEMM's 128-row groups (<see cref="NativeFp8GroupedWeight"/>).</summary>
    private bool HasGroupedFp8Weights => _groupedFp8Weights ??= _seg.Nodes.Any(n => n.Op.Name == "MatMul" && n.Inputs.Length > 1
        && n.Inputs[1].Weight?.Type == DataType.F8E4M3_B128 && NativeFp8GroupedWeight(n.Inputs[1]));

    /// <summary>
    /// The launch variants of <c>gemm_fp8_tma.cu</c> (block-scaled with <see cref="Fp8BlockScaled"/>) for the batches <paramref name="serves"/> selects (the
    /// partial form for batches a few rows past a token tile, the full form for the others): one block per SM at most, each
    /// walking its share of the 128-row tiles, with the tensor maps over x (its <paramref name="xcap"/> rows) and the 128-row weight groups.
    /// A non-zero <paramref name="qcap"/>: the dual form stores the outputs as E4M3 activation rows with power-of-two scales and a dense
    /// scale copy of that many rows (<c>QOUT</c> of <c>gemm_fp8_tma.cu</c>, see <see cref="Fp8StoreMinRows"/>) instead of f32 rows.
    /// </summary>
    /// <paramref name="streamK"/>: null for launches without the stream-K walk (dual, QOUT); false for the tile-by-tile variants of a launch
    /// whose stream-K variants (true: a separate launch, which takes the partial sums and flags) serve the batches
    /// <see cref="NativeFp8StreamK"/> selects. <paramref name="y16Min"/> (single and multi-output forms): per member, the step rows from
    /// which it stores its output as bf16 (<c>Y16_MIN</c>, <c>Y16_MIN_1</c>, <c>Y16_MIN_2</c>, #1300; 0: never, 1: at every step, see
    /// <see cref="TmaY16Min"/>); such kernels go into <see cref="_bf16StoreKernels"/>.
    private KernelVariant[] NativeFp8TmaVariants(long n, long k, string? dualEpilogue, long xcap, Func<Bindings, bool> serves, Func<Bindings, long> rows, long qcap = 0,
        bool uniformScales = false, long[]? multiWidths = null, bool? streamK = null, long[]? y16Min = null, bool residual = false, int kSplit = 1,
        ResidualBf16Rows res16 = default)
    {
        if (kSplit > 1 && (dualEpilogue is not null || qcap > 0 || streamK is true || !NativeFp8TmaSlices))
        {
            throw new InvalidOperationException("gemm_fp8_tma.cu sums K slices only in its single and multi-output tile-by-tile forms with the copy warpgroup.");
        }

        if (y16Min is not null && (dualEpilogue is not null || qcap > 0 || y16Min.Length != (multiWidths?.Length ?? 1)))
        {
            throw new InvalidOperationException("gemm_fp8_tma.cu stores bf16 outputs only in its single and multi-output forms, one threshold per member.");
        }

        if (y16Min is not null && y16Min.All(m => m == 0))
        {
            y16Min = null;
        }

        if (streamK is { } sk)
        {
            var inner = serves;
            serves = b => inner(b) && NativeFp8StreamK(rows(b), n, k) == sk;
        }

        // Above 256 rows the 256-row tile where it covers the batch in fewer rounds of the persistent blocks (NativeFp8WideRows), else the
        // 128-row forms below.
        KernelVariant? wide = null;
        // The 256-row tiles have no slice form (their 128 accumulators per thread leave no room for a total).
        if (streamK is not true && kSplit == 1 && NativeFp8WideTile(dualEpilogue, qcap))
        {
            var all = serves;
            wide = NativeFp8TmaVariant(n, k, dualEpilogue, xcap, b => all(b) && NativeFp8WideRows(rows(b), n), rows, qcap, uniformScales, multiWidths,
                partial: false, streamK: false, y16Min, wide: true, residual: residual, res16: res16);
            serves = b => all(b) && !NativeFp8WideRows(rows(b), n);
        }

        KernelVariant[] Plus(params KernelVariant[] narrow) => wide is null ? narrow : [wide, .. narrow];
        if (DiagnosticSwitches.NativeFp8Partial is false)
        {
            return Plus(NativeFp8TmaVariant(n, k, dualEpilogue, xcap, serves, rows, qcap, uniformScales, multiWidths, partial: false, streamK is true, y16Min,
                residual: residual, kSplit: kSplit, res16: res16));
        }

        // A batch whose last token tile holds at most 96 rows runs the form whose consumer warps multiply only their fragments with rows
        // (F8N_PARTIAL); every other batch keeps the form without it, whose main loop fits the registers without spilling.
        bool Tail(Bindings b) => rows(b) % NativeFp8Tile is > 0 and <= NativeFp8PartialMaxTailRows;
        return Plus(
            NativeFp8TmaVariant(n, k, dualEpilogue, xcap, b => serves(b) && Tail(b), rows, qcap, uniformScales, multiWidths, partial: true, streamK is true, y16Min,
                residual: residual, kSplit: kSplit, res16: res16),
            NativeFp8TmaVariant(n, k, dualEpilogue, xcap, serves, rows, qcap, uniformScales, multiWidths, partial: false, streamK is true, y16Min, residual: residual,
                kSplit: kSplit, res16: res16));
    }

    /// <summary>
    /// True when <c>gemm_fp8_tma.cu</c> has a 256-row tile for a launch (<c>F8N_WIDE</c>, #1341): the block-scaled MMA with the copy warpgroup
    /// (its 64 x 64 outputs per computing warp need the 232 registers), the single and multi-output forms (not the dual gate / up pair,
    /// whose prompt batches store E4M3 rows: QOUT holds a tile's outputs in registers). Two stages of 256 + 128 rows of 128 codes fill the
    /// 99 KB of shared memory, so its computing warps read the scales from global memory. At the 300 W cap of the RTX PRO 6000 Max-Q the
    /// GEMMs' time follows their energy, and the tensor copies from L2 are its largest part (docs/benchmarks/1341.md): a 256 x 128 tile copies
    /// 3/4 of the 128 x 128 tile's bytes per output and its 64 x 64 warp tiles load 2/3 of the fragments. <c>SHARPLIGHT_NATIVE_FP8_WIDE=0</c> off.
    /// </summary>
    private bool NativeFp8WideTile(string? dualEpilogue, long qcap)
        => DiagnosticSwitches.NativeFp8Wide && dualEpilogue is null && qcap == 0 && Fp8BlockScaled && NativeFp8CopyWarpgroup
           && _opt.MaxSharedMemory >= NativeFp8TmaWideSharedBytes;

    /// <summary>
    /// Time of a round of the 256-row tiles (<see cref="NativeFp8WideTile"/>) in rounds of 128-row tiles: RTX PRO 6000 Max-Q at the
    /// power cap, Qwen3.8-27B FP8 shapes (docs/benchmarks/1341.md).
    /// </summary>
    private const double NativeFp8WideRoundCost = 1.8;

    /// <summary>
    /// Dynamic shared memory of <c>gemm_fp8_tma.cu</c> with <c>F8N_WIDE</c> (its <c>F8N_SHARED</c>): two stages of 384 rows of 128 codes, six
    /// barriers (full[2], empty[2] and the two scale barriers the kernel still initializes).
    /// </summary>
    private const int NativeFp8TmaWideSharedBytes = 2 * 384 * 128 + 48;

    /// <summary>
    /// True when a batch of <paramref name="rows"/> rows of an FP8 GEMM with <paramref name="n"/> outputs runs on the 256-row tiles
    /// (<see cref="NativeFp8WideTile"/>): above 256 rows, where its rounds of the persistent blocks' tiles (one block per SM) times
    /// <see cref="NativeFp8WideRoundCost"/> are fewer than the 128-row tile's rounds.
    /// </summary>
    private bool NativeFp8WideRows(long rows, long n)
    {
        if (rows <= 256)
        {
            return false;
        }

        long sms = Math.Max(1L, _opt.ComputeUnits);
        long columns = Grid.Div(n, NativeFp8Tile);
        long narrowRounds = Grid.Div(Grid.Div(rows, NativeFp8Tile) * columns, sms);
        long wideRounds = Grid.Div(Grid.Div(rows, 2 * NativeFp8Tile) * columns, sms);
        return wideRounds * NativeFp8WideRoundCost < narrowRounds;
    }

    /// <summary>
    /// The <c>Y16_MIN</c> value of a <c>gemm_fp8_tma.cu</c> launch storing bf16 from <paramref name="y16Min"/> step rows on (#1300) when it
    /// serves no step of fewer than <paramref name="servedMin"/> rows: 1 (bf16 at every step, no runtime test) where no served step lies
    /// below the threshold.
    /// </summary>
    private static long TmaY16Min(long y16Min, long servedMin) => y16Min > 0 && y16Min <= servedMin ? 1 : y16Min;

    /// <summary>Bytes of a block's partial sums in a stream-K launch of the FP8 tensor-copy GEMM (gemm_fp8_tma.cu <c>F8N_SK</c>): a 128 x 128 f32 tile.</summary>
    private const long NativeFp8StreamKSlotBytes = NativeFp8Tile * NativeFp8Tile * 4L;

    /// <summary>
    /// Most rows in the last token tile of a batch for which the FP8 tensor-copy GEMM runs its partial form: the two warp rows of a tile
    /// hold 64 rows each, and the partial loop skips the fragments of a warp row past its 32nd row of the batch (with more, both run whole).
    /// </summary>
    private const long NativeFp8PartialMaxTailRows = 96;

    /// <summary>
    /// One form of <see cref="NativeFp8TmaVariants"/>: with <paramref name="partial"/>, the consumer loop's forms for warps with fewer rows (<c>F8N_PARTIAL</c>);
    /// <paramref name="kSplit"/> above 1, the tiles sum that many K slices (<c>F8N_SLICES</c>, <see cref="NativeFp8TmaSlices"/>).
    /// </summary>
    private KernelVariant NativeFp8TmaVariant(long n, long k, string? dualEpilogue, long xcap, Func<Bindings, bool> serves, Func<Bindings, long> rows, long qcap,
        bool uniformScales, long[]? multiWidths, bool partial, bool streamK, long[]? y16Min = null, bool wide = false, bool residual = false, int kSplit = 1,
        ResidualBf16Rows res16 = default)
    {
        bool dual = dualEpilogue is not null;
        long rowBytes = k + k / 32;
        var inv = CultureInfo.InvariantCulture;
        string WeightMap(int pointer, long rows) => string.Create(inv, $"{pointer} 3 {k},128,{rows / 128} {k},{128 * rowBytes} 128,{(dual ? 64 : 128)},1");
        var maps = new List<string> { string.Create(inv, $"0 2 {k},{xcap} {rowBytes} 128,128"), WeightMap(1, multiWidths?[0] ?? n) };
        if (dual)
        {
            maps.Add(WeightMap(2, n));
        }

        var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", multiWidths?[0] ?? n), ("XCAP", xcap), ("DUAL", dual ? 1 : 0));
        if (residual)
        {
            // The residual rows are the argument after y (pointer 3); the maps cover pointers 0 and 1 only (no MULTI).
            macros["F8N_RES"] = "1";
            res16.AddMacros(macros);
        }

        if (multiWidths is not null)
        {
            // Arguments x, w, y, w_1 (, w_2), y_1 (, y_2): the members' maps over pointers 3 and 4.
            for (int m = 1; m < multiWidths.Length; m++)
            {
                maps.Add(WeightMap(2 + m, multiWidths[m]));
            }

            macros["MULTI"] = multiWidths.Length.ToString(inv);
            macros["MULTI_O1"] = multiWidths[0].ToString(inv);
            macros["MULTI_O2"] = (multiWidths.Length > 2 ? multiWidths[0] + multiWidths[1] : n).ToString(inv);
        }

        if (qcap > 0)
        {
            macros["QOUT"] = "1";
            macros["QCAP"] = qcap.ToString(inv);
        }

        if (Fp8BlockScaled)
        {
            macros["F8N_BLOCK_SCALED"] = "1";
            macros["SL_FAMILY_ARCH"] = "1";
            if (DiagnosticSwitches.Fp8MmaAdd)
            {
                macros["F8N_KADD"] = "1";
            }
        }

        bool warpgroup = NativeFp8CopyWarpgroup;
        if (warpgroup)
        {
            macros["F8N_WG"] = "1";
            macros["SL_FAMILY_ARCH"] = "1";
        }

        if (!Fp8BlockScaled && uniformScales && DiagnosticSwitches.Fp8UniformScales)
        {
            // Weights whose 128-row groups share each block's scale (128 x 128 scale blocks): the promotion multiplies by one factor per
            // row of x, the same products as the per-row form.
            macros["F8N_WUNI"] = "1";
        }

        if (partial)
        {
            macros["F8N_PARTIAL"] = "1";
        }

        if (streamK)
        {
            macros["F8N_SK"] = "1";
        }

        if (wide)
        {
            macros["F8N_WIDE"] = "1";
        }

        if (kSplit > 1)
        {
            macros["F8N_SLICES"] = kSplit.ToString(inv);
        }

        if (y16Min is not null)
        {
            for (int m = 0; m < y16Min.Length; m++)
            {
                macros[m == 0 ? "Y16_MIN" : $"Y16_MIN_{m}"] = y16Min[m].ToString(inv);
            }
        }

        var kernel = _compiler.CompileCuda("gemm_fp8_tma.cu", dualEpilogue ?? "", "gemm_fp8_tma", warpgroup ? NativeFp8TmaWarpgroupThreads : NativeFp8TmaThreads,
            wide ? NativeFp8TmaWideSharedBytes : NativeFp8TmaSharedBytes + (qcap > 0 ? 512 : 0),
            _opt.Target, macros, _opt.Cache, string.Join(';', maps), _opt.Compile.CancellationToken);
        if (y16Min is not null)
        {
            _bf16StoreKernels.Add(kernel);
        }

        long sms = Math.Max(1, _opt.ComputeUnits);
        // QOUT walks pairs of 64-output tiles.
        long columns = Grid.Div(n, dual && qcap == 0 ? NativeFp8Tile / 2 : NativeFp8Tile);
        // Stream-K: StreamKBlocks blocks share the K steps (NativeFp8StreamK only selects launches with enough of them).
        int tileRows = wide ? 2 * NativeFp8Tile : NativeFp8Tile;
        return new KernelVariant(serves, kernel, b => new Grid((uint)(streamK
                ? StreamKBlocks(Grid.Div(rows(b), NativeFp8Tile) * Grid.Div(n, NativeFp8Tile), Grid.Div(rows(b), NativeFp8Tile), k / NativeFp8Tile, NativeFp8FewerStreamKBlocks)
            : Math.Min(sms, (long)Grid.Div(rows(b), tileRows) * columns))));
    }

    /// <summary>
    /// The prompt tile configurations of <c>gemm_f16_native.cu</c> (H_CFG; 2 is the decode form, chosen apart): 0 = 128 x 256, 1 = 128 x
    /// 128, 3 = 64 x 256, 4 = 64 x 128 (#2887; tensor copies only, <see cref="NativeF16ConfigUsable"/>).
    /// </summary>
    private static readonly int[] s_nativeF16Configs = [0, 1, 3, 4];

    /// <summary>Threads per block of <c>gemm_f16_native.cu</c> per tile configuration (index: H_CFG).</summary>
    private static readonly int[] s_nativeF16Threads = [256, 128, 0, 256, 128];

    /// <summary>Token rows per tile of <c>gemm_f16_native.cu</c> per tile configuration.</summary>
    private static readonly int[] s_nativeF16TileRows = [128, 128, 0, 64, 64];

    /// <summary>Weight rows per tile of <c>gemm_f16_native.cu</c> per tile configuration.</summary>
    private static readonly int[] s_nativeF16TileColumns = [256, 128, 0, 256, 128];

    /// <summary>Dynamic shared memory of <c>gemm_f16_native.cu</c> per tile configuration: two stages of 384 rows, three of 256, two of 320, four of 192.</summary>
    private static readonly int[] s_nativeF16Shared = [2 * 384 * 128, 3 * 256 * 128, 0, 2 * 320 * 128, 4 * 192 * 128];

    /// <summary>
    /// Relative speed (outputs per time) of the f16 tile configurations at full waves (RTX PRO 4500 Blackwell, Qwen3-8B shapes at 2048
    /// rows: 128 x 256 155-161 TFLOPS, 128 x 128 140-150; 64 x 256 SPEED3 of 128 x 256 on Llama-3.1-8B shapes, benchmarks.md section 102).
    /// </summary>
    private static readonly double[] s_nativeF16Speed = [1.0, 0.94, 0, DiagnosticSwitches.NativeF16Speed3 ?? 0.85, 0];

    /// <summary>
    /// <see cref="s_nativeF16Speed"/> of the tensor-copy form (<see cref="NativeF16TensorCopies"/>), fitted with the stream-K costs on a sweep
    /// of the Llama-3.1-8B shapes at 128-2,048 rows (RTX PRO 6000 Blackwell, benchmarks.md section 270: the picks are 0.6 % off the best on average;
    /// 1.0 % on the 82-SM RTX PRO 4500, section 270.6).
    /// </summary>
    private static readonly double[] s_nativeF16TmaSpeed = [1.0, 0.86, 0, DiagnosticSwitches.NativeF16Speed3 ?? 0.78, DiagnosticSwitches.NativeF16Speed4 ?? NativeF16Speed4];

    /// <summary>
    /// Relative speed of the 64 x 128 tile (H_CFG 4) in <see cref="s_nativeF16TmaSpeed"/> (#2887): fitted with <c>bench/s2887/fit.py</c> on a sweep of Qwen4-35B-A3B's and
    /// Qwen3.8-27B-sized dense shapes at 128-4,096 rows (RTX PRO 6000 Blackwell, sustained at 300 W, <c>bench/s2887/all.sh</c>): the picks are 0.5 % off
    /// the fastest measured form on average (worst 6 %; without the tile 11 %, worst 65 %; docs/benchmarks/2887.md). It wins where the larger tiles
    /// fill few SMs: narrow products ([2048 → 256 / 512], [8192 → 256]) and short prompts.
    /// </summary>
    private const double NativeF16Speed4 = 0.7;

    /// <summary>
    /// True when the f16 products of the library GEMM path (bf16 weights stored as f16, the f16 copies of x) run on the hand-written
    /// f16 GEMM of the provider (<see cref="DeviceFeatures.NativeGemmF16"/>, <c>gemm_f16_native.cu</c>), preferred over the vendor
    /// library when both are there; disabling <c>native_gemm_f16</c> leaves them to the library (or the generated GEMMs).
    /// </summary>
    private bool NativeGemmF16 => _opt.Has(DeviceFeatures.NativeGemmF16) && _compiler.CompilesCuda(_opt.Target);

    /// <summary>
    /// The tile configuration of the hand-written f16 GEMM with the least estimated time for a batch (<see cref="NativeF16Estimate"/>), or
    /// <c>SHARPLIGHT_NATIVE_F16_CONFIG</c> when that is allowed; StreamK tells whether it walks stream-K.
    /// </summary>
    private (int Config, bool StreamK) NativeF16Config(long rows, long n, long k, bool dual, Func<int, bool>? allowed = null, long streamKSteps = 0,
        int storeBytes = 4, int mix = 0)
    {
        var (config, streamK, _) = NativeF16Estimate(rows, n, k, dual, allowed, streamKSteps, storeBytes, mix);
        return (config, streamK);
    }

    /// <summary>
    /// The tile configuration of the hand-written f16 GEMM with the least estimated time for a batch of <paramref name="rows"/> rows, and that
    /// time. With tensor copies (<see cref="NativeF16TensorCopies"/>, or <c>SHARPLIGHT_NATIVE_F16_WAVE_COST=0</c>): its waves of tiles times a
    /// tile's outputs over the configuration's speed (a tile past the batch's last row costs like a full one), in outputs. Without
    /// (<see cref="NativeF16WaveCost"/>, #1706): in K steps of a 128 x 256 tile, each wave a tile's K steps at the configuration's speed
    /// (<see cref="NativeF16WaveSpeed"/>) plus the store of its outputs (<paramref name="storeBytes"/> per output, <see cref="NativeF16StoreStepsPerByte"/>),
    /// the token tile past the batch's last row at <see cref="s_nativeF16PartialCost"/> of a full one (<see cref="PartialTileWaves"/>).
    /// <c>SHARPLIGHT_NATIVE_F16_CONFIG</c> when that is allowed. With <paramref name="streamKSteps"/> (K / 64, for launches that have
    /// stream-K variants) the fastest stream-K configuration (its <see cref="TileWalkSteps"/> instead of its waves) when it is estimated
    /// faster than the fastest tile-by-tile one by <see cref="StreamKMinGain"/>; StreamK tells which.
    /// </summary>
    private (int Config, bool StreamK, double Cost) NativeF16Estimate(long rows, long n, long k, bool dual, Func<int, bool>? allowed, long streamKSteps,
        int storeBytes, int mix = 0)
    {
        int sms = Math.Max(1, _opt.ComputeUnits);
        bool waveCost = NativeF16WaveCost;
        var speeds = NativeF16TensorCopies ? s_nativeF16TmaSpeed : waveCost ? NativeF16WaveSpeed(k) : s_nativeF16Speed;
        // The dual form's tiles hold half as many outputs as weight rows, the stream-mix form's (H_MIX, #2819) one in mix.
        long Columns(int c) => dual ? s_nativeF16TileColumns[c] / 2 : mix > 0 ? s_nativeF16TileColumns[c] / mix : s_nativeF16TileColumns[c];
        long Tiles(int c) => Grid.Div(rows, s_nativeF16TileRows[c]) * Grid.Div(n, Columns(c));
        double SharedSteps(int c) => TileWalkSteps(Tiles(c), Grid.Div(rows, s_nativeF16TileRows[c]), streamKSteps, true, s_f16StreamKCost, NativeF16FewerStreamKBlocks);
        // A K step of the configuration's tile, and the store of a tile's outputs, in K steps of a 128 x 256 tile.
        double Step(int c) => (double)s_nativeF16TileRows[c] * s_nativeF16TileColumns[c] / NativeF16BaseTile / speeds[c];
        double Store(int c) => (double)s_nativeF16TileRows[c] * Columns(c) * storeBytes * NativeF16StoreStepsPerByte;
        double WholeCost(int c)
        {
            if (!waveCost)
            {
                return (double)((Tiles(c) + sms - 1) / sms) * s_nativeF16TileRows[c] * s_nativeF16TileColumns[c] / speeds[c];
            }

            long columnTiles = Grid.Div(n, Columns(c));
            long full = rows / s_nativeF16TileRows[c] * columnTiles;
            long part = rows % s_nativeF16TileRows[c] == 0 ? 0 : columnTiles;
            return PartialTileWaves(full, part, s_nativeF16PartialCost[c], sms) * (k / 64.0 * Step(c) + Store(c));
        }

        double StreamKCost(int c)
        {
            if (streamKSteps <= 0)
            {
                return double.PositiveInfinity;
            }

            return waveCost
                ? SharedSteps(c) * Step(c) + (double)Tiles(c) / sms * Store(c)
                : SharedSteps(c) / streamKSteps * s_nativeF16TileRows[c] * s_nativeF16TileColumns[c] / speeds[c];
        }

        if (DiagnosticSwitches.NativeF16Config is { } forced && s_nativeF16Configs.Contains(forced) && NativeF16ConfigUsable(forced, dual, mix)
            && (allowed is null || allowed(forced)))
        {
            bool sk = streamKSteps > 0 && UseStreamK(Tiles(forced), Grid.Div(rows, s_nativeF16TileRows[forced]), streamKSteps, s_f16StreamKCost, NativeF16FewerStreamKBlocks);
            return (forced, sk, sk ? StreamKCost(forced) : WholeCost(forced));
        }

        double bestWhole = double.MaxValue, bestShared = double.MaxValue;
        int whole = -1, shared = -1;
        foreach (int c in s_nativeF16Configs)
        {
            if (!NativeF16ConfigUsable(c, dual, mix) || (allowed is not null && !allowed(c)))
            {
                continue;
            }

            double cost = WholeCost(c);
            if (cost < bestWhole)
            {
                bestWhole = cost;
                whole = c;
            }

            double streamKCost = StreamKCost(c);
            if (streamKCost < bestShared)
            {
                bestShared = streamKCost;
                shared = c;
            }
        }

        return shared >= 0 && StreamKEnabled && bestShared < bestWhole * (1 - StreamKMinGain) ? (shared, true, bestShared) : (whole, false, bestWhole);
    }

    /// <summary>
    /// True when tile configuration <paramref name="config"/> may serve a launch: the 64 x 128 tile (H_CFG 4, #2887) only with tensor copies
    /// (<see cref="NativeF16TensorCopies"/>, where its speed was fitted) and on single matrices (not the dual or the stream-mix form);
    /// <c>SHARPLIGHT_NATIVE_F16_SMALL_TILE=0</c> leaves it out.
    /// </summary>
    private bool NativeF16ConfigUsable(int config, bool dual, int mix)
        => config != 4 || (NativeF16TensorCopies && !dual && mix == 0 && DiagnosticSwitches.NativeF16SmallTile);

    /// <summary>
    /// Waves of <paramref name="full"/> whole tiles and <paramref name="part"/> tiles past the batch's last row, each of those costing
    /// <paramref name="partCost"/> of a whole one, on <paramref name="sms"/> SMs (a block per SM): the whole tiles' waves, the part tiles
    /// in the last wave's free SMs, the rest in waves of their own cost (#1706).
    /// </summary>
    private static double PartialTileWaves(long full, long part, double partCost, long sms)
    {
        long waves = (full + sms - 1) / sms;
        long rest = Math.Max(0, part - (waves * sms - full));
        return waves + (rest + sms - 1) / sms * partCost;
    }

    /// <summary>
    /// True (default; <c>SHARPLIGHT_NATIVE_F16_WAVE_COST=0</c> off) when the hand-written f16 GEMM's tiles without tensor copies are
    /// estimated with K, stores and part tiles (<see cref="NativeF16Estimate"/>, #1706).
    /// </summary>
    private bool NativeF16WaveCost => DiagnosticSwitches.NativeF16WaveCost && !NativeF16TensorCopies;

    /// <summary>Outputs of the 128 x 256 tile, the unit of <see cref="NativeF16Estimate"/>'s K steps.</summary>
    private const double NativeF16BaseTile = 128 * 256;

    /// <summary>
    /// Relative speed per output and K step of the f16 tile configurations without tensor copies at full waves (<see cref="NativeF16WaveCost"/>)
    /// for a product of <paramref name="k"/> inputs: 128 x 128 0.86 and 64 x 256 0.92 of 128 x 256 up to K = 1,024, 0.94 and 0.85 from 4,096
    /// (the RTX PRO 4500 fit of <see cref="s_nativeF16Speed"/>), between them by log2 K. The 64-row tiles read more weight per output, which
    /// longer K steps no longer hide. RTX 4090 (benchmarks/1706.md): the fp16 ViT-B/16 and DINOv2-L products (K 768-3,072) at 1,576-8,224 rows,
    /// 64 x 256 0.87-1.0, 128 x 128 0.84-0.89; Llama-3.2-1B at 512-2,048 rows (K 2,048), q / k / v 128 x 128 2.5 % faster than 64 x 256.
    /// <c>SHARPLIGHT_NATIVE_F16_SPEED3</c> sets 64 x 256's at every K.
    /// </summary>
    private static double[] NativeF16WaveSpeed(long k)
    {
        double t = Math.Clamp(Math.Log2(Math.Max(1, k) / 1024.0) / 2, 0, 1);
        return [1.0, 0.86 + 0.08 * t, 0, DiagnosticSwitches.NativeF16Speed3 ?? 0.92 - 0.07 * t, 0];
    }

    /// <summary>
    /// Cost of a token tile past the batch's last row relative to a whole one per configuration (<see cref="NativeF16WaveCost"/>): its MMAs
    /// shrink to the fragments holding rows (<c>H_PARTIAL</c>), its weight tile streams whole. RTX 4090, DINOv2-L at 2,056 and 8,224 rows
    /// (8 and 32 rows past the last whole tile; benchmarks/1706.md).
    /// </summary>
    private static readonly double[] s_nativeF16PartialCost = [0.75, 0.72, 0, 0.45, 0];

    /// <summary>
    /// Store of a tile's outputs, in K steps of a 128 x 256 tile per byte of outputs (<see cref="NativeF16WaveCost"/>): the blocks of a wave
    /// finish together, so their stores (and the residual rows an epilogue reads) are not hidden behind other blocks' products. RTX 4090:
    /// a 64 x 256 tile's f32 bias + residual store (8 bytes per output) costs a wave ~17 µs next to ~26 µs for its 12 K steps (ViT-B/16
    /// [768→768] at 6,304 rows; benchmarks/1706.md).
    /// </summary>
    private const double NativeF16StoreStepsPerByte = 4e-5;

    /// <summary>
    /// Launch variants of the hand-written f16 GEMM (single, or dual with <paramref name="dualEpilogue"/>) for batches of
    /// <paramref name="minRows"/> rows and more: one per tile configuration, each serving the row counts it is estimated fastest for.
    /// <paramref name="allowed"/> limits the configurations (the multi-output form's member boundaries on whole column tiles), and
    /// <paramref name="extra"/> adds macros (the multi-output form's).
    /// </summary>
    /// <paramref name="residual"/>: the store adds the residual rows passed after y (<c>H_RES</c>, #1149).
    /// <paramref name="streamK"/>: null for a launch without stream-K variants; false for the tile-by-tile variants of a launch whose
    /// stream-K variants (true: a launch of their own, see <see cref="EmitNativeF16"/>) serve the batches <see cref="UseStreamK"/> selects.
    /// <paramref name="y16Min"/> (#1301; one per member of the multi-output form, else one): the step rows from which each output is stored
    /// as bf16 (<c>Y16_MIN</c>, <c>Y16_MIN_1</c>, <c>Y16_MIN_2</c>; 0: never; see <see cref="GemmOutputBf16MinRows"/>); a threshold no larger
    /// than <paramref name="minRows"/> becomes 1 (every step, no runtime test). Such kernels go into <see cref="_bf16StoreKernels"/>.
    /// <paramref name="epilogueSource"/> (#1691, single matrix): the CUDA source defining <c>H_EPI1</c> (<see cref="EmitNativeEpilogueGemm"/>).
    /// <paramref name="storeBytes"/> (#1706): bytes the store moves per output (the f32 output, the epilogue's rows), for <see cref="NativeF16Estimate"/>.
    /// <paramref name="servedRows"/> (#1717): when set, only the row counts from <paramref name="minRows"/> it holds for (the others run on other launches).
    /// <paramref name="mix"/> (#2819): the stream-mix form's streams (<c>H_MIX</c>; n is then its outputs, the weight [mix n, k]), 0 otherwise.
    private KernelVariant[] NativeF16Variants(long n, long k, long maxRows, string? dualEpilogue, Func<Bindings, long> rows, long minRows,
        bool bias = false, long? rangeScales = null, Func<int, bool>? allowed = null, IReadOnlyDictionary<string, string>? extra = null,
        bool? streamK = null, long[]? weightRows = null, bool residual = false, long[]? y16Min = null, string? epilogueSource = null, int storeBytes = 4,
        Func<long, bool>? servedRows = null, ResidualBf16Rows res16 = default, int mix = 0)
    {
        bool dual = dualEpilogue is not null;
        if (y16Min is not null && y16Min.All(m => m == 0))
        {
            y16Min = null;
        }

        if (y16Min is not null && (dual || residual || y16Min.Length != (weightRows?.Length ?? 1) || (weightRows ?? [n]).Any(w => w % 4 != 0)))
        {
            throw new InvalidOperationException("gemm_f16_native.cu stores bf16 outputs only in its single and multi-output forms, one threshold per member, widths of multiples of 4.");
        }

        long streamKSteps = streamK is null ? 0 : k / 64;
        // The configurations some batch selects (with the walk this launch takes): token tiles change every 64 rows.
        var used = new SortedSet<int>();
        void Probe(long r)
        {
            if (servedRows is not null && !servedRows(r))
            {
                return;
            }

            var (c, sk) = NativeF16Config(r, n, k, dual, allowed, streamKSteps, storeBytes, mix);
            if (c >= 0 && (streamK is null || sk == streamK))
            {
                used.Add(c);
            }
        }

        // The estimate is the same for the rows of (64 j, 64 j + 64) but differs at 64 j + 64 (whole tiles instead of a part tile), so
        // both ends of each 64-row range are probed (#1321: 65 and 129 alone missed the stream-K configuration 128 rows select).
        Probe(minRows);
        for (long r = minRows / 64 * 64 + 1; r <= maxRows; r += 64)
        {
            if (r > minRows)
            {
                Probe(r);
            }

            if (r + 63 >= minRows && r + 63 <= maxRows)
            {
                Probe(r + 63);
            }
        }

        Probe(Math.Max(minRows, maxRows));
        return [.. used.Select(c =>
        {
            var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("DUAL", dual ? 1 : 0), ("H_CFG", c));
            if (streamK is true)
            {
                macros["H_SK"] = "1";
            }

            if (DiagnosticSwitches.NativeF16Partial is false)
            {
                macros["H_PARTIAL"] = "0";
            }

            if (DiagnosticSwitches.NativeF16MmaAdd)
            {
                macros["H_KADD"] = "1";
            }

            foreach (var (key, value) in extra ?? new Dictionary<string, string>())
            {
                macros[key] = value;
            }

            if (bias)
            {
                macros["H_BIAS"] = "1";
            }

            if (residual)
            {
                // #1149: the residual rows (the argument after y) added in the store.
                macros["H_RES"] = "1";
                res16.AddMacros(macros);
            }

            if (rangeScales is { } scales)
            {
                macros["H_XRS"] = scales.ToString(CultureInfo.InvariantCulture) + "ull";
            }

            for (int m = 0; m < (y16Min?.Length ?? 0); m++)
            {
                long threshold = y16Min![m] > 0 && y16Min[m] <= minRows ? 1 : y16Min[m];
                macros[m == 0 ? "Y16_MIN" : $"Y16_MIN_{m}"] = threshold.ToString(CultureInfo.InvariantCulture);
            }

            long columns = dual ? s_nativeF16TileColumns[c] / 2 : mix > 0 ? s_nativeF16TileColumns[c] / mix : s_nativeF16TileColumns[c];
            string? maps = null;
            // #1321: the codebook tile decode (H_CB) stages its weight tiles with the threads' own stores, not tensor copies.
            if (NativeF16TensorCopies && !macros.ContainsKey("H_CB"))
            {
                macros["H_TMA"] = "1";
                maps = NativeF16TensorMaps(k, maxRows, s_nativeF16TileRows[c], columns, dual, weightRows ?? [n], bias);
            }

            var kernel = _compiler.CompileCuda("gemm_f16_native.cu", dualEpilogue?.Replace("F8N_EPI2", "H_EPI2", StringComparison.Ordinal) ?? epilogueSource ?? "",
                "gemm_f16_native", s_nativeF16Threads[c], s_nativeF16Shared[c] + (maps is null ? 0 : NativeF16BarrierBytes), _opt.Target, macros, _opt.Cache, maps, _opt.Compile.CancellationToken);
            if (y16Min is not null)
            {
                _bf16StoreKernels.Add(kernel);
            }

            bool Serves(Bindings b)
            {
                if (rows(b) < minRows || (servedRows is not null && !servedRows(rows(b))))
                {
                    return false;
                }

                var (config, sk) = NativeF16Config(rows(b), n, k, dual, allowed, streamKSteps, storeBytes, mix);
                return config == c && (streamK is null || sk == streamK);
            }

            // Stream-K: StreamKBlocks blocks (at most one per SM) walk their shares (a 1-D grid).
            // Tensor copies: persistent blocks (at most one per SM, a 1-D grid) walk the tiles.
            return new KernelVariant(Serves, kernel, b => streamK is true ? new Grid((uint)StreamKBlocks(Grid.Div(rows(b), s_nativeF16TileRows[c]) * Grid.Div(n, columns),
                    Grid.Div(rows(b), s_nativeF16TileRows[c]), streamKSteps, NativeF16FewerStreamKBlocks))
                : maps is null ? new Grid(Grid.Div(rows(b), s_nativeF16TileRows[c]), Grid.Div(n, columns))
                : new Grid((uint)Math.Min(Math.Max(1L, _opt.ComputeUnits), (long)Grid.Div(rows(b), s_nativeF16TileRows[c]) * Grid.Div(n, columns))));
        })];
    }

    /// <summary>
    /// True when the f16 GEMM's stream-K launches may run on fewer blocks than SMs (<see cref="StreamKBlocks(long, long, long, bool)"/>);
    /// <c>SHARPLIGHT_STREAM_K_FEWER=0</c> keeps them on the SMs' blocks only (as before #559).
    /// </summary>
    private static bool NativeF16FewerStreamKBlocks => DiagnosticSwitches.StreamKFewerBlocks;

    /// <summary>Full barriers of the f16 GEMM's tensor-copy form (one per stage, at most four; 8 bytes each) after its stages.</summary>
    private const int NativeF16BarrierBytes = 64;

    /// <summary>
    /// True when the prompt tiles of the hand-written f16 GEMM run with tensor copies and persistent blocks (<c>H_TMA</c> of
    /// <c>gemm_f16_native.cu</c>, <see cref="DeviceFeatures.TensorCopies"/>) instead of per-thread asynchronous copies: the same results bit
    /// for bit (benchmarks.md section 270). Disabling <c>tensor_copies</c> or <c>SHARPLIGHT_NATIVE_F16_TMA=0</c> keeps the asynchronous copies.
    /// </summary>
    private bool NativeF16TensorCopies => DiagnosticSwitches.NativeF16Tma && _opt.Has(DeviceFeatures.TensorCopies)
        && _opt.MaxSharedMemory >= s_nativeF16Shared.Max() + NativeF16BarrierBytes;

    /// <summary>
    /// The tensor maps of <c>H_TMA</c>: the activation copy's rows (pointer 0) in boxes of the tile's token rows, and each weight matrix
    /// (<paramref name="weightRows"/>: its rows, one entry per member of the multi-output form; the pair's two matrices have the same) in boxes
    /// of <paramref name="columns"/> rows, 128 bytes of K each. Pointers: x, w (, w2), y (, bias), then the members' further weights.
    /// </summary>
    private static string NativeF16TensorMaps(long k, long maxRows, int tileRows, long columns, bool dual, long[] weightRows, bool bias)
    {
        var inv = CultureInfo.InvariantCulture;
        string Map(int pointer, long rows, long box) => string.Create(inv, $"{pointer} 2 {2 * k},{rows} {2 * k} 128,{box}");
        var maps = new List<string> { Map(0, maxRows, tileRows), Map(1, weightRows[0], columns) };
        if (dual)
        {
            maps.Add(Map(2, weightRows[0], columns));
        }

        for (int m = 1; m < weightRows.Length; m++)
        {
            maps.Add(Map((bias ? 3 : 2) + m, weightRows[m], columns));
        }

        return string.Join(';', maps);
    }

    /// <summary>Bytes of a block's partial sums in a stream-K launch of the hand-written f16 GEMM (<c>H_SK</c>): its largest tile, 128 x 256 f32.</summary>
    private const long NativeF16StreamKSlotBytes = 128 * 256 * 4L;

    /// <summary>
    /// Emits the launches of the hand-written f16 GEMM's prompt tiles: <paramref name="variants"/> (given the <c>streamK</c> argument of
    /// <see cref="NativeF16Variants"/>) tile by tile with <paramref name="args"/>, and the stream-K ones with the partial sums and flags.
    /// </summary>
    private void EmitNativeF16(string label, IEnumerable<Node> nodes, Func<bool, KernelVariant[]> variants, KernelArg[] args, TensorRef[] reads, TensorRef[] writes)
    {
        Emit(label, nodes, variants(false), args, reads, writes);
        EmitStreamK(label, nodes, variants(true), args, reads, writes, NativeF16StreamKSlotBytes);
    }

    /// <summary>Token rows of the decode form of <c>gemm_f16_native.cu</c> (H_CFG 2): the largest batch it serves.</summary>
    private const int NativeF16DecodeTileRows = 64;

    /// <summary>
    /// Weight rows per tile of the decode form of the hand-written f16 GEMM for <paramref name="n"/> outputs
    /// (<c>SHARPLIGHT_NATIVE_F16_DECODE_BN</c>; 0: no decode form): 64, or 32 where 64-row tiles would leave a quarter of the SMs
    /// without a block. RTX PRO 4500 Blackwell (82 SMs), gpt-oss-20b shapes at 64 rows, sustained over 24 weight copies
    /// (bench/s68_f16dec, µs): q / k / v [2880 → 4096 + 512 + 512] 39.4 on 64-row tiles (80 blocks), 40.2 on 32; o [4096 → 2880]
    /// 33.3 on 64-row tiles (45 blocks), 32.0 on 32 (90 blocks, two per SM).
    /// </summary>
    private int NativeF16DecodeColumns(long n)
        => DiagnosticSwitches.NativeF16DecodeColumns ?? (Grid.Div(n, 64) * 4 >= Math.Max(1, _opt.ComputeUnits) * 3 ? 64 : 32);

    /// <summary>
    /// Fewest rows the hand-written f16 GEMM's decode form serves (<c>SHARPLIGHT_NATIVE_F16_DECODE_MIN_ROWS</c>): below, gemm_cm2's
    /// K split fills the GPU better.
    /// </summary>
    private static long NativeF16DecodeMinRows => DiagnosticSwitches.NativeF16DecodeMinRows ?? 33;

    /// <summary>
    /// True when f16 weights [<paramref name="n"/>, <paramref name="k"/>] (bf16 stored as f16) read by f16 activation rows of stride
    /// <paramref name="k"/> (<paramref name="macros"/>: the f16 copy of x) run their decode batches on the hand-written f16 GEMM's decode
    /// form: the provider has the hand-written GEMM, K is a multiple of its 64-value steps, and the weight tiles fill at least half the SMs
    /// (narrower outputs, such as a router's, keep the split-K GEMM). N must be even: the kernel stores output pairs as 8-byte words, so
    /// an odd row stride misaligns every other row (#1857).
    /// </summary>
    private bool UseNativeF16Decode(DataType type, long n, long k, IReadOnlyDictionary<string, string> macros)
        => NativeGemmF16 && NativeF16DecodeColumns(n) is 32 or 64 && type == DataType.F16 && k % 64 == 0 && n % 2 == 0
           && macros.GetValueOrDefault("X_F16") == "1" && macros.GetValueOrDefault("X_STRIDE") == k.ToString(CultureInfo.InvariantCulture)
           && Grid.Div(n, NativeF16DecodeColumns(n)) * 2 >= Math.Max(1, _opt.ComputeUnits);

    /// <summary>Weight rows per tile of the narrow form (<see cref="UseNativeF16Narrow"/>): the decode form's 32-row tiles.</summary>
    private const int NativeF16NarrowColumns = 32;

    /// <summary>
    /// K steps (64 values each) the narrow form sums in the tensor cores' accumulator before it adds them to the output's f32 sum (#1349):
    /// the MMA's f32 accumulation does not round to nearest, so one accumulator over the whole K drifts (a [2048 → 128] router: 7x the
    /// error of gemm_cm2's split-K against exact sums); chunks bring it to split-K's level.
    /// </summary>
    private static long NativeF16NarrowKChunk => DiagnosticSwitches.NativeF16NarrowKChunk ?? 4;

    /// <summary>Most outputs a product runs its prompt batches on the narrow form with (<see cref="UseNativeF16Narrow"/>).</summary>
    private const long NativeF16NarrowMaxColumns = 128;

    /// <summary>
    /// Fixed cost of a gemm_cm2 split-K launch and its reduction in the narrow form's K steps (<see cref="NativeF16NarrowFaster"/>): the
    /// split launches' time less their tiles' share of the SMs, RTX 4090 at 128-4,096 rows of [5120 → 96] / [5120 → 128] / [1024 → 32]
    /// (one 64 x 32 tile K step ≈ 0.33 µs there).
    /// </summary>
    private const double NativeF16NarrowSplitOverheadSteps = 24;

    /// <summary>
    /// True when f16 weights [<paramref name="n"/>, <paramref name="k"/>] read by the f16 copy of x (<paramref name="macros"/>, as
    /// <see cref="UseNativeF16Decode"/>) may run their split-K prompt batches on the narrow form (#1283): the decode form of
    /// <c>gemm_f16_native.cu</c> on 64 x <see cref="NativeF16NarrowColumns"/> tiles past its 64 rows, a grid of token tiles x weight tiles
    /// with no K split (no partial sums, no reduction), for at most <see cref="NativeF16NarrowMaxColumns"/> outputs. gemm_cm2's tiles are
    /// 128 weight rows wide, so a narrow product pads them (96 outputs: a quarter of the products) and fills the GPU only by splitting K
    /// into a few steps per workgroup. <see cref="NativeF16NarrowFaster"/> picks the batches; <c>SHARPLIGHT_NATIVE_F16_NARROW=0</c> off.
    /// N must be even (the kernel's 8-byte pair stores; an odd row stride such as GLiNER's [2048 → 3] scorer misaligns every other row:
    /// "misaligned address", #1857), so odd widths stay on gemm_cm2.
    /// </summary>
    private bool UseNativeF16Narrow(DataType type, long n, long k, IReadOnlyDictionary<string, string> macros)
        => NativeGemmF16 && DiagnosticSwitches.NativeF16Narrow is not false && type == DataType.F16 && k % 64 == 0 && n <= NativeF16NarrowMaxColumns
           && n % 2 == 0
           && macros.GetValueOrDefault("X_F16") == "1" && macros.GetValueOrDefault("X_STRIDE") == k.ToString(CultureInfo.InvariantCulture);

    /// <summary>
    /// True when the narrow form (<see cref="UseNativeF16Narrow"/>) is estimated faster than gemm_cm2's split-K launches for a batch of
    /// <paramref name="rows"/> rows (past the decode form's 64) on <paramref name="tileRows"/>-token tiles of <paramref name="tileColumns"/>
    /// weight rows, or always with <c>SHARPLIGHT_NATIVE_F16_NARROW=1</c>. In K steps of a 64 x 32 tile: the narrow form runs one block per SM
    /// at a time at the SM's matrix rate, so whole waves of its blocks times K / 64; the split launches spread their (padded) tiles' steps
    /// over the SMs and add <see cref="NativeF16NarrowSplitOverheadSteps"/>. Beyond two waves the narrow form's activations (read once per
    /// weight tile) cost more than the estimate, so it serves at most two. RTX 4090, f16 at 2,048 rows, µs (GEMM + reduction → narrow):
    /// [5120 → 96] 28.7 + 5.4 → 27.6, [5120 → 128] 30.7 + 7.1 → 32.0, [1024 → 32] 12.3 + 2.8 → 7.2, [2048 → 32] 13.3 + 3.1 → 12.3.
    /// </summary>
    private bool NativeF16NarrowFaster(long rows, long n, long k, int tileRows, long tileColumns)
    {
        if (rows <= NativeF16DecodeTileRows)
        {
            return false;
        }

        if (DiagnosticSwitches.NativeF16Narrow is true)
        {
            return true;
        }

        long sms = Math.Max(1, _opt.ComputeUnits);
        long steps = k / 64;
        long waves = Grid.Div(Grid.Div(rows, NativeF16DecodeTileRows) * Grid.Div(n, NativeF16NarrowColumns), sms);
        double splitTileSteps = (double)Grid.Div(rows, tileRows) * tileRows / NativeF16DecodeTileRows
                                * (Grid.Div(n, tileColumns) * tileColumns / NativeF16NarrowColumns) * steps;
        return waves <= 2 && waves * steps < splitTileSteps / sms + NativeF16NarrowSplitOverheadSteps;
    }

    /// <summary>
    /// The launch variant of the decode form of <c>gemm_f16_native.cu</c> (64 token rows per tile, <paramref name="columns"/> weight rows:
    /// <see cref="NativeF16DecodeColumns"/> for decode batches, <see cref="NativeF16NarrowColumns"/> for the narrow form; no K split) for
    /// [<paramref name="n"/>, <paramref name="k"/>] weights, with the bias store (<paramref name="bias"/>), the row scales of a row-ranged
    /// copy of x at byte <paramref name="rangeScales"/>, and the <paramref name="extra"/> macros (the multi-output form's). <paramref name="source"/>:
    /// generated source before the kernel (<c>H_EPI1</c>); <paramref name="slices"/> above 1: the K-split form (<c>H_DKS</c>, #1960), a grid
    /// z of that many slices. <paramref name="streamK"/> (<see cref="NativeF16DecodeStreamK"/>): the stream-K walk (<c>H_SK</c>) on one block
    /// per SM, a launch of <see cref="EmitStreamK"/> (partial sums and flags before the row count).
    /// </summary>
    private KernelVariant NativeF16DecodeVariant(long n, long k, Func<Bindings, bool> serves, Func<Bindings, long> rows, bool bias, long? rangeScales,
        IReadOnlyDictionary<string, string>? extra = null, int? columns = null, long kChunk = 0, string source = "", int slices = 1, bool streamK = false)
    {
        int tileColumns = columns ?? NativeF16DecodeColumns(n);
        var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("H_CFG", 2), ("H_DBN", tileColumns));
        if (streamK)
        {
            macros["H_SK"] = "1";
        }

        if (kChunk > 0 && kChunk < k / 64)
        {
            macros["H_KCHUNK"] = kChunk.ToString(CultureInfo.InvariantCulture);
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

        if (slices > 1)
        {
            macros["H_DKS"] = slices.ToString(CultureInfo.InvariantCulture);
        }

        const int stages = 4;
        int threads = 2 * (tileColumns / 16) * 32;
        var kernel = _compiler.CompileCuda("gemm_f16_native.cu", source, "gemm_f16_native", threads, stages * (NativeF16DecodeTileRows + tileColumns) * 128,
            _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
        if (streamK)
        {
            return new KernelVariant(serves, kernel, _ => new Grid((uint)Math.Max(1, _opt.ComputeUnits), 1, 1));
        }

        return new KernelVariant(serves, kernel, b => new Grid(Grid.Div(rows(b), NativeF16DecodeTileRows), Grid.Div(n, tileColumns), (uint)Math.Max(1, slices)));
    }

    /// <summary>
    /// True when the decode form of <c>gemm_f16_native.cu</c> over <paramref name="n"/> outputs on tiles of <paramref name="columns"/> weight
    /// rows walks them stream-K (<c>H_SK</c>, #2847): one block per SM shares the tiles' K steps evenly (the walk's chain: every output sums
    /// its K steps in the tile-by-tile order, the same results bit for bit), and one cp.async ring runs across a block's segments. A
    /// decode tile streams its weights at about the memory's pace on one block per SM, so the tile-by-tile grid costs whole extra tiles
    /// where the tiles exceed a whole number of waves by a few: RTX PRO 6000 Blackwell (188 SMs), 64 rows, [2048 → 64 tiles], sustained µs
    /// (bench/s68_f16dec, docs/benchmarks/2847.md): 188 tiles 38.0 / 37.5 stream-K, 193 51.4 / 40.0, 200 51.1 / 41.8, 220 53.1 / 47.0,
    /// 250 54.8 / 53.9, 282 59.4 / 59.1, 300 62.3 / 68.4, 380 87.7 / 81.7, 400 90.0 / 83.7. So stream-K where the tiles past the last
    /// whole wave are at most a fifth of the SMs (<c>SHARPLIGHT_NATIVE_F16_DECODE_SK</c>: 0 never, 1 wherever they do not fill whole
    /// waves). Fewer tiles than SMs stay tile by tile (144 tiles: 30.2 µs, stream-K 33.3).
    /// </summary>
    private bool NativeF16DecodeStreamK(long n, int columns)
    {
        long sms = Math.Max(1, _opt.ComputeUnits), tiles = Grid.Div(n, columns), rest = tiles % sms;
        if (!StreamKEnabled || DiagnosticSwitches.NativeF16DecodeStreamK is false || tiles <= sms || rest == 0)
        {
            return false;
        }

        return DiagnosticSwitches.NativeF16DecodeStreamK is true || rest * 5 <= sms;
    }

    /// <summary>Bytes of a block's partial sums in a stream-K launch of the decode form (<see cref="NativeF16DecodeStreamK"/>): one 64-row tile.</summary>
    private static long NativeF16DecodeStreamKSlotBytes(int columns) => NativeF16DecodeTileRows * columns * 4L;

    /// <summary>Token rows of the routing tiles of <c>gemm_moe_native.cu</c> (one warp row of 8 row fragments).</summary>
    private const int NativeMoeTileRows = 128;

    /// <summary>Warps of a <c>gemm_moe_native.cu</c> block (all side by side along the weight rows).</summary>
    private const int NativeMoeWarps = 8;

    /// <summary>Stages of the <c>cp.async</c> ring of <c>gemm_moe_native.cu</c> where they fit (else 3).</summary>
    private const int NativeMoeStages = 4;

    /// <summary>Static shared memory of <c>gemm_moe_native.cu</c> (its E8M0 factor table) next to the dynamic stages.</summary>
    private const int NativeMoeStaticShared = 1024;

    /// <summary>
    /// True when the expert products of <paramref name="w"/> ([E, <paramref name="n"/>, <paramref name="k"/>]) can run on the hand-written
    /// grouped GEMM (<see cref="DeviceFeatures.NativeGemmMoe"/>, <c>gemm_moe_native.cu</c>): MXFP4 experts in the 16-row groups of
    /// <see cref="WeightRepack.Mxfp4Split"/> with K a multiple of 64, or Q4Z_G128 experts (GPTQ / AWQ int4, #1447) with K a multiple of
    /// 128, on a target that takes CUDA C++ with room for three stages. <c>SHARPLIGHT_NATIVE_MOE_Q4Z=0</c> keeps Q4Z_G128 experts on
    /// the generated GEMMs.
    /// </summary>
    private bool UseNativeMoeGemm(TensorRef w, long k, long n)
        => _opt.Has(DeviceFeatures.NativeGemmMoe) && _compiler.CompilesCuda(_opt.Target) && n % 32 == 0
           && (w.Type == ShaderTypes.MXFP4R ? k % 64 == 0 : w.Type == DataType.Q4Z_G128 && k % 128 == 0 && DiagnosticSwitches.NativeMoeQ4z)
           && DiagnosticSwitches.MoeSortedHalfActivations
           && _opt.MaxSharedMemory >= NativeMoeStageBytes(256, true, Q4zMoe(w.Type)) * 3 + NativeMoeExtraShared(256, Q4zMoe(w.Type), true);

    /// <summary>True for the expert weight type <c>gemm_moe_native.cu</c> runs as Q4Z_G128 (<c>NM_FMT</c> 62), false for MXFP4R.</summary>
    private static bool Q4zMoe(DataType type) => type == DataType.Q4Z_G128;

    /// <summary>
    /// Shared memory of <c>gemm_moe_native.cu</c> besides its stages for tiles of <paramref name="columns"/> weight rows: MXFP4R's E8M0
    /// factor table (static, when <paramref name="table"/>), Q4Z_G128's two-slot ring of d / z words (dynamic, after the stages).
    /// </summary>
    private static int NativeMoeExtraShared(int columns, bool q4z, bool table) => q4z ? 2 * columns * 4 : table ? NativeMoeStaticShared : 0;

    /// <summary>
    /// Routed items (token, slot) from which the hand-written grouped MXFP4 GEMM serves a step of <paramref name="experts"/> experts:
    /// <see cref="NativeMoeDecodeMinItemsPerExpert"/> rows per expert on average (the expert-grouped skinny GEMM serves fewer), or <c>SHARPLIGHT_NATIVE_MOE_MIN_ROWS</c> per
    /// expert. RTX PRO 4500, gpt-oss-20b mixed serving steps (64 decode rows plus a prompt, GPU ms): 171 rows 33.7 → 25.8, 256 rows
    /// 40.2 → 29.6, 512 rows 58.2 → 45.6, 2048 rows 172.2 → 147.0 against gemm_cm2.
    /// Q4Z_G128 experts (<paramref name="q4z"/>, #1447) take every step above the per-item matvec range: RTX 4090, Qwen3-30B-A3B expert
    /// shapes (128 experts, 8 slots, uniform routing; gate / up + down, µs): 8 tokens 145 + 61 (skinny) → 103 + 66, 12 tokens 177 + 75
    /// → 127 + 73.
    /// </summary>
    private static long NativeMoeMinItems(long experts, bool q4z)
        => (DiagnosticSwitches.NativeMoeMinRows ?? (q4z ? 0 : NativeMoeDecodeMinItemsPerExpert)) * experts;

    /// <summary>
    /// Routed items per expert from which the hand-written grouped MXFP4 GEMM takes a step over from the expert-grouped skinny GEMM
    /// (<see cref="NativeMoeMinItems"/>, on its <see cref="NativeMoeDecodeTileRows"/>-row tiles). RTX PRO 4500, gpt-oss-20b decode steps
    /// on text routing (BatchBench <c>--text</c>, GPU ms, two runs): from 12 → 3 per expert 24 sequences 15.92-16.07 → 15.67-15.71,
    /// 32: 17.13 → 16.56, 48: 19.16-19.32 → 18.19-18.22, 64: 20.32-21.06 → 19.52-19.55; from 3 → 1 per expert 8 sequences 10.91-10.92
    /// → 10.72-10.74, 16: 15.20-15.23 → 14.71-14.77, 20: 15.22-15.27 → 14.82-14.84 (likewise with fed-back random-id prompts and with
    /// fixed random ids). Fewer items than one per expert (up to 7 sequences of 4 slots) stay on the skinny GEMM or the matvec.
    /// </summary>
    private const long NativeMoeDecodeMinItemsPerExpert = 1;

    /// <summary>
    /// Bytes of one stage of <c>gemm_moe_native.cu</c>: activation rows, codes and scales of its weight rows (<paramref name="q4z"/>:
    /// Q4Z_G128's 32 code bytes per row; its d / z words are in <see cref="NativeMoeExtraShared"/>).
    /// </summary>
    private static int NativeMoeStageBytes(int columns, bool dual, bool q4z, int tileRows = NativeMoeTileRows)
        => tileRows * 128 + 2 * columns * 16 + (q4z ? 0 : 2 * (dual ? 2 : 1) * (dual ? columns / 2 : columns) / 16 * 16);

    /// <summary>The stages of <c>gemm_moe_native.cu</c> that fit the device's shared memory (<see cref="NativeMoeStages"/> or 3).</summary>
    private int NativeMoeStagesFor(int columns, bool dual, bool q4z, int tileRows = NativeMoeTileRows)
        => _opt.MaxSharedMemory >= NativeMoeStageBytes(columns, dual, q4z, tileRows) * NativeMoeStages + NativeMoeExtraShared(columns, q4z, true) ? NativeMoeStages : 3;

    /// <summary>
    /// Routed items per expert up to which the hand-written grouped MXFP4 GEMM runs <see cref="NativeMoeShortTileRows"/>-row routing
    /// tiles (<c>SHARPLIGHT_NATIVE_MOE_SHORT=n</c>, 0 for none). The 128-row tile's activation stages are mostly empty there, so the
    /// short tile's smaller stages let it run two blocks per SM (<see cref="NativeMoeConfig"/>). RTX PRO 4500, gpt-oss-20b mixed steps
    /// (BatchBench, GPU ms): 64 + 107 rows (21 items per expert) 24.72 → 24.22, but 64 + 192 rows (32 per expert) 28.72 → 29.25.
    /// </summary>
    private const long NativeMoeShortItemsPerExpert = 24;

    /// <summary>Token rows of the short routing tiles of <c>gemm_moe_native.cu</c> (see <see cref="NativeMoeShortItemsPerExpert"/>).</summary>
    private const int NativeMoeShortTileRows = 64;

    /// <summary>
    /// Routed items per expert up to which the hand-written grouped MXFP4 GEMM runs <see cref="NativeMoeDecodeTileRows"/>-row routing tiles
    /// (batched decode steps; on when the short tiles are). An expert's 32-row tile holds the 4-30 items of a decode step's
    /// skewed routing in one pass over its weights, where the skinny GEMM's 16-row tiles read a busy expert two or three times.
    /// </summary>
    private const long NativeMoeDecodeItemsPerExpert = 12;

    /// <summary>Token rows of the decode routing tiles of <c>gemm_moe_native.cu</c> (see <see cref="NativeMoeDecodeItemsPerExpert"/>).</summary>
    private const int NativeMoeDecodeTileRows = 32;

    /// <summary>
    /// The routing tile rows the hand-written grouped GEMM is compiled for: the decode and short tiles when they are on, and the full one
    /// where steps reach it (Q4Z_G128, <paramref name="q4z"/>: not by default, see <see cref="NativeMoeShortItems"/>).
    /// </summary>
    private static int[] NativeMoeTiles(bool q4z)
        => NativeMoeShortItems(q4z) is var shortItems && shortItems <= 0 ? [NativeMoeTileRows]
            : shortItems == long.MaxValue ? [NativeMoeDecodeTileRows, NativeMoeShortTileRows]
            : [NativeMoeDecodeTileRows, NativeMoeShortTileRows, NativeMoeTileRows];

    /// <summary>
    /// Routed items per expert up to which the hand-written grouped GEMM runs short tiles (<see cref="NativeMoeShortItemsPerExpert"/>,
    /// <c>SHARPLIGHT_NATIVE_MOE_SHORT</c>). Q4Z_G128 experts (<paramref name="q4z"/>) keep them at every size (<see cref="long.MaxValue"/>):
    /// the 128-row dual tile needs 255 registers per thread, so it runs one block (8 warps) per SM, where the 64-row tile runs two.
    /// RTX 4090, Qwen3-30B-A3B expert shapes (uniform routing, gate / up + down, µs): 512 tokens 398 + 223 → 339 + 224, 1,024 tokens
    /// 592 + 329 → 518 + 354, 2,048 tokens 1,024 + 573 → 856 + 601.
    /// </summary>
    private static long NativeMoeShortItems(bool q4z) => DiagnosticSwitches.NativeMoeShortItems ?? (q4z ? long.MaxValue : NativeMoeShortItemsPerExpert);

    /// <summary>
    /// Routing tile rows of the hand-written grouped MXFP4 GEMM for a step of <paramref name="items"/> routed items over
    /// <paramref name="experts"/> experts: <see cref="NativeMoeDecodeTileRows"/> up to <see cref="NativeMoeDecodeItemsPerExpert"/> items per
    /// expert, <see cref="NativeMoeShortTileRows"/> up to <see cref="NativeMoeShortItems"/>, else <see cref="NativeMoeTileRows"/>.
    /// </summary>
    private static int NativeMoeTileRowsFor(long items, long experts, bool q4z)
    {
        long shortItems = NativeMoeShortItems(q4z);
        if (shortItems > 0 && items <= Math.Min(shortItems, NativeMoeDecodeItemsPerExpert) * experts)
        {
            return NativeMoeDecodeTileRows;
        }

        return shortItems == long.MaxValue || items <= shortItems * experts ? NativeMoeShortTileRows : NativeMoeTileRows;
    }

    /// <summary>
    /// Weight rows per tile, stages and resident blocks per SM (<c>NM_BN</c>, <c>NM_STAGES</c>, <c>NM_MINB</c>) of <c>gemm_moe_native.cu</c>
    /// for <paramref name="n"/> outputs and routing tiles of <paramref name="tileRows"/> rows. A short tile runs two blocks of three stages
    /// per SM where they fit the shared memory of an SM (taken as the per-block limit plus the 1 KB the hardware reserves per block, as on
    /// compute capability 8.x-12.x; where fewer fit, the bound only caps the registers), narrowing a dual tile to 128 weight rows for it;
    /// otherwise one block with <see cref="NativeMoeTileColumns"/> and <see cref="NativeMoeStagesFor"/>. <c>SHARPLIGHT_NATIVE_MOE_BN</c>
    /// fixes the width, <c>SHARPLIGHT_NATIVE_MOE_BLOCKS=1</c> keeps one block. RTX PRO 4500, gpt-oss-20b shapes (bench/s56_moe, 171
    /// tokens, skewed routing): gate / up 0.510 → 0.492 ms (64 rows, 128-row dual tiles, two blocks), down 0.307 → 0.266 ms.
    /// </summary>
    private (int Columns, int Stages, int MinBlocks, bool Table) NativeMoeConfig(long n, bool dual, int tileRows, bool q4z)
    {
        // Q4Z_G128: 128 weight rows (its dual tiles take them anyway where two blocks fit). RTX 4090, Qwen3-30B-A3B-GPTQ-Int4 (#1447):
        // down projection 256 → 128 rows, decode steps at 16 / 32 / 64 sequences 11.56 / 15.83 / 20.33 → 11.32 / 15.42 / 19.88 ms,
        // prefill 2,048 / 8,192 tokens 18,040 / 14,180 → 18,930 / 14,700 tok/s.
        int columns = DiagnosticSwitches.NativeMoeColumns ?? (q4z ? 128 : NativeMoeTileColumns(n, dual));
        bool TwoFit(int width, int stages = 3, int staticShared = NativeMoeStaticShared)
            => 2 * (NativeMoeStageBytes(width, dual, q4z, tileRows) * (long)stages + (q4z ? NativeMoeExtraShared(width, true, false) : staticShared) + 1024)
               <= _opt.MaxSharedMemory + 1024;
        if (tileRows < NativeMoeTileRows && DiagnosticSwitches.NativeMoeBlocks != 1)
        {
            // Decode tiles: dual tiles of 128 weight rows (twice the blocks: the step reads few weights per expert) and a fourth stage.
            if (dual && DiagnosticSwitches.NativeMoeColumns is null && TwoFit(128) && (!TwoFit(columns) || tileRows == NativeMoeDecodeTileRows))
            {
                columns = 128;
            }

            if (TwoFit(columns))
            {
                // A fourth stage where it fits, for a dual tile also without the factor table (NM_TABLE=0: the 64-row dual tile's four
                // stages take an SM's 100 KB exactly). RTX PRO 4500, gpt-oss-20b gate / up, 64-row tiles (bench/s56_moe, read eviction,
                // 32-256 tokens): 0.381-0.463 → 0.369-0.457 ms.
                if (TwoFit(columns, 4) && (tileRows == NativeMoeDecodeTileRows || dual))
                {
                    return (columns, 4, 2, !q4z);
                }

                bool tableFree = dual && DiagnosticSwitches.NativeMoeTable != 1 && TwoFit(columns, 4, 0);
                return (columns, tableFree ? 4 : 3, 2, !tableFree && !q4z);
            }
        }

        return (columns, NativeMoeStagesFor(columns, dual, q4z, tileRows), 1, true);
    }

    /// <summary>
    /// Weight rows per tile of <c>gemm_moe_native.cu</c> for <paramref name="n"/> outputs: the width (256, 192 or 128 rows; dual pairs
    /// 256 or 128, their 8 warps each holding whole gate / up fragment pairs) with the most useful columns per estimated time.
    /// RTX PRO 4500, gpt-oss-20b shapes at 2048 tokens: 192 and 256 rows equally fast per column, 128 rows ~10 % slower (more
    /// activation traffic per product).
    /// </summary>
    private static int NativeMoeTileColumns(long n, bool dual)
    {
        int[] widths = dual ? [256, 128] : [256, 192, 128];
        int best = widths[0];
        double bestScore = 0;
        foreach (int width in widths)
        {
            long outputs = dual ? width / 2 : width;
            double score = (double)n / (Grid.Div(n, outputs) * outputs) * (width == 128 ? 0.9 : 1.0);
            if (score > bestScore)
            {
                bestScore = score;
                best = width;
            }
        }

        return best;
    }

    /// <summary>
    /// The CUDA C++ form of the dual epilogue <c>epi2</c> (see <see cref="DualEpilogueSource"/>) for the hand-written dual GEMM, as the
    /// <c>F8N_EPI2</c> macro over a device function, or null when the group has an operation without a CUDA form here (the generated
    /// dual GEMM then serves the pair). The expressions are those of the Slang epilogue with single-precision literals and <c>__expf</c>.
    /// </summary>
    private static string? DualEpilogueCudaSource(Node a, Node bNode, List<Node> group, Value output)
    {
        string[] supported = ["Neg", "Exp", "Log", "Sqrt", "Rsqrt", "Sigmoid", "Silu", "Gelu", "GeluTanh", "Tanh", "Relu", "Square", "Recip",
            "Add", "Sub", "Mul", "Max", "Min", "Scale", "Cast", "Clip"];
        if (group.Any(node => !supported.Contains(node.Op.Name)))
        {
            return null;
        }

        var name = new Dictionary<Value, string> { [a.Output] = "m0", [bNode.Output] = "m1" };
        var src = new StringBuilder();
        src.AppendLine("static __device__ __forceinline__ float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }");
        src.AppendLine("static __device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }");
        src.AppendLine("static __device__ __forceinline__ float sl_epi2(float m0, float m1)");
        src.AppendLine("{");
        foreach (var node in group)
        {
            var local = "v" + name.Count;
            if (!name.ContainsKey(node.Inputs[0]) || node.Inputs.Skip(1).Any(i => !name.ContainsKey(i)))
            {
                // An input from outside the pair (a bias, a mask): not expressible in this epilogue.
                return null;
            }

            src.AppendLine(CultureInfo.InvariantCulture, $"    float {local} = {SinglePrecisionLiterals(OpExpr(node, [.. node.Inputs.Select(i => name[i])]))};");
            name[node.Output] = local;
        }

        src.AppendLine(CultureInfo.InvariantCulture, $"    return {name[output]};");
        src.AppendLine("}");
        src.AppendLine("#define F8N_EPI2(a, b) sl_epi2(a, b)");
        return src.ToString();
    }

    /// <summary>Floating-point literals of a generated expression as <c>float</c> literals (C++ reads <c>1.0</c> as a double).</summary>
    /// <remarks><c>exp</c> becomes <c>__expf</c>, as in the CUDA form of the Slang kernels (<c>common.slang</c>), so the fused epilogue
    /// rounds like the elementwise launch it replaces.</remarks>
    private static string SinglePrecisionLiterals(string expression)
        => CudaExpression(expression);

    /// <summary>A generated elementwise expression in its CUDA C++ form: <c>float</c> literals and <c>__expf</c> (see <see cref="SinglePrecisionLiterals"/>).</summary>
    internal static string CudaExpression(string expression)
        => ExpCall().Replace(FloatLiteral().Replace(expression, m => m.Value + "f"), "__expf(");

    [GeneratedRegex(@"(?<![\w])exp\(")]
    private static partial Regex ExpCall();

    [GeneratedRegex(@"(?<![\w.])(\d+\.\d*([eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")]
    private static partial Regex FloatLiteral();
}
