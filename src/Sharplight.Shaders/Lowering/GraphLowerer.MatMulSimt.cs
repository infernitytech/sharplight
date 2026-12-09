using System.Globalization;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Weight matmuls without tensor cores (f32 weights under strict precision, devices without matrix features): the tiled
/// SIMT <c>gemm</c> with 16-token tiles for few rows and 64-token tiles otherwise, and the 128 x 128 <c>gemm_wide</c> for large
/// grids, split over K when the grid would leave most of the GPU idle.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>Largest row count that uses the 16-token tile.</summary>
    private const long SimtSmallTileMaxRows = 32;

    /// <summary>Output rows per tile of the SIMT gemm and its K step.</summary>
    private const long SimtTileColumns = 64;
    private const long SimtTileK = 32;

    /// <summary>Workgroups the split-K SIMT gemm aims for on a large GPU (a couple per multiprocessor).</summary>
    private const long SimtTargetWorkgroups = 1024;

    /// <summary>Largest K split of the SIMT gemm.</summary>
    private const int SimtMaxSplit = 16;

    /// <summary>Smallest row count and output width served by the 128 x 128 <c>gemm_wide</c> tile.</summary>
    private const long SimtWideMinRows = 512;
    private const long SimtWideMinColumns = 256;

    /// <summary>Tile edge (tokens and weight rows) and K step of <c>gemm_wide</c>.</summary>
    private const long SimtWideTile = 128;
    private const long SimtWideTileK = 16;

    /// <summary>Smallest row count served by <c>gemm_wide</c> on devices that run few workgroups at once (its grid fills them).</summary>
    private const long SimtWideMinRowsSmallDevice = 128;

    /// <summary>
    /// Most concurrent workgroups of a device that takes <c>gemm_wide</c> from <see cref="SimtWideMinRowsSmallDevice"/> rows: integrated
    /// GPUs (64) and small discrete ones. A larger GPU with a known count (RTX PRO 4500: 82 SMs x 6 = 492) keeps 512 rows: vit-base's
    /// [768 -> 768] at 197 rows took 24.0 us on the wide tile against 18.6 us on the 64-row one (#73).
    /// </summary>
    private const long SimtSmallDeviceWorkgroups = 128;

    /// <summary>Workgroups the split-K SIMT gemm aims for: <see cref="LoweringOptions.ConcurrentWorkgroups"/> when known.</summary>
    private long SimtWorkgroupTarget => _opt.ConcurrentWorkgroups > 0 ? _opt.ConcurrentWorkgroups : SimtTargetWorkgroups;

    /// <summary>Workgroup memory of <c>gemm_wide</c>: double-buffered 16 x 128 f32 tiles of activations and weights.</summary>
    private const long SimtWideSharedBytes = 2 * SimtWideTileK * SimtWideTile * 4 * 2;

    /// <summary>
    /// True when the device has workgroup memory to spare beyond <c>gemm_wide</c>'s 32 KB (unless <c>SHARPLIGHT_GEMM_WIDE=force</c>).
    /// Where 32 KB is the whole per-workgroup limit (Apple GPUs through MoltenVK) the tile occupies a core's workgroup memory on its
    /// own, together with 64 accumulators per thread: one workgroup per core and nothing to hide its loads behind
    /// (Qwen2.5-0.5B prefill of 128 tokens on the macOS CI's Apple GPU: 100 tok/s against 629 with the 64 x 64 tile).
    /// </summary>
    private bool SimtWideFits => DiagnosticSwitches.ForceWideSimtGemm || SimtWideSharedBytes < _opt.MaxSharedMemory;

    /// <summary>
    /// True when <paramref name="rows"/> rows of an <paramref name="n"/>-wide output use <c>gemm_wide</c>: from 512 rows, or from 128
    /// on devices that run few workgroups at once (<see cref="SimtSmallDeviceWorkgroups"/>; vit-base's 197-row matmuls on an integrated GPU: 4.5 -> 2.8 ms), on devices where
    /// the tile fits (<see cref="SimtWideFits"/>).
    /// </summary>
    private bool SimtWide(long rows, long n)
        => rows >= (SimtWorkgroupTarget <= SimtSmallDeviceWorkgroups ? SimtWideMinRowsSmallDevice : SimtWideMinRows) && n >= SimtWideMinColumns
           && DiagnosticSwitches.WideSimtGemm && SimtWideFits;

    /// <summary>Workgroup memory of <c>gemm</c> with <paramref name="tileRows"/>-token tiles: padded BK x (BM + 4) and BK x (BN + 4) f32 tiles.</summary>
    private static long SimtSharedBytes(long tileRows) => SimtTileK * (tileRows + 4 + SimtTileColumns + 4) * 4;

    /// <summary>
    /// True when <c>gemm</c>'s 64-token tile (17 KB) fits the device's workgroup memory; on 16 KB devices (the Vulkan minimum, phone
    /// GPU classes of #710) only the 16-token tile (11 KB) runs.
    /// </summary>
    private bool SimtLargeTileFits => SimtSharedBytes(64) <= _opt.MaxSharedMemory;

    /// <summary>Token rows per SIMT gemm tile for <paramref name="rows"/> activation rows of an <paramref name="n"/>-wide output.</summary>
    private long SimtTileRows(long rows, long n) => SimtWide(rows, n) ? SimtWideTile : rows <= SimtSmallTileMaxRows || !SimtLargeTileFits ? 16 : 64;

    /// <summary>The tile heights <see cref="SimtTileRows"/> can pick on this device: kernels of the others would never run, and may not even fit.</summary>
    private IEnumerable<long> SimtTileHeights()
    {
        if (DiagnosticSwitches.WideSimtGemm && SimtWideFits)
        {
            yield return SimtWideTile;
        }

        yield return 16;
        if (SimtLargeTileFits)
        {
            yield return 64;
        }
    }

    private Dictionary<string, string> SimtMacros(MatMulPlan p, long tileRows, int split, bool sliceZeroInOutput = false)
    {
        var macros = new Dictionary<string, string>(p.Macros)
        {
            ["GEMM_BM"] = tileRows.ToString(CultureInfo.InvariantCulture),
            ["GEMM_SPLITK"] = split.ToString(CultureInfo.InvariantCulture),
        };
        if (sliceZeroInOutput)
        {
            macros["SPLITK_Y0"] = "1";
        }

        return macros;
    }

    /// <summary>
    /// The SIMT kernel for tiles of <paramref name="tileRows"/> tokens: <c>gemm_wide</c> for 128, else <c>gemm</c>. <paramref name="sliceZeroInOutput"/>:
    /// K slice 0 stores into the output (<c>SPLITK_Y0</c>, <see cref="SimtSliceZeroInOutput"/>).
    /// </summary>
    private CompiledKernel SimtKernel(MatMulPlan p, long tileRows, int split, bool sliceZeroInOutput = false)
        => Lib("matmul.slang", tileRows == SimtWideTile ? "gemm_wide" : "gemm", SimtMacros(p, tileRows, split, sliceZeroInOutput));

    /// <summary>
    /// True when the split SIMT GEMM stores K slice 0's raw sums into the output and only the other slices into partials, which the
    /// reduction adds to the output in place (<c>SPLITK_Y0</c>, #2700): where the partials are an allocation of the activation arena
    /// (<see cref="LoweringOptions.OrdersEveryDispatch"/>, #2453) they set its peak (#2470), and this saves a slice of them (Qwen3-0.6B gate / up
    /// at 512 rows, split 4: 24 → 18 MiB). Elsewhere the partials are one shared scratch buffer and the kernels stay as they were.
    /// <c>SHARPLIGHT_SPLITK_Y0=0</c>: off.
    /// </summary>
    private bool SimtSliceZeroInOutput => _opt.OrdersEveryDispatch && DiagnosticSwitches.SplitKSliceZeroInOutput;

    private Grid SimtGrid(MatMulPlan p, Bindings b, uint split)
    {
        long rows = p.RowCount(b);
        long tileRows = SimtTileRows(rows, p.N);
        long tileColumns = tileRows == SimtWideTile ? SimtWideTile : SimtTileColumns;
        return new Grid(Grid.Div(p.N, tileColumns), Grid.Div(rows, tileRows), split);
    }

    /// <summary>The unsplit SIMT gemm for every tile height (rows beyond the matvecs).</summary>
    private List<KernelVariant> SimtGemmVariants(MatMulPlan p) =>
    [
        .. SimtTileHeights().Select(tileRows => new KernelVariant(
            b => SimtTileRows(p.RowCount(b), p.N) == tileRows && p.Split(b) == 1, SimtKernel(p, tileRows, 1), b => SimtGrid(p, b, 1))),
    ];

    /// <summary>
    /// K split of the SIMT gemm for <paramref name="rows"/> activation rows of a matmul whose batches reach <paramref name="rowsMax"/>
    /// rows (0: unknown): <see cref="ChooseSimtGridSplit"/>, and where the split-K partials are an allocation of the activation arena
    /// (<see cref="LoweringOptions.OrdersEveryDispatch"/>, #2453) at most the split whose partials fit the bytes the largest batch's
    /// split needs (its output's bytes when that batch is unsplit) (#2470). The arena is laid out once for the largest batch, so partials
    /// sized for a smaller batch with a larger split are what set its peak: Qwen3-0.6B at 512 rows asked for 28 MiB at 448 rows (q / k / v,
    /// output, down: splits 8-16) and 30 MiB at 320 rows (gate / up, split 8) where its 512-row batch needs 16 / 24 MiB. The cap leaves the
    /// largest batch's split and the small batches' (whose partials are small) alone. With <see cref="SimtSliceZeroInOutput"/> (#2700) the
    /// partials hold split - 1 slices, and the cap counts those (at least one slice of the largest batch, as for an unsplit one): else a small
    /// batch's split 16 (Qwen3-0.6B gate / up at 128 rows: 15 x 128 rows) outgrew the largest batch's 3 x 512. <c>SHARPLIGHT_SIMT_SPLIT_CAP=0</c>: no cap.
    /// </summary>
    private int ChooseSimtSplit(long N, long K, long rows, long rowsMax = 0)
    {
        int split = ChooseSimtGridSplit(N, K, rows);
        if (!_opt.OrdersEveryDispatch || !DiagnosticSwitches.SimtSplitCap || rowsMax <= rows || split == 1)
        {
            return split;
        }

        int inOutput = SimtSliceZeroInOutput ? 1 : 0;
        long capRows = Math.Max(ChooseSimtGridSplit(N, K, rowsMax) - inOutput, 1) * rowsMax;
        while (split > 1 && (split - inOutput) * rows > capRows)
        {
            split /= 2;
        }

        return split;
    }

    /// <summary>
    /// K split of the SIMT gemm's grid for <paramref name="rows"/> activation rows: doubles while the grid is below the target
    /// and every split keeps at least two K steps; 1 for rows the matvecs handle.
    /// </summary>
    private int ChooseSimtGridSplit(long N, long K, long rows)
    {
        if (rows <= MatvecMaxRows)
        {
            return 1;
        }

        long tileRows = SimtTileRows(rows, N);
        bool wide = tileRows == SimtWideTile;
        long tileColumns = wide ? SimtWideTile : SimtTileColumns;
        long tiles = (N + tileColumns - 1) / tileColumns * ((rows + tileRows - 1) / tileRows);
        long steps = (K + (wide ? SimtWideTileK : SimtTileK) - 1) / (wide ? SimtWideTileK : SimtTileK);
        // A wide workgroup does four times the work of a 64 x 64 one: a quarter of the workgroups fills the GPU, and each
        // split keeps at least four 16-value K steps.
        long target = wide ? SimtWorkgroupTarget / 4 : SimtWorkgroupTarget;
        long minSteps = wide ? 4 : 2;
        int split = 1;
        while (split < SimtMaxSplit && tiles * split < target && steps / (split * 2) >= minSteps)
        {
            split *= 2;
        }

        // No empty splits: the last split must still own a K step.
        while (split > 1 && (split - 1) * ((steps + split - 1) / split) >= steps)
        {
            split /= 2;
        }

        return split;
    }

    /// <summary>
    /// Split-K SIMT gemm: partial sums into a split-K scratch buffer, then <c>splitk_reduce</c>. <paramref name="activations"/>: what the
    /// GEMM reads (x, or the f16 copy <c>gemm_sg</c> reads). With <see cref="SimtSliceZeroInOutput"/> K slice 0 goes into the output and
    /// the scratch holds only the other slices.
    /// </summary>
    private Func<Bindings, bool>? EmitSimtSplitKMatMul(MatMulPlan p, TensorRef activations, MatMulEpilogueCode? epilogue = null)
    {
        if (p.SmallMatrix)
        {
            return EmitSmallMatrixSplitKMatMul(p, activations, epilogue);
        }

        long N = p.N;
        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        bool sliceZeroInOutput = SimtSliceZeroInOutput;
        long scratchBytes = 0;
        var configs = new SortedSet<(long TileRows, int Split)>();
        // The split depends on rows only through the tile height and count: probing every 16 rows covers every
        // configuration and the largest row count of each.
        for (long rows = 16; rows < rowsMax + 16; rows += 16)
        {
            long probe = Math.Min(rows, rowsMax);
            int split = p.SplitRows(probe);
            if (probe > MatvecMaxRows && split > 1)
            {
                configs.Add((SimtTileRows(probe, N), split));
                scratchBytes = Math.Max(scratchBytes, (sliceZeroInOutput ? split - 1 : split) * probe * N * 4);
            }
        }

        if (configs.Count == 0)
        {
            return null;
        }

        var partial = SplitScratch(scratchBytes);
        bool Selected(Bindings b, long tileRows, int split)
            => p.RowCount(b) > MatvecMaxRows && SimtTileRows(p.RowCount(b), p.N) == tileRows && p.Split(b) == split;

        // SPLITK_Y0: the GEMM's yout (after y) is the output, which slice 0 writes and the reduction reads and completes.
        Emit($"{MatMulLabel(p)} split-k", [p.Node],
            [.. configs.Select(c => new KernelVariant(b => Selected(b, c.TileRows, c.Split),
                SimtKernel(p, c.TileRows, c.Split, sliceZeroInOutput), b => SimtGrid(p, b, (uint)c.Split)))],
            sliceZeroInOutput
                ? [Pointer(p.X), Pointer(p.W), Pointer(partial), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)]
                : [Pointer(p.X), Pointer(p.W), Pointer(partial), TokenArg(p.X, p.RowsPerLead)],
            [p.X, p.W], sliceZeroInOutput ? [partial, p.Y] : [partial]);

        Emit($"matmul {p.Node.Output.Name} split-k reduce", [p.Node],
            [.. configs.Select(c => c.Split).Distinct().Select(split => new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == split,
                Lib("matmul.slang", "splitk_reduce", ReduceMacros(split)), b => new Grid(Grid.Div(p.RowCount(b) * N, 256))))],
            [Pointer(partial), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
            sliceZeroInOutput ? [partial, p.Y] : [partial], [p.Y]);
        return null;

        Dictionary<string, string> ReduceMacros(int split)
        {
            var macros = new Dictionary<string, string>(p.Macros) { ["SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
            if (sliceZeroInOutput)
            {
                macros["SPLITK_Y0"] = "1";
            }

            return macros;
        }
    }
}
