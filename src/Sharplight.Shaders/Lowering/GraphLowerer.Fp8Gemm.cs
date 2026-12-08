using System.Globalization;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// True when the fp8 tensor-core GEMM (<c>gemm_fp8.slang</c>, <see cref="DeviceFeatures.MatrixFp8"/>) serves
    /// prefill-sized batches of a matmul with block-scaled E4M3 weights: activations quantized to E4M3 with one scale per
    /// 128 values, f8 x f8 MMAs with f32 accumulation, one scaling per weight block. Without the feature (or with
    /// <c>SHARPLIGHT_FP8_GEMM=0</c>), and for <paramref name="weight"/> of a weight-only format (<see cref="LowPrecisionActivationsAllowed"/>),
    /// the f16 tensor-core GEMM decodes the weights instead.
    /// </summary>
    private bool UseFp8Gemm(WeightInfo? weight, DataType type, long k)
        => DiagnosticSwitches.Fp8Gemm && LowPrecisionActivationsAllowed(weight) && _opt.Has(DeviceFeatures.MatrixFp8) && _opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize == 32
           && (type == DataType.F8E4M3_B128 || type == DataType.F8E4M3_B32 || type == ShaderTypes.F8E4M3_B128R || type == ShaderTypes.F8E4M3_B32R
               || type == ShaderTypes.F8E4M3_B128G)
           && k % 128 == 0;

    /// <summary>
    /// Emits the E4M3 activation quantization and the fp8 GEMM launches of a planned matmul (see <see cref="UseFp8Gemm"/>). With
    /// <paramref name="residual"/> (#1149; the hand-written GEMM must serve, <see cref="UseNativeFp8Gemm"/>) its launches add the
    /// residual rows of the Add in their store and write the Add's output from the prompt tiles' rows on; returns the batches they serve
    /// (null: none).
    /// </summary>
    private Func<Bindings, bool>? EmitFp8Gemm(MatMulPlan p, MatMulEpilogue? residual = null)
    {
        Func<Bindings, bool>? served = null;
        EmitQuantizedGemm(p, "fp8", ActivationCode.Fp8, 128,
            (tileRows, split) => Lib("gemm_fp8.slang", "gemm_fp8", Fp8GemmMacros(p.W.Type, p.N, p.K, tileRows, split)), tokenTilesFirst: true,
            native: residual is null && UseNativeFp8Gemm(p.W.Type, p.N, p.K) ? (quantized, min, max) => DenseScaleCapacityOf(quantized) is > 0 and var xcap
                ? NativeFp8MemberVariants(p, quantized, xcap, min, max) : null : null,
            nativeEmit: residual is null ? null : (quantized, min, max) =>
            {
                if (DenseScaleCapacityOf(quantized) is not (> 0 and var xcap))
                {
                    return false;
                }

                // The decode forms (at most 64 rows) store the product as before: there the residual read costs the GEMM more than the norm
                // saves (RTX 4090, Qwen3-14B-FP8 at 16 rows: o / down +2-3 µs each, the norm unchanged; #1149).
                long residualMin = Math.Max(min, NativeFp8DecodeFormMaxRows + 1);
                if (min < residualMin)
                {
                    Emit($"{MatMulLabel(p)} fp8 native", [p.Node], NativeFp8MemberVariants(p, quantized, xcap, min, Math.Min(max, residualMin - 1)),
                        [Pointer(quantized), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)], [quantized, p.W], [p.Y]);
                }

                if (max >= residualMin)
                {
                    EmitNativeFp8Residual(p, residual, quantized, xcap, residualMin, max);
                    served = b => p.RowCount(b) >= residualMin;
                }

                return true;
            },
            nativeMinRows: BatchInvariantFp8(p.W.Type, p.N, p.K) ? 1 : NativeFp8MinRows(!_multiGemmOf.ContainsKey(p.Node)),
            fusedKernel: !Fp8FusedSplitK ? null : (tileRows, split) =>
            {
                var macros = new Dictionary<string, string>(Fp8GemmMacros(p.W.Type, p.N, p.K, tileRows, split)) { ["SPLITK_FUSED"] = "1" };
                AddCrossWorkgroupMacros(macros);
                return Lib("gemm_fp8.slang", "gemm_fp8", macros);
            });
        return served;
    }

    /// <summary>
    /// The hand-written FP8 GEMM's launches of <paramref name="p"/> for batches of <paramref name="min"/> to <paramref name="max"/> rows with
    /// the residual Add <paramref name="residual"/> in their store (#1149): every prompt form (tiles, tensor-copy tiles and their stream-K walk;
    /// <paramref name="min"/> above the decode forms' rows) reads the residual rows after y and writes the Add's output.
    /// </summary>
    private void EmitNativeFp8Residual(MatMulPlan p, MatMulEpilogue residual, TensorRef quantized, long xcap, long min, long max)
    {
        var add = residual.Group[0];
        var res = Ref(ResidualInput(add, p.Node));
        var y = Produce(residual.Output);
        bool uniform = UniformFp8ScaleGroups(p.Node.Inputs[1], p.W);
        // Batch-invariant serving (#1648): the fixed K split of the product's other rows (BatchInvariantFp8Split), its slices summed in each
        // tile (no stream-K under the option).
        int split = BatchInvariantFp8(p.W.Type, p.N, p.K) ? BatchInvariantFp8Split(p) : 1;
        bool? streamK = NativeFp8TensorCopies && split == 1 ? false : null;
        string label = $"{MatMulLabel(p)} fp8 native +residual";
        // #1483 / #1944: the bf16 residual stream (default for FP8 stores; f16 / bf16 weights only under Fast / Reduced) — the residual read and the sum stored as bf16 planes from their rows on.
        long readRows = ResidualBf16ReadRows(add, p.Node, res);
        var res16 = new ResidualBf16Rows(readRows, ResidualBf16MinRows(p, residual, y, res, readRows, min, quantizedWeights: true));
        KernelArg[] args = [Pointer(quantized), Pointer(p.W), Pointer(y), Pointer(res), TokenArg(p.X, p.RowsPerLead)];
        Emit(label, [p.Node, add], NativeFp8Variants(p.N, p.K, null, xcap, min, max, p.RowCount, uniform, streamK, residual: true, kSplit: split, res16: res16), args,
            [quantized, p.W, res], [y]);
        if (streamK is not null)
        {
            EmitStreamK(label, [p.Node, add], NativeFp8Variants(p.N, p.K, null, xcap, min, max, p.RowCount, uniform, streamK: true, residual: true, res16: res16), args,
                [quantized, p.W, res], [y], NativeFp8StreamKSlotBytes);
        }
    }

    /// <summary>
    /// The hand-written FP8 GEMM's launch variants of <paramref name="p"/> on its E4M3 rows <paramref name="quantized"/>; a member of a
    /// q / k / v group whose 128-row tiles run on tensor copies leaves the batches its multi-output form serves to it
    /// (<see cref="EmitNativeFp8TallMultiGemm"/>).
    /// </summary>
    private KernelVariant[] NativeFp8MemberVariants(MatMulPlan p, TensorRef quantized, long xcap, long min, long max)
    {
        bool uniform = UniformFp8ScaleGroups(p.Node.Inputs[1], p.W);
        // Batch-invariant serving (#1508): one K split for every row count where the decode grid does not fill the GPU.
        int split = BatchInvariantFp8(p.W.Type, p.N, p.K) ? BatchInvariantFp8Split(p) : 1;
        if (split > 1 && GemmOutputBf16MinRows(p, Math.Max(min, NativeFp8DecodeFormMaxRows + 1), fp8: true) == 0)
        {
            EmitNativeFp8SplitDecode(p, quantized, xcap, min, Math.Min(max, BatchInvariantFp8SplitLaunchMaxRows), split);
            var sliced = max > BatchInvariantFp8SplitLaunchMaxRows ? NativeFp8Variants(p.N, p.K, null, xcap, min, max, p.RowCount, uniform, kSplit: split) : [];
            if (!NativeFp8TmaSlices || max <= NativeFp8DecodeFormMaxRows || p.RowsPerLead != 1 || !p.Y.IsDense
                || p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(CultureInfo.InvariantCulture))
            {
                return sliced;
            }

            // #1640: the sliced tensor-copy tiles have a multi-output form too, for a q / k / v group whose members share the split (the
            // prompt rows only: the decode rows keep the split launch and the decode form).
            long tallMin = Math.Max(min, NativeFp8DecodeFormMaxRows + 1);
            var notMultiSliced = NoteMultiGemmTallPart(p.Node, new MultiGemmTallPart(quantized, p.W, p.Y, null, null, p.RowCount, tallMin, p.X.Shape[0],
                TallCondition(tallMin, p.RowCount), TokenArg(p.X), Fp8: true, UniformScales: uniform, KSplit: split));
            return Unless(sliced, notMultiSliced);
        }

        // #1943: decode batches past the streaming GEMM's rows whose column tiles leave SMs idle run the split launch.
        var (splitMin, splitMax, decodeSplit) = NativeFp8DecodeSplit(p, min, max);
        if (decodeSplit > 1)
        {
            EmitNativeFp8SplitDecode(p, quantized, xcap, splitMin, splitMax, decodeSplit);
        }

        bool SplitServes(Bindings b) => decodeSplit > 1 && p.RowCount(b) >= splitMin && p.RowCount(b) <= splitMax;
        // On tensor copies the stream-K variants of the 128-row tiles are a launch of their own (with the partial sums and flags).
        bool? streamK = NativeFp8TensorCopies ? false : null;
        // Every batch from 65 rows (above the decode form) runs gemm_fp8_native.cu's tiles or, on tensor copies, the 128-row tiles of
        // gemm_fp8_tma.cu (tile by tile, stream-K, or the q / k / v group's multi-output form); all of them then store the output as bf16
        // where only a fused norm group (#1247), a causal conv1d (#1305) or an attention layer's q / k / v readers (#1373) read it (#1300 for the
        // tensor-copy forms); the latter two under every precision but Full (#1914).
        long y16Min = GemmOutputBf16MinRows(p, Math.Max(min, NativeFp8DecodeFormMaxRows + 1), fp8: true);
        var variants = NativeFp8Variants(p.N, p.K, null, xcap, min, max, p.RowCount, uniform, streamK, y16Min);
        if (decodeSplit > 1)
        {
            variants = [.. variants.Select(v => v with { When = b => v.When(b) && !SplitServes(b) })];
        }

        var streamKVariants = streamK is null ? [] : NativeFp8Variants(p.N, p.K, null, xcap, min, max, p.RowCount, uniform, streamK: true, y16Min: y16Min);
        void EmitMatMulStreamK(KernelVariant[] sk) => EmitStreamK($"{MatMulLabel(p)} fp8 native", [p.Node], sk,
            [Pointer(quantized), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)], [quantized, p.W], [p.Y], NativeFp8StreamKSlotBytes);
        if (!NativeFp8TensorCopies || p.RowsPerLead != 1 || !p.Y.IsDense || p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(CultureInfo.InvariantCulture))
        {
            EmitMatMulStreamK(streamKVariants);
            return variants;
        }

        var notMulti = NoteMultiGemmTallPart(p.Node, new MultiGemmTallPart(quantized, p.W, p.Y, null, null, p.RowCount, min, p.X.Shape[0],
            TallCondition(min, p.RowCount), TokenArg(p.X), Fp8: true, UniformScales: uniform, Y16Min: y16Min));
        EmitMatMulStreamK(Unless(streamKVariants, notMulti));
        return Unless(variants, notMulti);
    }

    /// <summary>
    /// K slices of the batch-invariant FP8 product <paramref name="p"/> (#1508, <see cref="BatchInvariantFp8"/>), the same at every row count.
    /// Without a split the decode form's grid (one token tile, <see cref="NativeFp8DecodeColumns"/> weight rows per block) has as many blocks
    /// as column tiles, which leaves most SMs idle on the narrow products (Qwen3-8B k / v [4096 → 1024]: 16 blocks, q / o and down: 64).
    /// The split: the fewest equal slices of whole K blocks (a divisor of K / 128, at least <see cref="BatchInvariantFp8MinSliceBlocks"/>
    /// K blocks each) whose blocks fill <see cref="BatchInvariantFp8SplitWaves"/> waves of <see cref="GemmWaveTiles"/> blocks, counting the
    /// column tiles of a q / k / v group's other members too (siblings that run side by side on the concurrent lanes); 1 where the column
    /// tiles alone fill them. Batches of at most <see cref="BatchInvariantFp8SplitLaunchMaxRows"/> rows run it as a split launch whose last
    /// blocks add the partials (<see cref="EmitNativeFp8SplitDecode"/>), larger ones sum the same slices in each block (<c>F8N_SLICES</c>),
    /// so every row comes out alike. RTX 4090, Qwen3-8B-FP8 decode steps (wall ms at 1 / 16 / 64 rows, splits q / k / v and o / down;
    /// benchmarks/1508.md): none 12.15 / 11.34 / 14.86; 2 and 2: 11.58 / 11.45 / 15.27; 4 and 4: 11.09 / 11.38 / 15.59; 8 and 2: 11.33 /
    /// 11.46 / 15.55 (all on the split launch up to 64 rows). At most <see cref="BatchInvariantFp8MaxSplit"/> slices;
    /// <c>SHARPLIGHT_BATCH_INVARIANT_GEMM_SPLIT=n</c> caps the split at n instead (1: none).
    /// </summary>
    private int BatchInvariantFp8Split(MatMulPlan p)
    {
        if (NativeFp8DecodeColumns == NativeFp8Tile)
        {
            return 1;
        }

        long blocksK = p.K / 128;
        long tiles = _multiGemmOf.TryGetValue(p.Node, out var group)
            ? group.Members.Sum(m => Grid.Div(m.Inputs[1].Shape[0].Fixed, NativeFp8DecodeColumns))
            : Grid.Div(p.N, NativeFp8DecodeColumns);
        long target = BatchInvariantFp8SplitWaves * GemmWaveTiles;
        int cap = DiagnosticSwitches.BatchInvariantGemmSplit ?? BatchInvariantFp8MaxSplit;
        int best = 1;
        for (int split = 2; split <= cap && blocksK / split >= BatchInvariantFp8MinSliceBlocks && tiles * best < target; split++)
        {
            if (blocksK % split == 0)
            {
                best = split;
            }
        }

        return best;
    }

    /// <summary>
    /// The rows (<c>min</c> to <c>max</c>) and K slices of the split launch (<see cref="EmitNativeFp8SplitDecode"/>) that serve the decode batches
    /// of a single FP8 product <paramref name="p"/> outside batch-invariant serving (#1943): from <see cref="NativeFp8DecodeSplitMinRows"/> to
    /// 64 rows (the 64-row token tile of the decode form, one block per SM), when its <see cref="NativeFp8DecodeColumns"/>-row column tiles
    /// fill less than a wave, the most slices (whole K blocks, at least <see cref="BatchInvariantFp8MinSliceBlocks"/> each) whose blocks still
    /// fit one wave of <see cref="GemmWaveTiles"/>. Split 1: none. RTX 5090 at 64 rows (µs per launch): Gemma 4 E4B down [10240 → 2560]
    /// (40 column tiles) and Qwen3-8B down [12288 → 4096] (64), benchmarks/1943.md. <c>SHARPLIGHT_FP8_DECODE_SPLIT=0</c> turns it off.
    /// </summary>
    private (long Min, long Max, int Split) NativeFp8DecodeSplit(MatMulPlan p, long min, long max)
    {
        long lo = Math.Max(min, NativeFp8DecodeSplitMinRows), hi = Math.Min(max, NativeFp8DecodeFormMaxRows);
        if (!(DiagnosticSwitches.Fp8DecodeSplit ?? true) || lo > hi || NativeFp8DecodeColumns == NativeFp8Tile || BatchInvariantFp8(p.W.Type, p.N, p.K)
            || _multiGemmOf.ContainsKey(p.Node)
            || p.RowsPerLead != 1 || !p.Y.IsDense || p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(CultureInfo.InvariantCulture))
        {
            return (lo, hi, 1);
        }

        long blocksK = p.K / 128;
        long tiles = Grid.Div(p.N, NativeFp8DecodeColumns);
        int best = 1;
        for (int split = 2; split <= 8 && blocksK / split >= BatchInvariantFp8MinSliceBlocks && tiles * split <= GemmWaveTiles; split++)
        {
            if (blocksK % split == 0)
            {
                best = split;
            }
        }

        return (lo, hi, best);
    }

    /// <summary>Fewest rows of a decode batch on the split launch of <see cref="NativeFp8DecodeSplit"/> (<c>SHARPLIGHT_FP8_DECODE_SPLIT_ROWS=n</c>).</summary>
    private static long NativeFp8DecodeSplitMinRows => DiagnosticSwitches.Fp8DecodeSplitRows ?? NativeFp8ShortTileMaxRows + 1;

    /// <summary>
    /// Most K slices of a batch-invariant FP8 product's fixed split (<see cref="BatchInvariantFp8Split"/>, #1640): the split the two-wave target
    /// gives every Qwen3-8B product on the RTX 4090's 128 SMs (q / k / v, o, down 4 each). On the RTX 5090's 170 SMs (and 188) the target took
    /// o 8 and down 6, which made decode steps slower than 4 / 4 (Qwen3-8B-FP8, wall median ms at 1 / 4 / 16 rows, benchmarks/1640.md):
    /// uncapped 5.88 / 6.00 / 6.55, capped at 4 5.74 / 5.86 / 6.30, no split 5.80 / 5.90 / 6.30.
    /// </summary>
    private const int BatchInvariantFp8MaxSplit = 4;

    /// <summary>Waves of blocks the decode grid of a batch-invariant FP8 product's fixed split aims for (<see cref="BatchInvariantFp8Split"/>).</summary>
    private const long BatchInvariantFp8SplitWaves = 2;

    /// <summary>Fewest 128-value K blocks per slice of a batch-invariant FP8 product's fixed split (<see cref="BatchInvariantFp8Split"/>).</summary>
    private const long BatchInvariantFp8MinSliceBlocks = 4;

    /// <summary>
    /// Most rows a batch-invariant FP8 product with a fixed K split (<see cref="BatchInvariantFp8Split"/>) runs as the split launch; larger
    /// decode batches take the decode form's tiles with the slices summed in each block (<c>F8N_SLICES</c>, the same arithmetic). RTX 4090,
    /// Qwen3-8B-FP8: at 64 rows every split launch made the step slower (14.86 ms unsplit, 15.2-15.9 split), at 16 rows they broke even.
    /// <c>SHARPLIGHT_BATCH_INVARIANT_FP8_LAUNCH_ROWS=n</c> forces n.
    /// </summary>
    private static long BatchInvariantFp8SplitLaunchMaxRows => Math.Clamp(DiagnosticSwitches.BatchInvariantFp8LaunchRows ?? 16, 0, NativeFp8DecodeFormMaxRows);

    /// <summary>
    /// Emits the decode form of the batch-invariant FP8 product <paramref name="p"/> with the fixed K split <paramref name="split"/>
    /// (<see cref="BatchInvariantFp8Split"/>, #1508) for batches of <paramref name="min"/> to <paramref name="max"/> rows (at most
    /// <see cref="BatchInvariantFp8SplitLaunchMaxRows"/>): <c>gemm_fp8_native.cu</c>'s 32- / 64-row token tiles with <c>F8N_KS</c>, block z summing
    /// K slice z into the partials [split][T][N] of the split scratch; the last block of each output tile adds them in slice order into
    /// y (as <c>splitk_reduce</c> would, without its launch: 2-3 µs each on the RTX 4090, five per Qwen3-8B layer).
    /// </summary>
    private void EmitNativeFp8SplitDecode(MatMulPlan p, TensorRef quantized, long xcap, long min, long max, int split)
    {
        if (min > max)
        {
            return;
        }

        long n = p.N;
        long scratchBytes = split * max * n * 4;
        var scratch = SplitScratch(scratchBytes);
        var partial = new TensorRef(scratch, 0, DataType.F32, [scratchBytes / 4], [1], null);
        var extra = new Dictionary<string, string> { ["F8N_KS"] = split.ToString(CultureInfo.InvariantCulture) };
        int columns = NativeFp8DecodeColumns;
        bool InRange(Bindings b) => p.RowCount(b) >= min && p.RowCount(b) <= max;
        var variants = new List<KernelVariant>();
        if (min <= NativeFp8ShortTileMaxRows)
        {
            variants.Add(NativeFp8Variant(n, p.K, null, xcap, 32, columns, b => InRange(b) && p.RowCount(b) <= NativeFp8ShortTileMaxRows, p.RowCount, extra,
                kSplit: split));
        }

        if (max > NativeFp8ShortTileMaxRows)
        {
            variants.Add(NativeFp8Variant(n, p.K, null, xcap, 64, columns, b => InRange(b) && p.RowCount(b) > NativeFp8ShortTileMaxRows, p.RowCount, extra,
                kSplit: split));
        }

        var arrivals = SplitArrivals(Grid.Div(n, columns));
        Emit($"{MatMulLabel(p)} fp8 native split-k", [p.Node], variants,
            [Pointer(quantized), Pointer(p.W), new PointerArg(scratch, 0), Pointer(p.Y), Pointer(arrivals), TokenArg(p.X, p.RowsPerLead)],
            [quantized, p.W], [partial, p.Y, arrivals]);
    }

    /// <summary>
    /// The tail split of the hand-written dual FP8 GEMM (#1958, <c>gemm_fp8_native.cu</c> with <c>F8N_KSW</c>) for the decode batches of
    /// <paramref name="minRows"/> to <paramref name="maxRows"/> rows its 32- and 64-row token tiles serve (above the deep ring's and the
    /// streaming GEMM's rows): where the tiles fill whole waves and leave a short last one (<see cref="NativeFp8DualTailSplit"/>), the
    /// full waves' tiles run whole and the rest as K slices whose last block adds them and stores the epilogue. Returns the row counts
    /// the emitted launch serves. With <paramref name="store"/> (#2348, <see cref="Fp8DecodeStoreMaxRows"/>) the launch also stores the E4M3 rows
    /// of the outputs into its copy (dense scale copy of Qcap rows; group counters at Arrivals).
    /// </summary>
    private Func<long, bool> EmitNativeFp8DualTailSplit(string label, Node[] nodes, TensorRef quantized, TensorRef weightA, TensorRef weightB,
        TensorRef y, long n, long k, string cudaEpilogue, long xcap, long minRows, long maxRows, Func<Bindings, long> rows, TensorRef x, long rowsPerLead,
        (TensorRef Copy, long Qcap, TensorRef Arrivals)? store = null)
    {
        int columns = NativeFp8DecodeColumns;
        if (!(DiagnosticSwitches.Fp8DualTailSplit ?? true) || columns == NativeFp8Tile || BatchInvariantFp8(weightA.Type, n, k) || NativeFp8BlockScaledTiles
            || _opt.ComputeUnits <= 0)
        {
            return _ => false;
        }

        long streamedMax = UseFp8DecodeKernel(n, k) ? Fp8DecodeKernelMaxRows : 0;
        long tiles = n / (columns / 2);
        var bands = new List<(int TileRows, long Min, long Max, long Whole, int Split)>();
        foreach (var (tileRows, lo, hi) in new[] { (32, NativeFp8DeepMaxRows + 1, NativeFp8ShortTileMaxRows), (64, NativeFp8ShortTileMaxRows + 1, NativeFp8DecodeFormMaxRows) })
        {
            long bandMin = Math.Max(Math.Max(lo, minRows), streamedMax + 1), bandMax = Math.Min(hi, maxRows);
            if (tileRows == 64 && NativeFp8TwoBlockDecode(tiles))
            {
                // The 64-row tiles' blocks fit two waves of two blocks per SM: all resident at once, no short last wave (#2027).
                continue;
            }

            long stageBytes = NativeFp8DecodeStages(tileRows) * (tileRows + columns) * 132L;
            long blocksPerSm = Math.Max(1, (_opt.MaxSharedMemory + 1024) / (stageBytes + 1024));
            var (whole, split) = NativeFp8DualTailSplit(tiles, k / 128, _opt.ComputeUnits * blocksPerSm);
            if (bandMin <= bandMax && split > 1)
            {
                bands.Add((tileRows, bandMin, bandMax, whole, split));
            }
        }

        if (bands.Count == 0)
        {
            return _ => false;
        }

        bool Serves(long r) => bands.Any(band => r >= band.Min && r <= band.Max);
        var variants = bands.Select(band =>
        {
            var extra = new Dictionary<string, string>
            {
                ["F8N_KS"] = band.Split.ToString(CultureInfo.InvariantCulture),
                ["F8N_KSW"] = band.Whole.ToString(CultureInfo.InvariantCulture),
            };
            if (store is { } q)
            {
                extra["F8N_QSTORE"] = "1";
                extra["QCAP"] = q.Qcap.ToString(CultureInfo.InvariantCulture);
            }

            var v = NativeFp8Variant(n, k, cudaEpilogue, xcap, band.TileRows, columns, b => rows(b) >= band.Min && rows(b) <= band.Max, rows, extra);
            var grid = new Grid((uint)(band.Whole + (tiles - band.Whole) * band.Split), 1, 1);
            return v with { Grid = _ => grid };
        }).ToArray();
        // The slices' partials: per slice and row (at most the band's rows, not the session's) both matrices' outputs of the split tiles.
        long scratchBytes = bands.Max(band => band.Split * (n - band.Whole * (columns / 2)) * 2 * band.Max) * 4;
        var scratch = SplitScratch(scratchBytes);
        var partial = new TensorRef(scratch, 0, DataType.F32, [scratchBytes / 4], [1], null);
        var arrivals = SplitArrivals(tiles);
        if (store is { } stored)
        {
            Emit(label + " e4m3 out", nodes, variants,
                [Pointer(quantized), Pointer(weightA), Pointer(weightB), new PointerArg(scratch, 0), Pointer(y), Pointer(arrivals), Pointer(stored.Copy),
                    Pointer(stored.Arrivals), TokenArg(x, rowsPerLead)],
                [quantized, weightA, weightB], [partial, y, arrivals, stored.Copy, stored.Arrivals]);
            return Serves;
        }

        Emit(label, nodes, variants,
            [Pointer(quantized), Pointer(weightA), Pointer(weightB), new PointerArg(scratch, 0), Pointer(y), Pointer(arrivals), TokenArg(x, rowsPerLead)],
            [quantized, weightA, weightB], [partial, y, arrivals]);
        return Serves;
    }

    /// <summary>
    /// The tail split of a dual FP8 decode launch of <paramref name="tiles"/> weight tiles of <paramref name="blocksK"/> K blocks on
    /// <paramref name="wave"/> blocks at once (#1958): when the tiles fill at least one whole wave and leave a short last one, the whole
    /// waves' tiles run whole (<c>Whole</c>) and the rest in the most equal K slices (<c>Split</c>: a divisor of the K blocks, at least
    /// <see cref="BatchInvariantFp8MinSliceBlocks"/> each) whose blocks still fit one wave; split 1: none (also when the estimate, in K blocks per
    /// SM, gains less than <see cref="StreamKMinGain"/>). One block streams its tile at about the same pace whether or not the other SMs
    /// are busy, so a short last wave costs nearly a full one: RTX 5090, Qwen3-8B gate / up [4096 → 2 x 12288] (384 tiles of 32 outputs)
    /// at 64 rows on 170 SMs (2.26 waves) 74.3 → 68.4 µs with 340 whole tiles and 44 split in 2; at 32 rows (two blocks per SM, 1.13
    /// waves) 72.6 → 65.2 µs with 340 whole and 44 split in 4 (benchmarks/1958.md).
    /// </summary>
    private static (long Whole, int Split) NativeFp8DualTailSplit(long tiles, long blocksK, long wave)
    {
        long full = tiles / wave, rest = tiles % wave;
        if (full == 0 || rest == 0)
        {
            return (0, 1);
        }

        int best = 1;
        for (int split = 2; split <= 8 && blocksK / split >= BatchInvariantFp8MinSliceBlocks; split++)
        {
            if (blocksK % split == 0 && rest * split <= wave)
            {
                best = split;
            }
        }

        double before = (full + 1) * blocksK, after = full * blocksK + (double)blocksK / best;
        return best > 1 && after < before * (1 - StreamKMinGain) ? (full * wave, best) : (0, 1);
    }

    /// <summary>
    /// Largest batch for which the dual fp8 GEMM serves every row count (one 64-row tile). Larger batches use it only where the
    /// separate GEMMs would not split K (see <see cref="DualFp8Serves"/>).
    /// </summary>
    private const long DualFp8AlwaysMaxRows = 64;

    /// <summary>
    /// Rows above which the dual fp8 GEMM may use 128-row tiles. Below, the 64-row tiles' larger grid wins (Blackwell, 27B
    /// gate / up: 128 rows 44.7 vs 49.9 ms per mixed step, 171 rows 71.0 vs 80.0 ms; at 384 / 512 rows the tall tiles save 3-4 %).
    /// </summary>
    private const long DualFp8TallMinRows = 256;

    /// <summary>
    /// True when the dual fp8 GEMM serves <paramref name="rows"/> activation rows of an [<paramref name="k"/>→<paramref name="n"/>]
    /// pair of <paramref name="type"/> weights: from <see cref="Fp8GemmMinRows"/> to 64 rows always; above, only where the separate fp8 GEMMs run without split-K.
    /// There each output element sums its K blocks in the same order as the separate launch (the accumulation is an explicit
    /// fused multiply-add in both), and the epilogue evaluates the same expression as the elementwise kernel, so prompt
    /// prefill stays bit-identical to the separate launches. Where they split K, their partial sums round differently.
    /// <c>SHARPLIGHT_FP8_DUAL_MAX_ROWS=64</c> keeps larger batches on the separate launches.
    /// </summary>
    private bool DualFp8Serves(long rows, DataType type, long n, long k)
        => rows >= Fp8GemmMinRows(type, n, k) && (rows <= DualFp8AlwaysMaxRows
                                      || (rows <= (DiagnosticSwitches.Fp8DualGemmMaxRows ?? long.MaxValue) && QuantizedGemmSplit(n, k, rows, 128, fp8: true) == 1));

    /// <summary>
    /// True (<c>SHARPLIGHT_FP8_DUAL_SPLIT=1</c>) when the dual fp8 GEMM splits K at decode sizes (one token tile row) by wave fill
    /// (<see cref="WaveFillSplit"/>), reducing in the last workgroup of each tile (splitk.slang).
    /// </summary>
    private bool DualFp8Split => Fp8FusedSplitK && DiagnosticSwitches.Fp8DualSplit;

    /// <summary>
    /// True when the fp8 GEMM's split-K launches reduce in their last workgroups (splitk.slang), as gemm_cm2's: with cross-workgroup
    /// fences (<see cref="LoweringOptions.CrossWorkgroupFences"/>; on SPIR-V the Vulkan memory model, <see cref="AddCrossWorkgroupMacros"/>).
    /// The wrong outputs of the fused gemm_fp8 on NVIDIA Vulkan (benchmarks.md section 61) were not the stale-L1 hand-over of #433: a
    /// 4-byte groupshared flag beside the fp8 tiles made the driver compute wrong products in every fused launch, plain or coherent;
    /// splitk.slang's flag is 16 bytes since #540 (benchmarks.md section 304).
    /// </summary>
    private bool Fp8FusedSplitK => DiagnosticSwitches.SplitKFused && _opt.CrossWorkgroupFences;

    /// <summary>
    /// Emits the dual fp8 GEMM of a matmul pair sharing x (gate / up) for the batches <see cref="DualFp8Serves"/> accepts: one
    /// launch reads the E4M3 activations once, multiplies both weight matrices (their 16-row fragments alternate in the B tile)
    /// and stores the fused elementwise group <paramref name="epilogueSource"/> defines as <c>epi2</c>, instead of two GEMMs
    /// (with split-K partials and reductions at small batches) and an elementwise launch. No split-K: a workgroup covers half as
    /// many outputs, so the grid has twice the column tiles of a single matmul. Above <see cref="DualFp8TallMinRows"/> rows it
    /// uses 128-row tiles where they pad no more rows than 64-row tiles (half the weight passes; each output still sums its K
    /// blocks in the same order, so the result does not depend on the tile height; <c>SHARPLIGHT_FP8_DUAL_TALL=0</c> keeps
    /// 64-row tiles). Returns false when it does not apply. With <c>cudaEpilogue</c> (the CUDA C++ form of the epilogue,
    /// <see cref="DualEpilogueCudaSource"/>) the hand-written dual GEMM serves batches from <see cref="NativeGemmMinRows"/> rows;
    /// <c>serves</c> tells the row counts the emitted launches cover.
    /// </summary>
    private bool EmitDualFp8Gemm(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead, TensorRef weightA,
        TensorRef weightB, TensorRef y, long n, long k, string epilogueSource, string? cudaEpilogue, out Func<long, bool> serves, Value? output = null,
        bool uniformScales = false)
    {
        serves = _ => false;
        long minRows = Fp8GemmMinRows(weightA.Type, n, k);
        long rowsMax = x.Shape[0] * rowsPerLead;
        if (!DiagnosticSwitches.Fp8DualGemm || !UseFp8Gemm(weightA.Buffer.Weight, weightA.Type, k) || UseMmq(weightA.Type, n, k) || rowsMax < minRows
            || MmqLayout(64)[3] % 2 != 0)
        {
            return false;
        }

        // Batch-invariant serving (#1472): only the hand-written dual GEMM, from one row (LowerDualMatMul checked that it applies).
        bool invariant = BatchInvariantFp8(weightA.Type, n, k);
        if (invariant && (cudaEpilogue is null || weightB.Type != weightA.Type))
        {
            return false;
        }

        var quantized = QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, minRows, rowsMax, ActivationCode.Fp8);
        Func<Bindings, long> rows = b => Rows(b, x) * rowsPerLead;
        // From NativeGemmMinRows rows the hand-written dual GEMM serves every batch (no K split needed at that size).
        long xcap = DenseScaleCapacityOf(quantized);
        long nativeMin = cudaEpilogue is not null && UseNativeFp8Gemm(weightA.Type, n, k) && weightB.Type == weightA.Type && xcap > 0
            ? Math.Max(minRows, invariant ? 1 : NativeFp8MinRows(decode: true)) : long.MaxValue;
        if (invariant && nativeMin == long.MaxValue)
        {
            // No dense activation scales: the two products serve the pair (LowerDualMatMul), each batch-invariant.
            return false;
        }
        bool Generated(long r) => r < nativeMin && DualFp8Serves(r, weightA.Type, n, k);
        serves = r => r >= nativeMin || Generated(r);
        bool tall = DiagnosticSwitches.Fp8DualGemmTall && rowsMax > DualFp8AlwaysMaxRows && MmqLayout(128)[3] % 2 == 0;
        int TileRows(long r) => tall && r > DualFp8TallMinRows && (r + 127) / 128 * 2 == (r + 63) / 64 ? 128 : (int)DualFp8AlwaysMaxRows;
        var variants = new List<KernelVariant>();
        // From storeMin rows the pair stores the E4M3 rows of its readers instead (its own launch below).
        long storeMin = rowsMax >= nativeMin && NativeFp8TensorCopies && UseNativeFp8Gemm(weightA.Type, n, k)
            ? Fp8StoreMinRows(output, y, n, cudaEpilogue) : long.MaxValue;
        // The store runs on the 128-row tiles of gemm_fp8_tma.cu, the f32 form on the tile height of the separate GEMMs (#144), whose
        // 64-row tiles (gemm_fp8_native.cu) round differently: the store serves only the batches from storeMin that take 128-row tiles,
        // so that its codes stay those quantize_fp8 writes from the f32 outputs (#547: 1,024 rows of [1024 -> 512] took 64-row tiles on
        // the 82 SMs of an RTX PRO 4500, the store 128-row ones). The readers take the stored rows from one row count on, so the store
        // starts after the last batch with 64-row tiles. The choice depends on the 64- and 128-row tile counts only, so it is the same
        // within each 64-row band (64 m, 64 m + 64].
        for (long r = rowsMax; r >= storeMin && storeMin != long.MaxValue; r = (r - 1) / 64 * 64)
        {
            if (NativeFp8TileRows(r, n, k, dual: true) != NativeFp8Tile)
            {
                storeMin = r + 1;
                break;
            }
        }

        // From storeMin rows, the steps whose tile-pair walk does not take a costly extra wave (#1779). The choice depends on the
        // 128-row tile count only, so one row per 128-row band decides whether the store launch is needed at all.
        if (storeMin > rowsMax || !Fp8StoreProbeRows(storeMin, rowsMax).Any(r => Fp8StoreServes(r, n)))
        {
            storeMin = long.MaxValue;
        }

        long storeFrom = storeMin;
        bool Stores(long r) => r >= storeFrom && Fp8StoreServes(r, n);
        // #2348: decode forms up to decodeStoreMax rows store the readers' E4M3 rows beside the f32 rows (their own launches below).
        long decodeStoreMax = rowsMax >= nativeMin ? Math.Min(rowsMax, Fp8DecodeStoreMaxRows(output, y, n, k, cudaEpilogue)) : 0;
        bool decodeStore = decodeStoreMax >= nativeMin;
        bool DecodeStores(long r) => decodeStore && r >= nativeMin && r <= decodeStoreMax;
        TensorRef? copy = null;
        long qcap = 0;
        if (storeMin != long.MaxValue || decodeStore)
        {
            // The readers' E4M3 rows of the output (as AddFp8CopyOutput allocates them for a norm), written by the store launches at the
            // steps Stores / DecodeStores select; their quantize_fp8 launches run for the other steps only (NormFp8Copy).
            long outRows = y.Shape.Aggregate(1L, (a, d) => a * d) / n;
            long allocatedRows = Fp8ActivationRows(outRows, n + n / 32);
            var allocation = new object();
            long offset = _alloc.Allocate(allocation, allocatedRows * (n + n / 32));
            if (!_rootScratch.TryGetValue(output!, out var list))
            {
                _rootScratch[output!] = list = [];
            }

            list.Add(allocation);
            long[] shape = [allocatedRows, n + n / 32];
            copy = new TensorRef(_arena, offset, DataType.U8, shape, TensorRef.DenseStrides(shape), y.Symbol);
            NoteDenseScales(copy, outRows);
            _fp8Copies[output!] = (copy, r => Stores(r) || DecodeStores(r));
            qcap = DenseScaleCapacityOf(copy);
        }

        Func<long, bool> tailSplit = _ => false;
        if (rowsMax >= nativeMin)
        {
            // #1958: decode batches whose last wave of tiles is short run the tail split instead (with the E4M3 store where its rows store).
            var plainSplit = EmitNativeFp8DualTailSplit($"{label} fp8 native tail-split", nodes, quantized, weightA, weightB, y, n, k, cudaEpilogue!, xcap,
                decodeStore ? decodeStoreMax + 1 : nativeMin, rowsMax, rows, x, rowsPerLead);
            var storeSplit = decodeStore
                ? EmitNativeFp8DualTailSplit($"{label} fp8 native tail-split", nodes, quantized, weightA, weightB, y, n, k, cudaEpilogue!, xcap,
                    nativeMin, decodeStoreMax, rows, x, rowsPerLead, (copy!, qcap, Fp8StoreArrivals(n)))
                : _ => false;
            tailSplit = r => plainSplit(r) || storeSplit(r);
            variants.AddRange(NativeFp8Variants(n, k, cudaEpilogue, xcap, nativeMin, rowsMax, rows, uniformScales)
                .Select(v => v with { When = b => v.When(b) && !Stores(rows(b)) && !DecodeStores(rows(b)) && !tailSplit(rows(b)) }));
        }

        // One token tile row (decode): optionally K split with the reduction in the last workgroups (DualFp8Split).
        int outputs64 = MmqColumns((int)DualFp8AlwaysMaxRows) / 2;
        int DualSplit(long r) => DualFp8Split && r <= DualFp8AlwaysMaxRows && Generated(r)
            ? WaveFillSplit(Grid.Div(n, outputs64), k / 128, GemmWaveTiles) : 1;
        foreach (int tileRows in tall ? new[] { 64, 128 } : [(int)DualFp8AlwaysMaxRows])
        {
            int outputs = MmqColumns(tileRows) / 2;
            var macros = Fp8GemmMacros(weightA.Type, n, k, tileRows, 1);
            macros["DUAL"] = "1";
            macros["KERNEL_GEMM_FP8"] = "1";
            var kernel = _compiler.Compile("gemm_fp8_dual.slang", epilogueSource, "gemm_fp8", _opt.Target, macros, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
            variants.Add(new KernelVariant(b => Generated(rows(b)) && TileRows(rows(b)) == tileRows && DualSplit(rows(b)) == 1, kernel,
                b => new Grid(Grid.Div(rows(b), tileRows), Grid.Div(n, outputs))));
        }

        Emit($"{label} fp8", nodes, variants, [Pointer(quantized), Pointer(weightA), Pointer(weightB), Pointer(y), TokenArg(x, rowsPerLead)],
            [quantized, weightA, weightB], [y]);
        if (decodeStore)
        {
            // The decode forms with the E4M3 row store: the f32 rows (read back by each group's last block) and the readers' rows.
            var storeArrivals = Fp8StoreArrivals(n);
            Emit($"{label} fp8 e4m3 out decode", nodes, [.. NativeFp8Variants(n, k, cudaEpilogue, xcap, nativeMin, decodeStoreMax, rows,
                    qcap: qcap).Select(v => v with { When = b => v.When(b) && DecodeStores(rows(b)) && !tailSplit(rows(b)) })],
                [Pointer(quantized), Pointer(weightA), Pointer(weightB), Pointer(y), Pointer(copy!), Pointer(storeArrivals), TokenArg(x, rowsPerLead)],
                [quantized, weightA, weightB], [y, copy!, storeArrivals]);
        }

        if (storeMin != long.MaxValue)
        {
            Emit($"{label} fp8 e4m3 out", nodes, NativeFp8TmaVariants(n, k, cudaEpilogue, xcap, b => Stores(rows(b)), rows, qcap, uniformScales),
                [Pointer(quantized), Pointer(weightA), Pointer(weightB), Pointer(copy!), TokenArg(x, rowsPerLead)],
                [quantized, weightA, weightB], [copy!]);
        }
        var splits = new SortedSet<int>();
        long scratchBytes = 0;
        for (long r = minRows; r <= Math.Min(rowsMax, DualFp8AlwaysMaxRows); r++)
        {
            if (DualSplit(r) is > 1 and var s)
            {
                splits.Add(s);
                scratchBytes = Math.Max(scratchBytes, s * r * 2 * n * 4);
            }
        }

        if (splits.Count > 0)
        {
            var scratch = SplitScratch(scratchBytes);
            var partial = new TensorRef(scratch, 0, DataType.F32, [scratchBytes / 4], [1], null);
            var arrivals = SplitArrivals(Grid.Div(n, outputs64));
            var splitVariants = splits.Select(s =>
            {
                var macros = Fp8GemmMacros(weightA.Type, n, k, (int)DualFp8AlwaysMaxRows, s);
                macros["DUAL"] = "1";
                macros["KERNEL_GEMM_FP8"] = "1";
                macros["SPLITK_FUSED"] = "1";
                AddCrossWorkgroupMacros(macros);
                var kernel = _compiler.Compile("gemm_fp8_dual.slang", epilogueSource, "gemm_fp8", _opt.Target, macros, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
                return new KernelVariant(b => DualSplit(rows(b)) == s, kernel, b => new Grid(Grid.Div(rows(b), DualFp8AlwaysMaxRows), Grid.Div(n, outputs64), (uint)s));
            });
            Emit($"{label} fp8 split-k", nodes, [.. splitVariants],
                [Pointer(quantized), Pointer(weightA), Pointer(weightB), new PointerArg(scratch, 0), Pointer(y), Pointer(arrivals), TokenArg(x, rowsPerLead)],
                [quantized, weightA, weightB], [partial, y, arrivals]);
        }

        return true;
    }

    private Dictionary<string, string> Fp8GemmMacros(DataType type, long n, long k, int tileRows, int split)
    {
        var layout = MmqLayout(tileRows);
        if (layout[0] * layout[2] * 16 != tileRows)
        {
            throw new NotSupportedException($"fp8 GEMM layout {string.Join(',', layout)} does not give {tileRows}-token tiles.");
        }

        var macros = Macros(("KERNEL_GEMM_FP8", 1), ("WBLOCK", type.BlockSize), ("K", k), ("N", n), ("Y_STRIDE", n), ("ROW_BYTES", type.ByteSize(k) + "ull"),
            ("F8_WM", layout[0]), ("F8_WN", layout[1]), ("F8_FM", layout[2]), ("F8_FN", layout[3]), ("SPLITK", split),
            ("F8_GENERIC_LAYOUT", DiagnosticSwitches.MmqGenericLayout),
            ("F8_SPLIT", type == ShaderTypes.F8E4M3_B128R || type == ShaderTypes.F8E4M3_B32R || type == ShaderTypes.F8E4M3_B128G ? 1 : 0));
        if (type == ShaderTypes.F8E4M3_B128G)
        {
            macros["F8_GROUPED"] = "1";
        }

        foreach (var (name, value) in DiagnosticSwitches.GemmExtraMacros)
        {
            macros[name] = value;
        }

        return macros;
    }
}
