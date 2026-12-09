using System.Globalization;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Weight matmuls on 8x8 subgroup matrices (<see cref="Runtime.DeviceFeatures.MatrixF16Small"/>, Metal simdgroup_matrix): the
/// <c>gemm_sg</c> tile (128 tokens x 32 rows or 64 x 64, see <see cref="SmallMatrixTiles"/>), split over K when the grid would leave
/// most of the GPU idle (partials into the split-K scratch, then <c>splitk_reduce</c> or, see <see cref="GraphLowerer.SmallMatrixSplitKFusedUsable"/>,
/// the reduction in the last workgroup of each tile). It reads the shared f16 copy of x the tensor-core GEMMs read (row-ranged unless
/// <c>SHARPLIGHT_F16_RANGE=0</c>, so activations beyond f16's range stay finite; #312). With tensor operations
/// (<see cref="Runtime.DeviceFeatures.MatrixTensorOps"/>) a 64 x 128 tile multiplies on Metal 4 <c>matmul2d</c> (<c>GEMM_TM</c>).
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>Token rows and output columns of a <c>gemm_sg</c> tile.</summary>
    private readonly record struct SmallMatrixTile(long Rows, long Columns);

    /// <summary>
    /// The <c>gemm_sg</c> tiles, preferred first: on simdgroup matrices 128 x 32 (4 SIMD-groups over the tokens: a K step dequantizes 32
    /// weight rows for 128 tokens) and 64 x 64 for row counts the taller tile would pad more (#788, see <see cref="SmallMatrixTileFor"/>);
    /// one tile with tensor operations (<c>GEMM_TM</c>: form 2 128 x 64, form 1 64 x 128). <c>SG_TBM</c> / <c>SG_TBN</c> (form 2:
    /// <c>SG_TM2_BN</c>) in <c>SHARPLIGHT_GEMM_SG_MACROS</c> fix one tile (experiments).
    /// </summary>
    private SmallMatrixTile[] SmallMatrixTiles => TensorOpsGemm
        ? [DiagnosticSwitches.TensorOpsGemmForm == 2 ? new(128, SmallMatrixTileMacro("SG_TM2_BN", 64)) : new(64, 128)]
        : DiagnosticSwitches.SmallMatrixGemmExtraMacros.ContainsKey("SG_TBM") || DiagnosticSwitches.SmallMatrixGemmExtraMacros.ContainsKey("SG_TBN")
            ? [new(SmallMatrixTileMacro("SG_TBM", 128), SmallMatrixTileMacro("SG_TBN", 32))]
            : [new(128, 32), new(64, 64)];

    /// <summary>
    /// The tile for <paramref name="rows"/> activation rows: the first of <see cref="SmallMatrixTiles"/> unless the second pads fewer rows
    /// (Llama-3.1-8B gate on the M6: 128 x 32 4.45 TFLOPS at 512 / 2048 rows, but 2.8 against 64 x 64's 3.65 at 160 rows). Both sum
    /// every output in the same order, so the choice changes no bit of the result.
    /// </summary>
    private SmallMatrixTile SmallMatrixTileFor(long rows)
    {
        var tiles = SmallMatrixTiles;
        return tiles.Length == 1 || Grid.Div(rows, tiles[0].Rows) * tiles[0].Rows <= Grid.Div(rows, tiles[1].Rows) * tiles[1].Rows ? tiles[0] : tiles[1];
    }

    /// <summary>
    /// Row counts standing for every launch form of <c>gemm_sg</c> up to <paramref name="rowsMax"/> rows: tile and split depend on the rows
    /// only through their blocks of the smallest tile's rows (every tile's rows are a multiple of it), so the last row count of each block
    /// above the matvecs.
    /// </summary>
    private IEnumerable<long> SmallMatrixProbeRows(long rowsMax)
    {
        long step = SmallMatrixTiles.Min(t => t.Rows);
        for (long rows = step; rows < rowsMax + step; rows += step)
        {
            long probe = Math.Min(rows, rowsMax);
            if (probe > MatvecMaxRows)
            {
                yield return probe;
            }
        }
    }

    /// <summary>K step of a <c>gemm_sg</c> tile.</summary>
    private const long SmallMatrixTileK = 32;

    private static long SmallMatrixTileMacro(string name, long fallback)
        => DiagnosticSwitches.SmallMatrixGemmExtraMacros.TryGetValue(name, out var v) ? long.Parse(v, CultureInfo.InvariantCulture) : fallback;

    /// <summary>Largest K split of <c>gemm_sg</c>, and the K steps each split keeps at least.</summary>
    private const int SmallMatrixMaxSplit = 8;
    private const long SmallMatrixMinSteps = 4;

    private CompiledKernel SmallMatrixKernel(MatMulPlan p, int split, SmallMatrixTile tile, bool fused = false)
    {
        var macros = new Dictionary<string, string>(p.Macros) { ["GEMM_SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
        if (fused)
        {
            macros["SPLITK"] = split.ToString(CultureInfo.InvariantCulture);
            macros["SPLITK_FUSED"] = "1";
            AddCrossWorkgroupMacros(macros);
        }

        if (TensorOpsGemm)
        {
            macros["GEMM_TM"] = DiagnosticSwitches.TensorOpsGemmForm.ToString(CultureInfo.InvariantCulture);
            macros["SG_TM2_K"] = SmallMatrixTm2Step(p.K).ToString(CultureInfo.InvariantCulture);
            foreach (var (name, value) in DiagnosticSwitches.SmallMatrixGemmExtraMacros)
            {
                macros[name] = value;
            }
        }
        else
        {
            if (!SmallMatrixDoubleBuffer)
            {
                macros["SG_DB"] = "0";
            }

            foreach (var (name, value) in DiagnosticSwitches.SmallMatrixGemmExtraMacros)
            {
                macros[name] = value;
            }

            macros["SG_TBM"] = tile.Rows.ToString(CultureInfo.InvariantCulture);
            macros["SG_TBN"] = tile.Columns.ToString(CultureInfo.InvariantCulture);
        }

        return Lib("matmul.slang", "gemm_sg", macros);
    }

    /// <summary>
    /// The split-f16 <c>gemm_sg</c> on tensor operations (<see cref="MatMulPlan.TensorOpsSplit"/>, #1318) with K split
    /// <paramref name="split"/> (partial slices of dense rows of N, reduced by <c>splitk_reduce</c>) and, unsplit,
    /// <paramref name="epilogue"/> in its store.
    /// </summary>
    private CompiledKernel TensorOpsSplitKernel(MatMulPlan p, int split, MatMulEpilogueCode? epilogue)
    {
        var macros = new Dictionary<string, string>(p.Macros) { ["GEMM_SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
        if (split > 1)
        {
            macros["Y_STRIDE"] = p.N.ToString(CultureInfo.InvariantCulture);
        }

        foreach (var (name, value) in DiagnosticSwitches.SmallMatrixGemmExtraMacros)
        {
            macros[name] = value;
        }

        return epilogue is null || split > 1 ? Lib("matmul.slang", "gemm_sg", macros) : MatMulEpilogueKernel(epilogue, "gemm_sg", macros);
    }

    /// <summary>
    /// True when the simdgroup form of <c>gemm_sg</c> stages through two buffers (<c>SG_DB</c>, one barrier per K step): only on devices
    /// with <see cref="Runtime.DeviceFeatures.MatrixTensorOps"/> (Apple GPU family 10), which run it only with <c>SHARPLIGHT_GEMM_TM=0</c>
    /// and where it is 9-12 % faster (M6, #788). Without tensor operations it is off (#915): on the CI M1 VM the second buffer costs
    /// prefill (Qwen2.5-0.5B Q4_K_M pp512 1380-1394 → 1803-1823 tok/s with <c>SG_DB=0</c>, kernels 1.06-1.17 → 1.42-1.58 TFLOPS at 512
    /// rows; benchmarks §310), and M2-M4 (unmeasured) are assumed to behave like the M1. <c>SG_DB</c> in
    /// <c>SHARPLIGHT_GEMM_SG_MACROS</c> overrides it; outputs are bit-identical either way.
    /// </summary>
    private bool SmallMatrixDoubleBuffer => _opt.Has(Runtime.DeviceFeatures.MatrixTensorOps);

    /// <summary>
    /// True when <c>gemm_sg</c> runs each K step's product as one tensor operation over the staged tiles (<c>GEMM_TM</c>,
    /// <see cref="Runtime.DeviceFeatures.MatrixTensorOps"/>: Metal 4 <c>matmul2d</c> on the matrix units of Apple GPU family 10, ~3x the
    /// simdgroup-matrix products there, #717); <c>SHARPLIGHT_GEMM_TM=0</c> keeps the simdgroup matrices.
    /// </summary>
    private bool TensorOpsGemm => DiagnosticSwitches.TensorOpsGemm && _opt.Has(Runtime.DeviceFeatures.MatrixTensorOps);

    /// <summary>
    /// True when the split-K <c>gemm_sg</c> reduces in the last workgroup of each output tile (splitk.slang <c>SPLITK_FINISH</c>, #1436)
    /// instead of a <c>splitk_reduce</c> launch: Metal with <see cref="Runtime.DeviceFeatures.CoherentDeviceMemory"/> (the partials cross
    /// threadgroups as <c>coherent(device)</c> scalar stores handed off with device-scope fences), bit-identical to the separate reduction.
    /// By default only on the simdgroup-matrix form (M1-M4, or <c>SHARPLIGHT_GEMM_TM=0</c>): on the M6 it made 32-128-row prompt steps
    /// 0.4-1.7 % faster there, but 0.2-4 % slower on the tensor-operation form (128 x 64 tiles, whose tensor store becomes coherent scalar
    /// stores and whose last workgroup reduces twice the elements; docs/benchmarks/1436.md). <c>SHARPLIGHT_GEMM_SG_SPLITK_FUSED=1|0</c>
    /// forces it on (not tensor-operation form 1, which has no per-element store) or off.
    /// </summary>
    private bool SmallMatrixSplitKFusedUsable
        => _opt.Target == ShaderTarget.Metal && _opt.Has(Runtime.DeviceFeatures.CoherentDeviceMemory)
           && (DiagnosticSwitches.SmallMatrixSplitKFused ?? !TensorOpsGemm)
           && !(TensorOpsGemm && DiagnosticSwitches.TensorOpsGemmForm == 1);

    private static Grid SmallMatrixGrid(MatMulPlan p, Bindings b, uint split, SmallMatrixTile tile)
        => new(Grid.Div(p.N, tile.Columns), Grid.Div(p.RowCount(b), tile.Rows), split);

    /// <summary>
    /// K split of <c>gemm_sg</c> for <paramref name="rows"/> activation rows: doubles while the grid is below the device's concurrent
    /// workgroups and every split keeps <see cref="SmallMatrixMinSteps"/> K steps; 1 for rows the matvecs handle.
    /// </summary>
    private int ChooseSmallMatrixSplit(long n, long k, long rows)
    {
        if (rows <= MatvecMaxRows)
        {
            return 1;
        }

        // Workgroups of any tile count alike: the smaller tiles (128 threads) fill the GPU better (4096 x 4096 at 200 rows: 2.1 ms unsplit
        // against 2.3 ms split in two on the M6).
        var tile = SmallMatrixTileFor(rows);
        long tiles = Grid.Div(n, tile.Columns) * Grid.Div(rows, tile.Rows);
        long steps = (k + SmallMatrixTileK - 1) / SmallMatrixTileK;
        int split = 1;
        while (split < SmallMatrixMaxSplit && tiles * split < SimtWorkgroupTarget && steps / (split * 2) >= SmallMatrixMinSteps)
        {
            split *= 2;
        }

        return split;
    }

    /// <summary>
    /// The matvec launch on f32 x, the f16 copy of x for the rows beyond the matvecs (<see cref="QuantizedActivations"/>: shared by the
    /// matmuls reading the same rows, row-ranged under the f16 range guard) and the unsplit <c>gemm_sg</c> reading it, followed by the
    /// undoing of the copy's row scales. Returns the copy, the plan whose macros the split-K launches build on and the bindings whose
    /// unsplit <c>gemm_sg</c> applied <paramref name="epilogue"/> in its store (null when none does; see <see cref="SmallMatrixEpilogue"/>).
    /// </summary>
    private (TensorRef Activations, MatMulPlan Plan, Func<Bindings, bool>? EpilogueServed) EmitSmallMatrixMatMul(MatMulPlan p, MatMulEpilogueCode? epilogue)
    {
        if (!p.GemmOnly)
        {
            Emit(MatMulLabel(p), [p.Node], MemberMatvecVariants(p, p.Macros, PlanMatvecVariants(p)),
                [Pointer(p.X), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
                [p.X, p.W], [p.Y]);
        }

        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        if (rowsMax <= MatvecMaxRows)
        {
            return (p.X, p, null);
        }

        // The GEMM's rows start above the matvecs and above the two-tile matvec_mma (#907), which reads the f32 rows: a producer skipping
        // its f32 rows (MM_EPI_F16 2, a norm's copy) must see this reader take the copy only from there (#1893, as the split-f16 form, #1384).
        var half = QuantizedActivations(MatMulLabel(p), [p.Node], p.Node.Inputs[0], p.X, p.XStride, p.RowsPerLead, p.K, WideFewRowMmaRows(p) + 1, rowsMax,
            ActivationCode.F16);
        var halfPlan = new MatMulPlan
        {
            Node = p.Node,
            X = p.X,
            W = p.W,
            Y = p.Y,
            N = p.N,
            K = p.K,
            XStride = p.XStride,
            RowsPerLead = p.RowsPerLead,
            Macros = WithRangeScales(new Dictionary<string, string>(p.Macros) { ["X_STRIDE"] = p.K.ToString(CultureInfo.InvariantCulture), ["X_F16"] = "1" }, half),
            Coop = false,
            SmallMatrix = true,
            WorkgroupMatrix = false,
            SplitRows = p.SplitRows,
        };
        var tiles = SmallMatrixProbeRows(rowsMax).Where(rows => p.SplitRows(rows) == 1).Select(SmallMatrixTileFor).Distinct().ToList();
        if (tiles.Count == 0)
        {
            tiles.Add(SmallMatrixTiles[0]);
        }

        var stored = SmallMatrixEpilogue(p, epilogue) ? epilogue : null;
        if (stored is not null)
        {
            return (half, halfPlan, EmitSmallMatrixEpilogueGemm(p, halfPlan, half, stored, tiles[0]));
        }

        if (epilogue is null && SmallMatrixRelativeOperandStore(p) is { } identity)
        {
            // #1837: a tensor-operation RelativeAttention's f16 operand rows (a conformer's position projection) through the store epilogue
            // form with the identity epilogue (Y_HALF 2; the store undoes the row-ranged copy's scales).
            var relative = SplitReduceRelativeOperand(p, p.Node.Output, p.Y)!.Value;
            _smallMatrixKvCopies[p.Node] = relative.Copy;
            relative.Operand.Served.Add(EmitSmallMatrixEpilogueGemm(p, halfPlan, half, identity, tiles[0]));
            _smallMatrixKvCopies.Remove(p.Node);
            return (half, halfPlan, null);
        }

        Emit(MatMulLabel(p), [p.Node],
            [.. tiles.Select(tile => new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == 1 && SmallMatrixTileFor(p.RowCount(b)) == tile,
                SmallMatrixKernel(halfPlan, 1, tile), b => SmallMatrixGrid(p, b, 1, tile)))],
            [Pointer(half), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
            [half, p.W], [p.Y]);
        if (_rangeScales.TryGetValue(half, out long scales))
        {
            // The rows of a row-ranged copy that were scaled leave scaled outputs; split-K undoes them in its reduction.
            Emit($"{MatMulLabel(p)} f16 range", [p.Node],
                [new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == 1,
                    Lib("data.slang", "f16_range_unscale", Macros(("N", p.N), ("Y_STRIDE", p.Macros["Y_STRIDE"]), ("X_RS", scales + "ull"))),
                    b => new Grid(Grid.Div(p.RowCount(b), 64)))],
                [Pointer(half), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
                [half, p.Y], [p.Y]);
        }

        return (half, halfPlan, null);
    }

    /// <summary>
    /// The identity store epilogue for the unsplit <c>gemm_sg</c> of <paramref name="p"/> (no fused group) when its output is the operand of
    /// a tensor-operation RelativeAttention (<see cref="SplitReduceRelativeOperand"/>, #1837), so that the store epilogue form writes the
    /// operand's f16 rows (<c>Y_HALF</c>, which that form's store takes); null otherwise or where the form does not apply (as
    /// <see cref="SmallMatrixEpilogue"/>).
    /// </summary>
    private MatMulEpilogueCode? SmallMatrixRelativeOperandStore(MatMulPlan p)
    {
        if (!DiagnosticSwitches.SmallMatrixEpilogue || !TensorOpsGemm || DiagnosticSwitches.TensorOpsGemmForm != 2
            || p.Macros["Y_STRIDE"] != p.N.ToString(CultureInfo.InvariantCulture) || !DenseRowsOf(p.Y, p.N) || _multiGemmOf.ContainsKey(p.Node)
            || SplitReduceRelativeOperand(p, p.Node.Output, p.Y) is null)
        {
            return null;
        }

        const string Source = "#include \"math_ext.slang\"\nfloat mm_epi(float m0, float a0, float a1, float a2) {\n  return m0;\n}\n#include \"matmul.slang\"\n";
        return new MatMulEpilogueCode(Source, [], [], p.Y, [], "", p.Node.Output);
    }

    /// <summary>
    /// True when the unsplit <c>gemm_sg</c> and its <c>splitk_reduce</c> apply <paramref name="epilogue"/> (a folded bias / GELU / residual
    /// group of f16 / bf16 weights, #1757) in their store: the tensor-operation form 2 (one tile, <c>MM_EPI</c> in its per-element store),
    /// dense output rows of N, not a member of a multi-output group (but for the identity epilogue of a cache store,
    /// <see cref="SmallMatrixCacheStore"/>, which no group launch has to repeat: the steps a group's launch serves keep the cache write).
    /// <c>SHARPLIGHT_SG_EPILOGUE=0</c> keeps the group's own launch.
    /// </summary>
    private bool SmallMatrixEpilogue(MatMulPlan p, MatMulEpilogueCode? epilogue)
        => epilogue is not null && DiagnosticSwitches.SmallMatrixEpilogue && TensorOpsGemm && DiagnosticSwitches.TensorOpsGemmForm == 2
           && p.Macros["Y_STRIDE"] == p.N.ToString(CultureInfo.InvariantCulture) && DenseRowsOf(epilogue.Output, p.N)
           && (!_multiGemmOf.ContainsKey(p.Node) || _smallMatrixKvCopies.GetValueOrDefault(p.Node) is { RowSlot: not null });

    /// <summary>
    /// The unsplit <c>gemm_sg</c> (tensor-operation form 2) with <paramref name="epilogue"/> in its store (#1757): it undoes the row-ranged
    /// copy's row scales before the group, so no <c>f16_range_unscale</c> follows, and where every reader of the group's output is an
    /// f16 GEMM it also writes that output's f16 copy (<c>MM_EPI_F16</c>, as gemm_cm2's #1708 store; the readers' <c>to_f16_ranged</c>
    /// launch then does not run). Where attention reads the group's output (<see cref="SmallMatrixKvHalfCopy"/>, #1797) it writes the f16
    /// K / V rows instead (<c>Y_HALF</c>; 2 without their f32 rows once every reader takes the copy). Returns the bindings it serves.
    /// </summary>
    private Func<Bindings, bool> EmitSmallMatrixEpilogueGemm(MatMulPlan p, MatMulPlan halfPlan, TensorRef half, MatMulEpilogueCode epilogue, SmallMatrixTile tile)
    {
        bool narrow = SmallMatrixNarrowEpilogueTile(p);
        if (narrow)
        {
            tile = tile with { Columns = 32 };
        }

        var condition = _launchCondition;
        // Rows 9-16 of a K % 64 == 0 matmul run the two-tile matvec_mma (#907) and the group's own launch, not this store: the f16 copy is
        // written from the rows above (#1893).
        long firstRow = WideFewRowMmaRows(p) + 1;
        bool Unsplit(long rows) => rows >= firstRow && p.SplitRows(rows) == 1;
        Func<Bindings, bool> rows = b => Unsplit(p.RowCount(b));
        var kv = _smallMatrixKvCopies.GetValueOrDefault(p.Node);
        var storedHalf = !_opt.Has(Runtime.DeviceFeatures.SubgroupOps) || kv is not null ? null : EpilogueHalfCopy(epilogue.OutputValue, epilogue.Output, Unsplit);
        var flags = storedHalf is not null && _rangeScales.ContainsKey(storedHalf) ? RangeFlags(p.X.Shape[0] * p.RowsPerLead) : null;
        // #2427: the bf16 residual stream (#1483) through the residual store of #2318.
        var res16 = kv is null && storedHalf is null ? SmallMatrixResidualBf16(p, epilogue, Unsplit, firstRow) : default;
        CompiledKernel Kernel(int copyMode, int kvMode = 0, ResidualBf16Rows bf16 = default)
        {
            var macros = new Dictionary<string, string>(halfPlan.Macros) { ["GEMM_SPLITK"] = "1", ["GEMM_TM"] = "2", ["SG_TM2_K"] = SmallMatrixTm2Step(p.K).ToString(CultureInfo.InvariantCulture) };
            bf16.AddMacros(macros);
            if (narrow)
            {
                macros["SG_TM2_BN"] = "32";
            }

            foreach (var (name, value) in DiagnosticSwitches.SmallMatrixGemmExtraMacros)
            {
                macros[name] = value;
            }

            if (copyMode > 0)
            {
                macros["MM_EPI_F16"] = copyMode.ToString(CultureInfo.InvariantCulture);
                if (flags is not null)
                {
                    macros["MM_EPI_F16_RANGE"] = "1";
                }
            }

            return MatMulEpilogueKernel(epilogue, "gemm_sg", kvMode > 0 ? kv!.With(macros, kvMode) : macros);
        }

        List<KernelVariant> variants;
        if (kv is not null)
        {
            variants =
            [
                new KernelVariant(b => rows(b) && !kv.HalfOnly, Kernel(0, 1), b => SmallMatrixGrid(p, b, 1, tile)),
                new KernelVariant(b => rows(b) && kv.HalfOnly, Kernel(0, 2), b => SmallMatrixGrid(p, b, 1, tile)),
            ];
        }
        else if (storedHalf is not null)
        {
            // MM_EPI_F16 2 (no f32 rows below 2^15) from the row count on which every reader takes the copy.
            var copyOf = epilogue.OutputValue;
            long skipFrom = long.MaxValue;
            _deferredCopyChecks.Add(() => skipFrom = ReadersUseCopyFrom(copyOf, MatvecMaxRows + 1));
            variants =
            [
                new KernelVariant(b => rows(b) && p.RowCount(b) < skipFrom, Kernel(1), b => SmallMatrixGrid(p, b, 1, tile)),
                new KernelVariant(b => rows(b) && p.RowCount(b) >= skipFrom, Kernel(2), b => SmallMatrixGrid(p, b, 1, tile)),
            ];
        }
        else if (res16.In > 0 || res16.Out > 0)
        {
            // One kernel per row range between the planes' first rows (no runtime test): below them the f32 store.
            long[] bounds = [.. new[] { 0L, res16.In, res16.Out }.Distinct().Order()];
            variants = [];
            for (int i = 0; i < bounds.Length; i++)
            {
                long from = bounds[i], below = i + 1 < bounds.Length ? bounds[i + 1] : long.MaxValue;
                var range = new ResidualBf16Rows(res16.In > 0 && from >= res16.In ? 1 : 0, res16.Out > 0 && from >= res16.Out ? 1 : 0);
                variants.Add(new KernelVariant(b => rows(b) && p.RowCount(b) >= from && p.RowCount(b) < below, Kernel(0, bf16: range), b => SmallMatrixGrid(p, b, 1, tile)));
            }
        }
        else
        {
            variants = [new KernelVariant(rows, Kernel(0), b => SmallMatrixGrid(p, b, 1, tile))];
        }

        KernelArg[] copyArgs = kv is not null ? [Pointer(kv.Copy), .. KvRowArgs(kv)] : storedHalf is null ? [] : flags is null ? [Pointer(storedHalf)] : [Pointer(storedHalf), Pointer(flags)];
        TensorRef[] copyWrites = kv is not null ? [kv.Copy] : storedHalf is null ? [] : flags is null ? [storedHalf] : [storedHalf, flags];
        Emit(MatMulLabel(p) + epilogue.Label + (res16.Out > 0 ? " →bf16" : "") + (storedHalf is null ? "" : " f16 copy") + (kv is null ? "" : kv.RowSlot is null ? " →f16 k/v" : " →f16 cache"), [p.Node, .. epilogue.Group], variants,
            [Pointer(half), Pointer(p.W), Pointer(epilogue.Output), .. MatMulEpilogueArgs(epilogue), .. copyArgs, TokenArg(p.X, p.RowsPerLead)],
            [half, p.W, .. epilogue.Args], [epilogue.Output, .. copyWrites]);
        Func<Bindings, bool> served = b => (condition?.Invoke(b) ?? true) && rows(b);
        if (storedHalf is not null && flags is not null)
        {
            EmitRangeFixup(MatMulLabel(p) + epilogue.Label, [p.Node, .. epilogue.Group], epilogue.Output, storedHalf, flags, p.N,
                b => p.RowCount(b), TokenArg(p.X, p.RowsPerLead), served, fromHalf: true);
        }

        return served;
    }

    /// <summary>
    /// The bf16 residual stream (#1483) of the unsplit <c>gemm_sg</c> residual store of <paramref name="p"/> (#2318; <paramref name="epilogue"/>
    /// its residual Add, noted by <see cref="LowerMatMul"/> in <see cref="_smallResidualStores"/>) on Metal's tensor operations (#2427): the
    /// rows from which the store reads its residual rows as a bf16 plane (<see cref="ResidualBf16ReadRows"/>) and writes the sum as one
    /// (<see cref="ResidualBf16MinRows"/>; <c>RES16_IN</c> / <c>RES16_OUT</c> of matmul.slang), each 0 for f32. The sum's plane starts at
    /// the first row count from which every step runs the unsplit store whatever K is (<see cref="SmallMatrixUnsplitFrom"/>: the o and the
    /// down projection of a block then share it, so the stream stays one width where their sums share bytes); the split-K reduction and
    /// the norm's own add below it keep f32. Off (both 0) by default: <see cref="ResidualBf16Stream"/>.
    /// </summary>
    private ResidualBf16Rows SmallMatrixResidualBf16(MatMulPlan p, MatMulEpilogueCode epilogue, Func<long, bool> unsplit, long firstRow)
    {
        if (!_smallResidualStores.TryGetValue(p.Node, out var store) || epilogue.Args is not [var res] || epilogue.Kinds[0] != 2 || epilogue.Sources?[0] is not null
            || p.N % 4 != 0 || epilogue.Group is not [{ Op.Name: "Add" } add])
        {
            return default;
        }

        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        long storeMin = Math.Max(SmallMatrixUnsplitFrom(p.N, rowsMax), Math.Max(firstRow, store.Floor));
        for (long rows = storeMin; rows <= rowsMax; rows++)
        {
            if (!unsplit(rows))
            {
                return default;
            }
        }

        var y = epilogue.Output;
        // The plane this store would read: taken only when the widths of an overlapping sum then agree at every step (a store never reads
        // and writes overlapping planes of different widths: other threads' elements).
        bool overlap = Range(res).Overlaps(Range(y));
        long planeRows = _bf16Planes.TryGetValue(ResidualInput(add, p.Node), out var plane) && plane.Readers is { } readers && readers.Contains(add)
                         && plane.Ref.Buffer == res.Buffer && plane.Ref.ByteOffset == res.ByteOffset ? plane.MinRows : 0;
        if (planeRows > 0 && overlap && planeRows != storeMin)
        {
            throw new InvalidOperationException($"{add.Output.Name}: its residual is a bf16 plane from {planeRows} rows, the sum over the same bytes one from {storeMin}.");
        }

        long readRows = ResidualBf16ReadRows(add, p.Node, res);
        long outRows = ResidualBf16MinRows(p, store.Residual, y, res, readRows, storeMin, quantizedWeights: false, smallMatrix: true);
        if (readRows > 0 && overlap && outRows != readRows)
        {
            throw new InvalidOperationException($"{add.Output.Name}: its residual is a bf16 plane from {readRows} rows, but the sum over the same bytes cannot be one.");
        }

        return new ResidualBf16Rows(readRows, outRows);
    }

    /// <summary>
    /// The first row count from which every step up to <paramref name="rowsMax"/> rows fills the GPU with unsplit <c>gemm_sg</c> tiles of an
    /// [K → <paramref name="n"/>] product whatever its K (<see cref="ChooseSmallMatrixSplit"/>'s tile rule alone); beyond
    /// <paramref name="rowsMax"/> when no step does.
    /// </summary>
    private long SmallMatrixUnsplitFrom(long n, long rowsMax)
    {
        long from = rowsMax + 1;
        for (long rows = rowsMax; rows > MatvecMaxRows; rows--)
        {
            var tile = SmallMatrixTileFor(rows);
            if (Grid.Div(n, tile.Columns) * Grid.Div(rows, tile.Rows) < SimtWorkgroupTarget)
            {
                break;
            }

            from = rows;
        }

        return from;
    }

    /// <summary>The runtime scalars after the copy's pointer when the store writes a KV cache's rows (<see cref="KvHalfCopy.RowSlot"/>, #2426).</summary>
    private KernelArg[] KvRowArgs(KvHalfCopy kv) => kv.RowSlot is null ? [] : [new PointerArg(_runtime, 0)];

    /// <summary>
    /// A value projection's cache store (#2426): when the unsplit <c>gemm_sg</c> of <paramref name="p"/> on tensor operations can take a
    /// store epilogue (<see cref="SmallMatrixEpilogue"/>) and its output is read only by a plain <c>CacheWrite</c> into a single sequence's
    /// contiguous f16 cache (no sequence rows, pages or compression; through reshapes; the value rows of a transformer layer, whose
    /// keys go through the rope), the store and the split-K reduction write the cache's f16 rows themselves (<c>Y_HALF</c> 2 with
    /// <c>Y_HALF_RT</c>: the bits <c>cache_write</c> converts the f32 rows to, at the rows from the step's first position on) and the
    /// cache write's launch runs only at the other steps (the matvecs' few rows). Before, the GEMM wrote f32 rows that the launch copied:
    /// 0.09 ms per layer at 2,048 rows on Qwen3-1.7B (Apple M6). Returns the identity epilogue that selects the store form and the
    /// cache write; null where it does not apply. The f32 rows are skipped only once the cache write's lowering confirmed the rows it
    /// reads (<see cref="KvHalfCopy.HalfOnly"/>; until then both are written, the same bits twice). <c>SHARPLIGHT_SG_CACHE_STORE=0</c>
    /// disables it.
    /// </summary>
    private (MatMulEpilogueCode Identity, Node Write)? SmallMatrixCacheStore(MatMulPlan p)
    {
        var value = p.Node.Output;
        if (!DiagnosticSwitches.SmallMatrixCacheStore || !DiagnosticSwitches.SmallMatrixEpilogue || _launchCondition is not null
            || _opt.MatMulInputStatistics is not null || p.RowsPerLead != 1 || p.N % 8 != 0 || RootOf(value) != value || _segmentOutputs.Contains(value)
            || p.Y.Type != DataType.F32 || p.Y.Buffer != _arena || !DenseRowsOf(p.Y, p.N))
        {
            return null;
        }

        Node? write = null;
        foreach (var (node, input, _) in ReadersOfRoot(value))
        {
            if (node.Op.Category == OpCategory.View)
            {
                if (_segmentOutputs.Contains(node.Output))
                {
                    return null;
                }

                continue;
            }

            if (node.Op.Name != "CacheWrite" || input != 1 || write is not null)
            {
                return null;
            }

            write = node;
        }

        if (write is null || write.Inputs.Length > 2 || write.Attributes.Get("compression", 1L) != 1 || write.Inputs[0].Type != DataType.F16
            || _absorbedRope.ContainsKey(write.Inputs[1]) || _absorbedNorms.ContainsKey(write.Inputs[1]))
        {
            return null;
        }

        var state = Ref(write.Inputs[0]);
        long rowValues = state.Rank < 2 ? 0 : state.Shape.Skip(1).Aggregate(1L, (a, d) => a * d);
        const string Source = "#include \"math_ext.slang\"\nfloat mm_epi(float m0, float a0, float a1, float a2) {\n  return m0;\n}\n#include \"matmul.slang\"\n";
        var identity = new MatMulEpilogueCode(Source, [], [], p.Y, [], "", value);
        if (state.Type != DataType.F16 || !state.IsDense || rowValues != p.N)
        {
            return null;
        }

        var copy = new KvHalfCopy
        {
            Y = p.Y,
            Copy = state,
            Columns = p.N,
            Column0 = 0,
            KvColumn0 = 0,
            Expected = [(write, 1)],
            ExpectedQueries = [],
            RowSlot = Slot(write),
        };
        _smallMatrixKvCopies[p.Node] = copy;
        if (!SmallMatrixEpilogue(p, identity))
        {
            _smallMatrixKvCopies.Remove(p.Node);
            return null;
        }

        _cacheStores[write] = new CacheStore(copy);
        _deferredCopyChecks.Add(copy.Settle);
        return (identity, write);
    }

    /// <summary>The cache stores of <see cref="SmallMatrixCacheStore"/> by their cache write.</summary>
    private readonly Dictionary<Node, CacheStore> _cacheStores = [];

    /// <summary>
    /// A cache write whose rows the producing GEMM's store writes (<see cref="SmallMatrixCacheStore"/>): the store's rows and the steps
    /// at which a launch of the GEMM wrote them (set once its launches are emitted).
    /// </summary>
    private sealed class CacheStore(KvHalfCopy copy)
    {
        public KvHalfCopy Copy { get; } = copy;

        public Func<Bindings, bool> Served { get; set; } = _ => false;
    }

    /// <summary>
    /// Split-K <c>gemm_sg</c> reading <paramref name="activations"/> (the f16 copy of <see cref="EmitSmallMatrixMatMul"/>): partial sums
    /// into the split-K scratch, then <c>splitk_reduce</c> (or the fused reduction, <see cref="SmallMatrixSplitKFusedUsable"/>), which
    /// also undoes a row-ranged copy's row scales and, where <see cref="SmallMatrixEpilogue"/> holds (not with the fused reduction),
    /// applies <paramref name="epilogue"/> in its store. Returns the bindings whose reduction applied it, or null.
    /// </summary>
    private Func<Bindings, bool>? EmitSmallMatrixSplitKMatMul(MatMulPlan p, TensorRef activations, MatMulEpilogueCode? epilogue)
    {
        long n = p.N;
        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        long scratchBytes = 0;
        var splits = new HashSet<(int Split, SmallMatrixTile Tile)>();
        foreach (long probe in SmallMatrixProbeRows(rowsMax))
        {
            int split = p.SplitRows(probe);
            if (split > 1)
            {
                splits.Add((split, SmallMatrixTileFor(probe)));
                scratchBytes = Math.Max(scratchBytes, split * probe * n * 4);
            }
        }

        if (splits.Count == 0)
        {
            return null;
        }

        var partial = SplitScratch(scratchBytes);
        if (SmallMatrixSplitKFusedUsable)
        {
            // One launch: the last workgroup of each output tile reduces the slices (splitk.slang, same slice order as splitk_reduce).
            long tiles = splits.Max(v => Grid.Div(n, v.Tile.Columns) * Grid.Div(rowsMax, v.Tile.Rows));
            var arrivals = SplitArrivals(tiles);
            Emit($"{MatMulLabel(p)} split-k", [p.Node],
                [.. splits.OrderBy(v => v.Split).ThenBy(v => v.Tile.Rows).Select(v => new KernelVariant(
                    b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == v.Split && SmallMatrixTileFor(p.RowCount(b)) == v.Tile,
                    SmallMatrixKernel(p, v.Split, v.Tile, fused: true), b => SmallMatrixGrid(p, b, (uint)v.Split, v.Tile)))],
                [Pointer(activations), Pointer(p.W), Pointer(partial), Pointer(p.Y), Pointer(arrivals), TokenArg(p.X, p.RowsPerLead)],
                [activations, p.W], [partial, p.Y, arrivals]);
            return null;
        }

        Emit($"{MatMulLabel(p)} split-k", [p.Node],
            [.. splits.OrderBy(v => v.Split).ThenBy(v => v.Tile.Rows).Select(v => new KernelVariant(
                b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == v.Split && SmallMatrixTileFor(p.RowCount(b)) == v.Tile,
                SmallMatrixKernel(p, v.Split, v.Tile), b => SmallMatrixGrid(p, b, (uint)v.Split, v.Tile)))],
            [Pointer(activations), Pointer(p.W), Pointer(partial), TokenArg(p.X, p.RowsPerLead)],
            [activations, p.W], [partial]);

        // w: unused by the reduction, except that a row-ranged f16 copy (X_RS) goes there for its row scales; the lookup grid of an IQ
        // weight still leads the arguments (the kernel is built for the weight's format).
        bool ranged = p.Macros.ContainsKey("X_RS");
        KernelArg weightArg = Pointer(p.W);
        KernelArg[] reduceArgs = [Pointer(partial), ranged ? Pointer(activations) : weightArg, Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)];
        if (ranged && UsesGrid(p.W.Type))
        {
            reduceArgs = [WithGridArgument([weightArg])[0], .. reduceArgs];
        }

        var stored = SmallMatrixEpilogue(p, epilogue) ? epilogue : null;
        var y = stored?.Output ?? p.Y;
        // #1797: the reduction of the Q / K / V projection also writes attention's f16 K / V rows (Y_HALF 2: their f32 rows not).
        var kv = stored is null ? null : _smallMatrixKvCopies.GetValueOrDefault(p.Node);
        // #1837: or a tensor-operation RelativeAttention's f16 operand rows (k, v, positions; Y_HALF 2: their f32 rows not).
        var relative = kv is null ? SplitReduceRelativeOperand(p, stored?.OutputValue ?? p.Node.Output, y) : null;
        if (relative is { } served)
        {
            kv = served.Copy;
            var relativeCondition = _launchCondition;
            served.Operand.Served.Add(b => (relativeCondition?.Invoke(b) ?? true) && p.RowCount(b) > MatvecMaxRows && p.Split(b) > 1);
        }

        KernelArg[] kvArgs = kv is null ? [] : [Pointer(kv.Copy), .. KvRowArgs(kv)];
        reduceArgs = [.. reduceArgs[..^2], Pointer(y), .. MatMulEpilogueArgs(stored), .. kvArgs, reduceArgs[^1]];
        CompiledKernel Reduce(int split, int kvMode)
        {
            var macros = new Dictionary<string, string>(p.Macros) { ["SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
            if (kvMode > 0)
            {
                macros = kv!.With(macros, kvMode);
            }

            return stored is null ? Lib("matmul.slang", "splitk_reduce", macros) : MatMulEpilogueKernel(stored, "splitk_reduce", macros);
        }

        (int Mode, Func<Bindings, bool> When)[] modes = kv is null ? [(0, _ => true)] : relative is not null ? [(2, _ => true)]
            : [(1, _ => !kv.HalfOnly), (2, _ => kv.HalfOnly)];
        Emit($"matmul {p.Node.Output.Name} split-k reduce{stored?.Label}{(relative is not null ? " →f16 relattn" : kv is null ? "" : kv.RowSlot is null ? " →f16 k/v" : " →f16 cache")}", [p.Node, .. stored?.Group ?? []],
            [.. splits.Select(v => v.Split).Distinct().Order().SelectMany(split => modes.Select(m => new KernelVariant(
                b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == split && m.When(b), Reduce(split, m.Mode), b => new Grid(Grid.Div(p.RowCount(b) * n, 256)))))],
            reduceArgs, ranged ? [partial, activations, .. stored?.Args ?? []] : [partial, .. stored?.Args ?? []], kv is null ? [y] : [y, kv.Copy]);
        if (stored is null)
        {
            return null;
        }

        var condition = _launchCondition;
        return b => (condition?.Invoke(b) ?? true) && p.RowCount(b) > MatvecMaxRows && p.Split(b) > 1;
    }

    /// <summary>
    /// The dual <c>gemm_sg</c> of a matmul pair sharing x (gate / up of a gated FFN) on the tensor-operation form (<c>GEMM_TM</c> 2, #1310):
    /// one launch multiplies both weight matrices against the f16 copy of x and stores the fused elementwise group
    /// <paramref name="epilogueSource"/> defines as <c>epi2</c> (and, where a following f16 GEMM reads it, the f16 copy of the result),
    /// instead of two GEMMs writing f32 products, the elementwise launch reading them back and the f16 conversion of its output. Each
    /// product is accumulated exactly as in the separate unsplit launch (same tile, same K steps). Serves the rows above
    /// <paramref name="servesAbove"/> where the separate GEMMs would not split K; null when it does not apply. A row-ranged copy of x
    /// (<c>X_RS</c>) has its row scales undone on the products before the epilogue, as <c>f16_range_unscale</c> does after the separate GEMMs.
    /// </summary>
    private Func<long, bool>? EmitDualSmallMatrixGemm(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead,
        TensorRef weightA, TensorRef weightB, TensorRef y, long n, long k, string epilogueSource, Value output, long servesAbove)
    {
        long rowsMax = x.Shape[0] * rowsPerLead;
        if (!DiagnosticSwitches.DualSmallMatrixGemm || !TensorOpsGemm || DiagnosticSwitches.TensorOpsGemmForm != 2 || weightB.Type != weightA.Type
            || WeightFormat(weightA.Type) is not { } format || UsesGrid(weightA.Type) || !SmallMatrixGemmUsable(nodes[0], weightA.Type, k)
            || rowsMax <= Math.Max(servesAbove, MatvecMaxRows))
        {
            return null;
        }

        bool Serves(long rows) => rows > servesAbove && rows > MatvecMaxRows && ChooseSmallMatrixSplit(n, k, rows) == 1;
        var half = QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, MatvecMaxRows + 1, rowsMax, ActivationCode.F16);
        var macros = AlignMatMulLoads(Macros(("WFMT", format), ("K", k), ("N", n), ("X_STRIDE", k), ("Y_STRIDE", n),
            ("ROW_BYTES", weightA.Type.ByteSize(k) + "ull"), ("X_F16", 1), ("DUAL", 1), ("GEMM_TM", 2), ("GEMM_SPLITK", 1), ("KERNEL_GEMM_SG", 1),
            ("SG_TM2_K", SmallMatrixTm2Step(k))), weightA.Type);
        // A row-ranged copy of x: the store undoes each scaled row's scale before the epilogue.
        macros = WithRangeScales(macros, half);
        foreach (var (name, value) in DiagnosticSwitches.SmallMatrixGemmExtraMacros)
        {
            macros[name] = value;
        }

        var y16 = ProducerHalfCopy(output, y, Serves);
        var flags = y16 is not null && _rangeScales.ContainsKey(y16) ? RangeFlags(rowsMax) : null;
        if (flags is not null)
        {
            macros["DUAL_Y16_RANGE"] = "1";
        }

        CompiledKernel Kernel(int copyMode)
        {
            var modeMacros = copyMode == 0 ? macros : new Dictionary<string, string>(macros) { ["DUAL_Y16"] = copyMode.ToString(CultureInfo.InvariantCulture) };
            return _compiler.Compile("matmul_dual.slang", epilogueSource, "gemm_sg", _opt.Target, modeMacros, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        }

        var tile = DualSmallMatrixTile;
        Func<Bindings, long> rows = b => Rows(b, x) * rowsPerLead;
        Func<Bindings, Grid> grid = b => new Grid(Grid.Div(n, tile.Columns), Grid.Div(rows(b), tile.Rows));
        // #2318: DUAL_Y16 2 (no f32 rows below 2^15) from the row count on which every reader of the pair's output takes the f16 copy
        // (the down projection's gemm_sg), known once the segment is lowered: [2048→6144] x2 at 2,048 rows wrote 50 MB of f32 rows per
        // layer that nothing read (docs/benchmarks/2318.md).
        long skipFrom = long.MaxValue;
        if (y16 is not null && DiagnosticSwitches.DualSmallMatrixHalfOnly)
        {
            _deferredCopyChecks.Add(() => skipFrom = ReadersUseCopyFrom(output, MatvecMaxRows + 1));
        }

        List<KernelVariant> variants = y16 is null
            ? [new KernelVariant(b => Serves(rows(b)), Kernel(0), grid)]
            : [new KernelVariant(b => Serves(rows(b)) && rows(b) < skipFrom, Kernel(1), grid), new KernelVariant(b => Serves(rows(b)) && rows(b) >= skipFrom, Kernel(2), grid)];
        Emit($"{label} gemm_sg", nodes, variants,
            y16 is null ? [Pointer(half), Pointer(weightA), Pointer(weightB), Pointer(y), TokenArg(x, rowsPerLead)]
            : flags is null ? [Pointer(half), Pointer(weightA), Pointer(weightB), Pointer(y), Pointer(y16), TokenArg(x, rowsPerLead)]
            : [Pointer(half), Pointer(weightA), Pointer(weightB), Pointer(y), Pointer(y16), Pointer(flags), TokenArg(x, rowsPerLead)],
            [half, weightA, weightB], y16 is null ? [y] : flags is null ? [y, y16] : [y, y16, flags]);
        if (y16 is not null && flags is not null)
        {
            // Flagged rows from the f32 rows where the store wrote them all, else from the copy and the f32 values reaching 2^15.
            EmitRangeFixup(label, nodes, y, y16, flags, n, x, rowsPerLead, b => Serves(rows(b)) && rows(b) < skipFrom);
            EmitRangeFixup(label, nodes, y, y16, flags, n, rows, TokenArg(x, rowsPerLead), b => Serves(rows(b)) && rows(b) >= skipFrom, fromHalf: true);
        }

        return Serves;
    }

    /// <summary>
    /// True when the store-epilogue <c>gemm_sg</c> (<see cref="EmitSmallMatrixEpilogueGemm"/>) runs 128 x 32 tiles instead of 128 x 64
    /// (#1814): products of at most <see cref="SmallMatrixNarrowEpilogueMax"/> outputs and K, whose short K loops leave the store after
    /// the last step a large share of each tile and whose few column tiles leave the GPU short of tiles to overlap it with. Encoder o
    /// projections with bias + residual on the M6: ViT-B/16 [768→768] 149 → 144 µs at batch 8 (602 → 600 at 32), DINOv2-L [1024→1024]
    /// 297 → 288 at batch 8; the down projections [3072→768] / [4096→1024] lost 9-17 % on the narrow tile (docs/benchmarks/1814.md).
    /// <c>SG_TM2_BN</c> in <c>SHARPLIGHT_GEMM_SG_MACROS</c> fixes the tile.
    /// </summary>
    private static bool SmallMatrixNarrowEpilogueTile(MatMulPlan p)
        => p.N <= SmallMatrixNarrowEpilogueMax && p.K <= SmallMatrixNarrowEpilogueMax
           && !DiagnosticSwitches.SmallMatrixGemmExtraMacros.ContainsKey("SG_TM2_BN");

    /// <summary>Largest N and K of <see cref="SmallMatrixNarrowEpilogueTile"/>.</summary>
    private const long SmallMatrixNarrowEpilogueMax = 1024;

    /// <summary>The tile of the dual <c>gemm_sg</c>: 128 tokens x 32 rows of each weight matrix (<c>SG_TM2_BN</c>).</summary>
    private static readonly SmallMatrixTile DualSmallMatrixTile = new(128, 32);

    /// <summary>
    /// K step of <c>gemm_sg</c>'s tensor-operation form 2 (<c>SG_TM2_K</c>): 64 (each token row's 128 bytes of x per step; ffn_down
    /// [10240→2560] at 2,048 rows 11.2 → 10.0 ms on the M6) where K allows it, else 32.
    /// </summary>
    private static long SmallMatrixTm2Step(long k) => k % 64 == 0 ? 64 : 32;
}
