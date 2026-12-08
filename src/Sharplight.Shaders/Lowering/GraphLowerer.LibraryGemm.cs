using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Fewest rows a matmul runs on the library path with (<c>SHARPLIGHT_LIBRARY_GEMM_MIN_ROWS</c> overrides it): on the provider's
    /// hand-written f16 GEMM (<see cref="NativeGemmF16"/>) from <see cref="NativeGemmMinRows"/>, the rows past its decode form's 64-row
    /// tile; on the vendor library from 256, below which the generated GEMMs' small-batch tiles and K splits are as fast as the library.
    /// The hand-written GEMM's 64- and 128-row token tiles beat gemm_cm2's K splits at 65-255 rows (RTX PRO 4500, Llama-3.1-8B bf16,
    /// GPU ms: steps of 16 decode + 160 / 224 prompt rows 36.8 → 26.4 / 39.1 → 31.8; benchmarks.md §114).
    /// </summary>
    private long LibraryGemmMinRows => DiagnosticSwitches.LibraryGemmMinRows ?? (NativeGemmF16 ? NativeGemmMinRows : 256);

    /// <summary>
    /// Fewest rows a matmul with a bias row runs on the hand-written f16 GEMM with the bias in its store (<see cref="UseNativeBiasGemm"/>):
    /// below, gemm_cm2 splits K and adds the bias in its reduction, which was faster for gpt-oss-20b's projections at 256 and 512 rows
    /// (mixed serving steps of 64 + 192 / 64 + 448 rows: 28.49 / 43.96 against 29.95 / 44.35 ms) and slower from 1024 rows (64 + 960
    /// rows 74.57 against 73.73 ms; a 2048-row prefill 15,543 → 15,834 tok/s).
    /// </summary>
    private long NativeBiasGemmMinRows => Math.Max(LibraryGemmMinRows, 1024);

    /// <summary>
    /// Fewest outputs a matmul runs on the library path with: narrower products (an MoE router's 32 or 128 expert logits) give the
    /// hand-written GEMM's 128-row token tiles one column tile, a grid of rows / 128 blocks (16 at 2,048 rows on 82 SMs), where the
    /// generated GEMM splits K. RTX PRO 4500, gpt-oss-20b's router [2880 → 32] at 2,048 rows: 39.6 µs native, 16.9 + 3.9 µs on
    /// gemm_cm2 with split-K and its reduction (which adds the bias).
    /// </summary>
    private const long LibraryGemmMinColumns = 256;

    /// <summary>
    /// True when the f16 products of <see cref="UseLibraryGemm"/> have a GEMM to run on: the hand-written one of the provider
    /// (<see cref="NativeGemmF16"/>) or the vendor library (<see cref="DeviceFeatures.LibraryGemm"/>).
    /// </summary>
    private bool LibraryGemmAvailable => NativeGemmF16 || _opt.Has(DeviceFeatures.LibraryGemm);

    /// <summary>
    /// True when matmul <paramref name="p"/> runs on the vendor GEMM library (<see cref="DeviceFeatures.LibraryGemm"/>) for batches of
    /// <see cref="LibraryGemmMinRows"/> rows and more: f16 weights (bf16 weights are stored as f16 for it, see
    /// <see cref="LibraryHalfWeight"/>) in their plain [N, K] layout, one activation row per output row, no epilogue to fuse, and
    /// batches that large are possible.
    /// Matmuls marked <see cref="StandardOps.F32ActivationsAttribute"/> take it too (by intent, #420): their planned GEMM is the split-f16
    /// one on whole weights (<see cref="MatMulPlan.SplitActivationsOnly"/>, rows below the library's) or, for grids too small for it, the f32
    /// SIMT GEMM (not <see cref="MatMulPlan.SplitHalf"/> at all), but from
    /// <see cref="LibraryGemmMinRows"/> rows they read the f16 copy of x like unmarked ones. The copy is row-ranged, so values beyond f16's
    /// range (the mark's reason: Z-Image's down projections see 10⁵) stay finite; only the activations' mantissa is f16's. Gating them off
    /// cost Z-Image-Turbo F16 a third more time per pass on CUDA for no visible accuracy (benchmarks §222); a model that needs f32-accurate
    /// values asks for <see cref="MatrixPrecision.Full"/> (GigaAM, #455). Under
    /// <see cref="MatrixPrecision.Full"/> <see cref="LibraryGemmUsable"/> refuses 16-bit weights.
    /// </summary>
    private bool UseLibraryGemm(MatMulPlan p, bool epilogue)
        => !epilogue && (!p.SplitHalf || p.SplitActivationsOnly) && LibraryGemmUsable(p.W.Type, p.N, p.K, p.RowsPerLead, p.X.Shape[0]);

    /// <summary>
    /// True when matmul <paramref name="p"/> with the epilogue <paramref name="epilogue"/> runs on the hand-written f16 GEMM with the
    /// epilogue in its store from <see cref="NativeBiasGemmMinRows"/> rows: the epilogue adds a constant f32 bias row of the output's width
    /// (the q / k / v / o biases of gpt-oss or Qwen2; a weight, or an ONNX model's inline constant, #1691), and the matmul suits the library path. <c>SHARPLIGHT_NATIVE_GEMM_BIAS=0</c> keeps
    /// such matmuls on the generated GEMMs. Marked matmuls (<see cref="StandardOps.F32ActivationsAttribute"/>) as in <see cref="UseLibraryGemm"/>.
    /// </summary>
    private bool UseNativeBiasGemm(MatMulPlan p, MatMulEpilogue? epilogue)
        => epilogue is { Group: [{ Op.Name: "Add" } add] } && add.Output == epilogue.Output && DiagnosticSwitches.NativeGemmBias && NativeGemmF16
           && (!p.SplitHalf || p.SplitActivationsOnly) && LibraryGemmUsable(p.W.Type, p.N, p.K, p.RowsPerLead, p.X.Shape[0]) && p.X.Shape[0] * p.RowsPerLead >= NativeBiasGemmMinRows
           && add.Inputs[add.Inputs[0] == p.Node.Output ? 1 : 0] is { Kind: ValueKind.Weight or ValueKind.Constant, Shape.Rank: 1 } row && row.Type == DataType.F32
           && row.Shape[0].Equals(p.Node.Inputs[1].Shape[0]) && (add.Inputs[0] == p.Node.Output || add.Inputs[1] == p.Node.Output);

    /// <summary>
    /// True when a matmul of <paramref name="type"/> weights [<paramref name="n"/>, <paramref name="k"/>] with up to
    /// <paramref name="maxRows"/> activation rows can run on the vendor GEMM library (see <see cref="UseLibraryGemm"/>).
    /// </summary>
    private bool LibraryGemmUsable(DataType type, long n, long k, long rowsPerLead, long maxRows)
        => LibraryGemmAvailable && _opt.Has(DeviceFeatures.MatrixF16) && type == DataType.F16 && !FullPrecisionWeights(type) && rowsPerLead == 1 && n >= LibraryGemmMinColumns
           && k % 8 == 0 && n % 8 == 0 && (!NativeGemmF16 || k % 64 == 0) && maxRows >= LibraryGemmMinRows && DiagnosticSwitches.Gemm2 && DiagnosticSwitches.GemmHalfActivations;

    /// <summary>
    /// True when bf16 weight <paramref name="weight"/> is stored as f16 for the library GEMM: the device has it, every consumer in the
    /// segment reads the weight as the [N, K] matrix of a MatMul, and the shape suits the library. The library takes both operands in
    /// one type, and the activations are the generated GEMMs' f16 copies (row-ranged where values may exceed f16), so its products
    /// have the precision of the generated tensor-core GEMMs, which convert bf16 weights to f16 on load the same way.
    /// </summary>
    private bool LibraryHalfWeight(Value weight)
    {
        if (!LibraryGemmAvailable || weight.Type != DataType.BF16 || FullPrecisionWeights(weight.Type) || weight.Shape.Rank != 2 || weight.Shape.Dims.Any(d => d.IsSymbolic)
            || weight.Shape[0].Fixed % 8 != 0 || weight.Shape[1].Fixed % 8 != 0)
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

    /// <summary>The f16 activations of the library path: the shared copy <paramref name="half"/>, else a copy from <see cref="LibraryGemmMinRows"/> rows.</summary>
    private TensorRef LibraryActivations(MatMulPlan p, TensorRef? half)
        => half ?? QuantizedActivations(MatMulLabel(p), [p.Node], p.Node.Inputs[0], p.X, p.XStride, 1, p.K, LibraryGemmMinRows, p.X.Shape[0], ActivationCode.F16);

    /// <summary>
    /// The library GEMM of <paramref name="p"/> for <see cref="LibraryGemmMinRows"/> rows and more, on the f16 copy of x the
    /// generated GEMMs read (<paramref name="half"/>, else converted here), with the row-range fix-up of that copy.
    /// </summary>
    private void EmitLibraryGemm(MatMulPlan p, TensorRef? half, MatMulEpilogue? bias = null, MatMulEpilogue? residual = null)
    {
        string label = MatMulLabel(p);
        var x = LibraryActivations(p, half);
        if (residual is not null)
        {
            // #1149: the hand-written GEMM adds the residual rows in its store (after undoing the rows' range scales) and writes the Add's output.
            var add = residual.Group[0];
            var res = Ref(ResidualInput(add, p.Node));
            var y = Produce(residual.Output);
            long? residualScales = _rangeScales.TryGetValue(x, out long rrs) ? rrs : null;
            // #1483 / #1944: the bf16 residual stream (default for FP8 stores; f16 / bf16 weights only under Fast / Reduced) — the residual read and the sum stored as bf16 planes from their rows on.
            long readRows = ResidualBf16ReadRows(add, p.Node, res);
            var res16 = new ResidualBf16Rows(readRows, ResidualBf16MinRows(p, residual, y, res, readRows, LibraryGemmMinRows, quantizedWeights: false));
            EmitNativeF16($"{label} native +residual", [p.Node, add],
                sk => NativeF16Variants(p.N, p.K, p.X.Shape[0], null, b => p.RowCount(b), LibraryGemmMinRows, rangeScales: residualScales, streamK: sk, residual: true,
                    res16: res16),
                [Pointer(x), Pointer(p.W), Pointer(y), Pointer(res), TokenArg(p.X)],
                [x, p.W, res], [y]);
            return;
        }

        if (bias is not null)
        {
            // The hand-written GEMM adds the bias row in its store (and undoes the rows' range scales first).
            var add = bias.Group[0];
            var row = Ref(add.Inputs[add.Inputs[0] == p.Node.Output ? 1 : 0]);
            var y = Produce(bias.Output);
            long? rangeScales = _rangeScales.TryGetValue(x, out long xrs) ? xrs : null;
            // #1558: the bias epilogue stores bf16 too (H_BIAS + Y16_MIN) where the Add's readers take it (an attention layer's q / k / v).
            long biasY16Min = p.N % 4 == 0 ? GemmOutputBf16MinRows(p, NativeBiasGemmMinRows, bias, y) : 0;
            var notMulti = NoteMultiGemmTallPart(p.Node, new MultiGemmTallPart(x, p.W, y, row, rangeScales, p.RowCount, NativeBiasGemmMinRows, p.X.Shape[0],
                TallCondition(NativeBiasGemmMinRows, p.RowCount), TokenArg(p.X), Y16Min: biasY16Min));
            EmitNativeF16($"{label} native fused[Add]", [p.Node, add],
                sk => Unless(NativeF16Variants(p.N, p.K, p.X.Shape[0], null, b => p.RowCount(b), NativeBiasGemmMinRows, bias: true, rangeScales: rangeScales,
                    streamK: sk, y16Min: biasY16Min > 0 ? [biasY16Min] : null), notMulti),
                [Pointer(x), Pointer(p.W), Pointer(y), Pointer(row), TokenArg(p.X)],
                [x, p.W, row], [y]);
            return;
        }

        // The provider's hand-written f16 GEMM where it has one, else the vendor library (same operands and output).
        // A member of a q / k / v group leaves the rows its multi-output form serves to it (the hand-written GEMM only).
        Func<Bindings, bool> notMultiTall = _ => true;
        // #1301 / #1558: the hand-written GEMM's prompt tiles (every form: tile by tile, stream-K, tensor copies, the multi-output form) store
        // the output as bf16 where its readers take it (the gated norm's z gate, under Reduced a causal conv's input or an attention layer's
        // q / k / v; the library cannot, and it is not used next to the hand-written GEMM).
        long y16Min = NativeGemmF16 && p.N % 4 == 0 ? GemmOutputBf16MinRows(p, LibraryGemmMinRows) : 0;
        if (NativeGemmF16 && p.Y.IsDense && p.Macros.GetValueOrDefault("Y_STRIDE") == p.N.ToString(CultureInfo.InvariantCulture))
        {
            long? xrs = _rangeScales.TryGetValue(x, out long rs) ? rs : null;
            notMultiTall = NoteMultiGemmTallPart(p.Node, new MultiGemmTallPart(x, p.W, p.Y, null, xrs, p.RowCount, LibraryGemmMinRows, p.X.Shape[0],
                TallCondition(LibraryGemmMinRows, p.RowCount), TokenArg(p.X), Y16Min: y16Min));
        }

        // The hand-written GEMM undoes the rows' range scales in its store (H_XRS); the library's products are unscaled below.
        long? ranges = _rangeScales.TryGetValue(x, out long xScales) ? xScales : null;
        KernelArg[] args = [Pointer(x), Pointer(p.W), Pointer(p.Y), TokenArg(p.X)];
        if (NativeGemmF16 && CodebookTileOf(p.W) is { } tile)
        {
            // #1321: a codebook product's decoded panel: up to the tile decode's rows the GEMM decodes the codes in its weight tile loads
            // (codebook and scales after y), above it reads the panel.
            long most = tile.MaxRows;
            EmitNativeF16Rows(label + " native tile-decode", [p.Node],
                sk => Unless(NativeF16Variants(p.N, p.K, p.X.Shape[0], null, b => p.RowCount(b), LibraryGemmMinRows, rangeScales: ranges, extra: tile.Macros,
                    streamK: sk, y16Min: y16Min > 0 ? [y16Min] : null, servedRows: r => r <= most), notMultiTall),
                [Pointer(x), Pointer(tile.Codes), Pointer(p.Y), Pointer(tile.Books), Pointer(tile.Scales), TokenArg(p.X)],
                [x, tile.Codes, tile.Books, tile.Scales], [p.Y]);
            MarkCodebookTileRows(tile, LibraryGemmMinRows);
            EmitNativeF16Rows(label + " native", [p.Node],
                sk => Unless(NativeF16Variants(p.N, p.K, p.X.Shape[0], null, b => p.RowCount(b), LibraryGemmMinRows, rangeScales: ranges, streamK: sk,
                    y16Min: y16Min > 0 ? [y16Min] : null, servedRows: r => r > most), notMultiTall),
                args, [x, p.W], [p.Y]);
        }
        else if (NativeGemmF16)
        {
            EmitNativeF16(label + " native", [p.Node],
                sk => Unless(NativeF16Variants(p.N, p.K, p.X.Shape[0], null, b => p.RowCount(b), LibraryGemmMinRows, rangeScales: ranges, streamK: sk,
                    y16Min: y16Min > 0 ? [y16Min] : null), notMultiTall),
                args, [x, p.W], [p.Y]);
        }
        else
        {
            Emit(label + " library", [p.Node], [new KernelVariant(b => p.RowCount(b) >= LibraryGemmMinRows, LibraryKernel.Gemm(_opt.Target, "f16", p.N, p.K), _ => new Grid(1))],
                args, [x, p.W], [p.Y]);
        }

        if (!NativeGemmF16 && ranges is { } scales)
        {
            // Rows of a row-ranged copy that were scaled leave scaled outputs.
            Emit($"{label} f16 range", [p.Node],
                [new KernelVariant(b => p.RowCount(b) >= LibraryGemmMinRows,
                    Lib("data.slang", "f16_range_unscale", Macros(("N", p.N), ("Y_STRIDE", p.Macros["Y_STRIDE"]), ("X_RS", scales + "ull"))),
                    b => new Grid(Grid.Div(p.RowCount(b), 64)))],
                [Pointer(x), Pointer(p.Y), TokenArg(p.X)],
                [x, p.Y], [p.Y]);
        }
    }
}
