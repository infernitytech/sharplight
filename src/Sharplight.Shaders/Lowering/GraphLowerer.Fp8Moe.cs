using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Average items per expert up to which the expert-grouped FP8 decode GEMM serves the skinny batches by default (#2767).</summary>
    private const int Fp8MoeDecodeItemsPerExpert = 4;

    /// <summary>
    /// (token, slot) items up to which the expert-grouped form of <c>gemm_fp8_decode.cu</c> (<c>F8D_MOE</c>, #2767) serves the skinny batches
    /// (16-row routing tiles) of the expert product <paramref name="node"/> over block-scaled E4M3 expert stacks <paramref name="w"/> in the split
    /// row layout (<paramref name="n"/> outputs, of both matrices with <paramref name="dual"/>; K <paramref name="k"/>), or 0 where it does not
    /// apply: the hand-written FP8 GEMM's device and target, activations that may be E4M3 (as the dense FP8 GEMMs quantize them,
    /// <see cref="LowPrecisionActivationsAllowed(Sharplight.Models.WeightInfo)"/>), no batch-invariant GEMM forms, whole launch tiles
    /// (<see cref="Fp8MoeDecodeConfig"/>). Each routing tile streams its expert's weight rows once into the E4M3 MMAs, where <c>gemm_sk</c>
    /// decoded the codes to f16 over the gathered f16 rows: Qwen4-35B-A3B-FP8 on the RTX PRO 6000 (docs/benchmarks/2767.md). Its weights read at
    /// 1.3-1.55 TB/s in the harness (bench/s2767_moe), close to the 1.55-1.65 TB/s of a plain copy over the same experts.
    /// <c>SHARPLIGHT_FP8_MOE_DECODE=0</c> keeps <c>gemm_sk</c>, <c>SHARPLIGHT_FP8_MOE_DECODE_ITEMS=n</c> sets the items per expert.
    /// </summary>
    private long Fp8MoeDecodeItems(Node node, TensorRef w, long n, long k, bool dual)
    {
        if (!(DiagnosticSwitches.Fp8MoeDecode ?? true) || !NativeGemmFp8 || BatchInvariantGemmForms || w.Type != ShaderTypes.F8E4M3_B128R
            || !LowPrecisionActivationsAllowed(node.Inputs[1].Weight) || k % 128 != 0)
        {
            return 0;
        }

        var shape = Fp8MoeDecodeConfig(k, dual);
        return k % (128 * shape.Split) == 0 && n % Fp8MoeBlockRows(shape, dual) == 0
            ? (DiagnosticSwitches.Fp8MoeDecodeItemsPerExpert ?? Fp8MoeDecodeItemsPerExpert) * w.Shape[0]
            : 0;
    }

    /// <summary>
    /// The launch shape of the expert-grouped FP8 decode GEMM over rows of <paramref name="k"/> values (<paramref name="dual"/>: a gate / up pair):
    /// weight fragments per warp, warps splitting K, row tiles per block, K blocks in flight per warp and block tiles per block (a block walks
    /// that many of the routing tile's block tiles, so the routing words and the items' rows of x are read once for them). Each warp keeps a
    /// few K blocks: K split 4 ways from 16 blocks, 2 from 8. Short rows (Qwen4-35B-A3B's down projection, K = 512) keep K whole, all four
    /// blocks in flight, and walk 4 block tiles: the harness's best of 30 shapes at 16 / 64 rows (120 → 80 / 146 → 117 µs against one block
    /// tile per block, where the per-block reads of the routing words and x before the first weight load were not amortized); the gate / up
    /// pair (K = 2,048) loses with more block tiles at 16 rows (136 → 150 µs at 4).
    /// </summary>
    private static (int Fragments, int Split, int RowTiles, int Depth, int ColumnTiles) Fp8MoeDecodeConfig(long k, bool dual)
    {
        if (DiagnosticSwitches.Fp8MoeDecodeConfig is [var rf, var ks, var rt, var depth, var ct] && (!dual || rf % 2 == 0))
        {
            return (rf, ks, rt, depth, ct);
        }

        long blocks = k / 128;
        return blocks >= 16 && blocks % 4 == 0 ? (2, 4, 2, 1, 1)
            : blocks >= 8 && blocks % 2 == 0 ? (2, 2, 2, 2, 2)
            : (2, 1, 4, (int)Math.Min(4, Math.Max(1, blocks)), 4);
    }

    /// <summary>Weight rows (outputs, of both matrices with <paramref name="dual"/>) of a block tile of <paramref name="shape"/>.</summary>
    private static long Fp8MoeBlockRows((int Fragments, int Split, int RowTiles, int Depth, int ColumnTiles) shape, bool dual)
        => 16L * (dual ? shape.Fragments / 2 : shape.Fragments) * shape.RowTiles;

    /// <summary>
    /// Emits the expert-grouped FP8 decode GEMM (<see cref="Fp8MoeDecodeItems"/>) for the batches <paramref name="serves"/> accepts: the E4M3
    /// rows of x (per token, or per (token, slot) item when x is per slot) for the batches of <paramref name="matvecMaxItems"/> + 1 to
    /// <paramref name="maxItems"/> items, then one block per routing tile and group of block tiles over the routing in
    /// <paramref name="scratch"/>, storing <paramref name="epilogue"/> (the CUDA form of the group: <c>NM_EPI2</c> with
    /// <paramref name="w2"/>, <c>NM_EPI1</c>, or empty for the product) into item rows of <paramref name="y"/>. <paramref name="tables"/>: the
    /// epilogue's tables (the arguments after y). <paramref name="quantizeMaxItems"/>: the largest batch whose E4M3 rows are made (default
    /// <paramref name="maxItems"/>; the expert-grouped FP8 prompt GEMM's batches too when it reads the same rows, <see cref="Fp8MoeActivations"/>).
    /// </summary>
    private void EmitFp8MoeDecode(string label, Node[] nodes, Node node, TensorRef x, long xStride, long rowsPerLead, bool perSlot, TensorRef w, TensorRef? w2,
        TensorRef ids, TensorRef y, string epilogue, long n, long maxTiles, long matvecMaxItems, long maxItems, Func<Bindings, bool> serves,
        Func<Bindings, uint> tiles, TensorRef scratch, KernelArg scratchArg, TensorRef[] tables, long? quantizeMaxItems = null)
    {
        long k = w.Shape[2];
        long slots = ids.Shape[1];
        var quantized = Fp8MoeActivations(label, nodes, node, x, xStride, rowsPerLead, perSlot, slots, k, matvecMaxItems, quantizeMaxItems ?? maxItems);
        bool dual = w2 is not null;
        var shape = Fp8MoeDecodeConfig(k, dual);
        var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("DUAL", dual ? 1 : 0), ("F8D_MOE", 1), ("F8D_NT", MoeSkinnyTile / 8), ("F8D_RF", shape.Fragments),
            ("F8D_KS", shape.Split), ("F8D_RT", shape.RowTiles), ("F8D_DEPTH", shape.Depth), ("EXPERT_BYTES", WeightRepacker.DeviceRowsBytes(w.Type, k, w.Shape[1]) + "ull"),
            ("S", slots), ("MAXTILES", maxTiles), ("X_TOKEN", perSlot ? 0 : 1));
        var kernel = _compiler.CompileCuda("gemm_fp8_decode.cu", epilogue, "gemm_fp8_decode", 32 * shape.Split * shape.RowTiles, 0, _opt.Target, macros, _opt.Cache, null,
            _opt.Compile.CancellationToken);
        long blockTiles = n / Fp8MoeBlockRows(shape, dual);
        uint columns = (uint)Grid.Div(blockTiles, Math.Clamp(shape.ColumnTiles, 1, (int)blockTiles));
        KernelArg[] args = w2 is { } second
            ? [Pointer(quantized), Pointer(w), Pointer(second), scratchArg, Pointer(y), .. tables.Select(Pointer), TokenArg(ids)]
            : [Pointer(quantized), Pointer(w), scratchArg, Pointer(y), .. tables.Select(Pointer), TokenArg(ids)];
        TensorRef[] reads = w2 is { } r ? [quantized, w, r, scratch, .. tables] : [quantized, w, scratch, .. tables];
        Emit($"{label} fp8 decode", nodes, [new KernelVariant(serves, kernel, b => new Grid(columns, tiles(b)))], args, reads, [y]);
    }
    /// <summary>
    /// The E4M3 rows of x (<c>quantize_fp8</c>'s rows, per token or per (token, slot) item with <paramref name="perSlot"/>) that the expert-grouped
    /// FP8 GEMMs read for the batches of <paramref name="matvecMaxItems"/> + 1 to <paramref name="maxItems"/> items. The decode form and the prompt
    /// form of one product ask for the same range, so they share one conversion launch.
    /// </summary>
    private TensorRef Fp8MoeActivations(string label, Node[] nodes, Node node, TensorRef x, long xStride, long rowsPerLead, bool perSlot, long slots, long k,
        long matvecMaxItems, long maxItems)
    {
        long rowsMax = x.Shape[0] * rowsPerLead;
        long minRows = Math.Min(rowsMax, perSlot ? matvecMaxItems + 1 : matvecMaxItems / slots + 1);
        long maxRows = Math.Min(rowsMax, perSlot ? maxItems : (maxItems + slots - 1) / slots);
        return QuantizedActivations(label, nodes, node.Inputs[0], x, xStride, rowsPerLead, k, minRows, maxRows, ActivationCode.Fp8);
    }

    /// <summary>
    /// True when the expert-grouped form of <c>gemm_fp8_native.cu</c> (<c>F8N_MOE</c>, #2772) can serve the gemm_cm2 batches (32-, 64- and 128-row
    /// routing tiles) of the expert product <paramref name="node"/> over block-scaled E4M3 expert stacks <paramref name="w"/> in the split row layout
    /// (<paramref name="n"/> outputs, of both matrices with <paramref name="dual"/>; K <paramref name="k"/>): the hand-written FP8 GEMM's device and
    /// target, activations that may be E4M3 (<see cref="LowPrecisionActivationsAllowed(Sharplight.Models.WeightInfo)"/>), no batch-invariant
    /// GEMM forms, K a multiple of 512 (16-byte aligned rows of K + K / 32 bytes), whole column tiles and the 128-row tile's three stages in
    /// the shared memory. Its tiles run the E4M3 MMAs of the dense FP8 GEMM on the experts' codes as they are stored, where gemm_cm2 decoded
    /// them to f16 over the gathered f16 rows: Qwen4-35B-A3B-FP8 on the RTX PRO 6000 (docs/benchmarks/2772.md).
    /// <c>SHARPLIGHT_FP8_MOE_PROMPT=0</c> keeps gemm_cm2.
    /// </summary>
    private bool Fp8MoePromptApplies(Node node, TensorRef w, long n, long k, bool dual)
        => (DiagnosticSwitches.Fp8MoePrompt ?? true) && NativeGemmFp8 && !BatchInvariantGemmForms && w.Type == ShaderTypes.F8E4M3_B128R
           && LowPrecisionActivationsAllowed(node.Inputs[1].Weight) && k % 512 == 0 && n % (dual ? Fp8MoePromptColumns / 2 : Fp8MoePromptColumns) == 0
           && _opt.MaxSharedMemory >= Fp8MoePromptSharedBytes(128);

    /// <summary>Weight rows per block of the expert-grouped FP8 prompt GEMM (<c>F8N_BN</c>; a dual block's outputs are half of them).</summary>
    private const int Fp8MoePromptColumns = 128;

    /// <summary>Stages of the expert-grouped FP8 prompt GEMM for routing tiles of <paramref name="tileRows"/> rows (as <c>gemm_fp8_native.cu</c>'s default).</summary>
    private static int Fp8MoePromptStages(int tileRows) => tileRows <= 64 ? 4 : 3;

    /// <summary>Dynamic shared memory of the expert-grouped FP8 prompt GEMM for routing tiles of <paramref name="tileRows"/> rows.</summary>
    private static int Fp8MoePromptSharedBytes(int tileRows)
        => Fp8MoePromptStages(tileRows) * ((tileRows + Fp8MoePromptColumns) * 128 + (tileRows + Fp8MoePromptColumns) * 4);

    /// <summary>
    /// Emits the expert-grouped FP8 prompt GEMM (<see cref="Fp8MoePromptApplies"/>) for the batches <paramref name="serves"/> accepts, one launch per
    /// routing tile height in <paramref name="tileHeights"/> (the routing's <paramref name="tile"/>): one block per routing tile and column tile
    /// over the E4M3 rows <paramref name="quantized"/> (<see cref="Fp8MoeActivations"/>; per token unless <paramref name="perSlot"/>), storing
    /// <paramref name="epilogue"/> (the CUDA form of the group: <c>NM_EPI2</c> with <paramref name="w2"/>, <c>NM_EPI1</c>, or empty for the product)
    /// into item rows of <paramref name="y"/>. <paramref name="tables"/>: the epilogue's tables (the arguments after y).
    /// </summary>
    private void EmitFp8MoePrompt(string label, Node[] nodes, TensorRef quantized, bool perSlot, TensorRef w, TensorRef? w2, TensorRef ids, TensorRef y,
        string epilogue, long n, long maxTiles, IEnumerable<int> tileHeights, Func<Bindings, bool> serves, Func<Bindings, int> tile, Func<Bindings, uint> tiles,
        TensorRef scratch, KernelArg scratchArg, TensorRef[] tables)
    {
        long k = w.Shape[2];
        bool dual = w2 is not null;
        long outputs = dual ? Fp8MoePromptColumns / 2 : Fp8MoePromptColumns;
        KernelArg[] args = w2 is { } second
            ? [Pointer(quantized), Pointer(w), Pointer(second), scratchArg, Pointer(y), .. tables.Select(Pointer), TokenArg(ids)]
            : [Pointer(quantized), Pointer(w), scratchArg, Pointer(y), .. tables.Select(Pointer), TokenArg(ids)];
        TensorRef[] reads = w2 is { } r ? [quantized, w, r, scratch, .. tables] : [quantized, w, scratch, .. tables];
        var variants = new List<KernelVariant>();
        foreach (int height in tileHeights)
        {
            var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("DUAL", dual ? 1 : 0), ("F8N_MOE", 1), ("F8N_BM", height), ("F8N_BN", Fp8MoePromptColumns),
                ("F8N_STAGES", Fp8MoePromptStages(height)), ("F8N_FSKIP", DiagnosticSwitches.Fp8MoePromptFragmentSkip ? 1 : 0),
                ("EXPERT_BYTES", WeightRepacker.DeviceRowsBytes(w.Type, k, w.Shape[1]) + "ull"), ("S", ids.Shape[1]), ("MAXTILES", maxTiles),
                ("X_TOKEN", perSlot ? 0 : 1));
            var kernel = _compiler.CompileCuda("gemm_fp8_native.cu", epilogue, "gemm_fp8_native", 256, Fp8MoePromptSharedBytes(height), _opt.Target, macros, _opt.Cache,
                null, _opt.Compile.CancellationToken);
            int t = height;
            variants.Add(new KernelVariant(b => serves(b) && tile(b) == t, kernel, b => new Grid((uint)(n / outputs), tiles(b))));
        }

        Emit($"{label} fp8", nodes, [.. variants], args, reads, [y]);
    }
}
