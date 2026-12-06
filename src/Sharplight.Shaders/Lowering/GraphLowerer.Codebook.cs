using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// Additive codebook (AQLM) products (#186): codebook.slang decodes the weights from the codes as it multiplies.
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Where each codebook product's decoded panel lives when the panels take turns in two slots (<see cref="PlanCodebookPanelSlots"/>):
    /// the slot and the byte offset in it.
    /// </summary>
    private readonly Dictionary<Node, (int Slot, long Offset)> _panelPlaces = [];

    /// <summary>
    /// Slots the decoded panels take turns in. TinyLlama AQLM 512-row prompt on an RTX 4090, ms per pass: one panel per use 11.13, 2 slots
    /// 10.89, 3 10.79, 4 11.07, 6 10.70 (best of two runs each); every slot holds its largest use for the whole segment.
    /// </summary>
    private const int PanelSlots = 2;

    /// <summary>Bytes of each of the two panel slots (the largest set of panels that is in it at once).</summary>
    private readonly long[] _panelSlotBytes = new long[PanelSlots];

    /// <summary>Arena offset of each panel slot, allocated at its first panel and kept for the segment.</summary>
    private readonly long?[] _panelSlotOffsets = new long?[PanelSlots];

    /// <summary>
    /// The codebook operands of each decoded panel (by its place) whose weights the hand-written f16 GEMM decodes in its tile loads
    /// (<see cref="CodebookTileOf"/>, #1321).
    /// </summary>
    private readonly Dictionary<(BufferDecl Buffer, long Offset), CodebookTileSource> _codebookTiles = [];

    /// <summary>Most activation rows per <c>codebook_matmul</c> workgroup column (<see cref="CodebookTile"/>).</summary>
    private const int CodebookTileRows = 8;

    /// <summary>Subgroups (one output row each) per <c>codebook_matmul</c> workgroup.</summary>
    private const int CodebookWarps = 4;

    /// <summary>First row count of the decoded panel (<see cref="CodebookPanelRows(long, long)"/>).</summary>
    private const long CodebookPanelMinRows = 9;

    /// <summary>Codes groups (output row x input group) per <c>codebook_decode</c> workgroup.</summary>
    private const int CodebookDecodeItems = 1024;

    /// <summary>Workgroups per line of the <c>codebook_decode</c> grid (both dimensions stay below 65536).</summary>
    private const int CodebookDecodeLine = 32768;

    /// <summary>Codebook product: f32 [T, K] activations, int codes, f16 / bf16 codebooks, float scales, all fixed but T.</summary>
    private static OpSupport SupportsCodebookMatMul(Node node)
    {
        var ins = node.Inputs;
        if (ins[0].Type != DataType.F32 || ins[0].Shape.Rank != 2 || ins[0].Shape[1].IsSymbolic)
        {
            return OpSupport.No("CodebookMatMul needs f32 [T, K] activations");
        }

        if (ins.Skip(1).Any(v => v.Kind is not (ValueKind.Weight or ValueKind.Constant)))
        {
            return OpSupport.No("CodebookMatMul needs static codes, codebooks and scales");
        }

        return ins[1].Type is { Kind: DataTypeKind.Int, BlockBytes: 1 or 2 or 4 } && (ins[2].Type == DataType.F16 || ins[2].Type == DataType.BF16)
            && (ins[3].Type == DataType.F16 || ins[3].Type == DataType.BF16 || ins[3].Type == DataType.F32)
            ? OpSupport.Yes : OpSupport.No($"CodebookMatMul codes {ins[1].Type}, codebooks {ins[2].Type}, scales {ins[3].Type}");
    }

    /// <summary>
    /// Activation rows per workgroup column of a product of <paramref name="rows"/> rows: the fewest columns, their tiles as small as they
    /// can be (9 rows: two columns of 5), because the kernel multiplies the rows past the last one too (#518).
    /// </summary>
    private static long CodebookTile(long rows)
    {
        long columns = Math.Max(1, Grid.Div(rows, CodebookTileRows));
        return Math.Max(1, (rows + columns - 1) / columns);
    }

    private void LowerCodebookMatMul(Node n)
    {
        var x = LowerCodebookKernels(n);
        if (CodebookPanelRows(x, x.Shape[1]) is { } minRows)
        {
            var panel = DecodeCodebookPanel(n, minRows);
            EmitCodebookPanelGemm(n, x, panel, minRows);
        }
    }

    /// <summary>
    /// The row-exact codebook kernels of <paramref name="n"/> (one tile of 1-8 rows per workgroup column), for the batches below the
    /// decoded panel's first row count (<see cref="CodebookPanelRows(long, long)"/>); returns x as they read it (f32, dense).
    /// </summary>
    private TensorRef LowerCodebookKernels(Node n)
    {
        var x = EnsureDense(AsF32(Ref(n.Inputs[0]), "codebook"), "codebook");
        var codes = Ref(n.Inputs[1]);
        var books = Ref(n.Inputs[2]);
        var scales = Ref(n.Inputs[3]);
        var y = Produce(n.Output);
        long count = books.Shape[0];
        long size = books.Shape[1];
        long outGroup = books.Shape[2];
        long inGroup = books.Shape[3];
        long rows = codes.Shape[0] * outGroup;
        long k = codes.Shape[1] * inGroup;
        bool vector = inGroup == 8 && books.ByteOffset % 16 == 0;
        bool activationVector = inGroup % 4 == 0 && k % 4 == 0 && x.ByteOffset % 16 == 0;
        int scaleType = scales.Type == DataType.F32 ? 0 : scales.Type == DataType.F16 ? 1 : 2;
        CompiledKernel Kernel(int tileRows) => Lib("codebook.slang", "codebook_matmul", Macros(("CB_N", rows), ("CB_K", k), ("CB_C", count), ("CB_S", size),
            ("CB_OG", outGroup), ("CB_IG", inGroup), ("CB_CODE_BYTES", codes.Type.BlockBytes), ("CB_BF16", books.Type == DataType.BF16), ("CB_SCALE", scaleType),
            ("CB_TT", tileRows), ("CB_WARPS", CodebookWarps), ("CB_VEC", vector), ("CB_XVEC", activationVector)));
        var outer = _launchCondition;
        var tx = x;
        long? panelRows = CodebookPanelRows(x, k);
        if (panelRows is { } first)
        {
            _launchCondition = b => (outer?.Invoke(b) ?? true) && Rows(b, tx) < first;
        }

        KernelVariant Variant(int tileRows) => new(b => CodebookTile(Rows(b, tx)) == tileRows, Kernel(tileRows),
            b => new Grid(Grid.Div(rows, CodebookWarps), Grid.Div(Rows(b, tx), tileRows)));
        Emit($"codebook-matmul {n.Output.Name}", [n], [.. Enumerable.Range(1, CodebookTileRows).Select(Variant)],
            [Pointer(codes), Pointer(books), Pointer(scales), Pointer(x), Pointer(y), TokenArg(x)],
            [codes, books, scales, x], [y]);
        _launchCondition = outer;
        return x;
    }

    /// <summary>
    /// Fewest activation rows from which a codebook product decodes its weight once into an f16 panel and multiplies that with the dense
    /// GEMMs (#519, benchmarks §243.5); null when its batches stay below or the GEMMs' f16 weight loads do not fit K.
    /// <c>SHARPLIGHT_CODEBOOK_PANEL_MIN_ROWS=n</c> sets the first row count (0: never).
    /// </summary>
    private long? CodebookPanelRows(TensorRef x, long k)
        => CodebookPanelRows(x.Shape[0], k);

    /// <inheritdoc cref="CodebookPanelRows(TensorRef, long)"/>
    private long? CodebookPanelRows(long maxRows, long k)
    {
        // Not below 9 rows, also where no row must be row-invariant (#635): the dense f16 GEMMs on the panel take 2.95 ms per TinyLlama step
        // of 5-8 rows (RTX 4090) before the panels' ~2.3 ms of decoding, the codebook kernels 2.76-3.29 ms.
        long first = DiagnosticSwitches.CodebookPanelMinRows ?? CodebookPanelMinRows;
        return first > 0 && k % 8 == 0 && maxRows >= Math.Max(first, MatvecMaxRows + 1) ? Math.Max(first, MatvecMaxRows + 1) : null;
    }

    /// <summary>
    /// True when codebook product <paramref name="node"/> reads its x on the decoded panel's f16 GEMMs from <paramref name="fromRows"/>
    /// rows on (<see cref="CodebookPanelRows(long, long)"/>), so that a row norm writing x can hand those GEMMs its f16 copy
    /// (<see cref="PrefillCopyCode(Value, long, bool, bool)"/>) instead of a conversion launch.
    /// </summary>
    private bool CodebookPanelReader(Node node, long fromRows)
        => node.Op.Name == "CodebookMatMul" && node.Inputs[0].Shape is { Rank: 2 } xs && !xs[1].IsSymbolic && !FullPrecisionWeights(DataType.F16)
           && CodebookPanelRows(PlacementRows(node.Inputs[0]), xs[1].Fixed) is { } first && first <= fromRows;

    /// <summary>The largest row count of the leading axis of <paramref name="value"/> (its bound when symbolic).</summary>
    private long PlacementRows(Value value) => BoundShape(value.Shape)[0];

    /// <summary>
    /// The panel of codebook product <paramref name="n"/>: one launch, for batches of <paramref name="minRows"/> rows and more, decodes the
    /// weight (the dense fallback's values, each sum and product rounded to the codebook type) into an f16 [N, K] scratch panel. A member
    /// of a q / k / v group (<see cref="FindMultiGemmGroups"/>) keeps its panel until the group's multi-output GEMM, which reads every
    /// member's panel, is emitted after the last member (<see cref="MultiGemmGroup.Panels"/>); other panels live for their unit.
    /// </summary>
    private TensorRef DecodeCodebookPanel(Node n, long minRows)
    {
        var x = Ref(n.Inputs[0]);
        var codes = Ref(n.Inputs[1]);
        var books = Ref(n.Inputs[2]);
        var scales = Ref(n.Inputs[3]);
        long count = books.Shape[0];
        long size = books.Shape[1];
        long outGroup = books.Shape[2];
        long inGroup = books.Shape[3];
        long rows = codes.Shape[0] * outGroup;
        long k = codes.Shape[1] * inGroup;
        TensorRef panel;
        if (_panelPlaces.TryGetValue(n, out var place))
        {
            long[] shape = [rows, k];
            _panelSlotOffsets[place.Slot] ??= _alloc.Allocate(new object(), _panelSlotBytes[place.Slot], scratch: true);
            panel = new TensorRef(_arena, _panelSlotOffsets[place.Slot]!.Value + place.Offset, DataType.F16, shape, TensorRef.DenseStrides(shape), null);
        }
        else if (_multiGemmOf.TryGetValue(n, out var group))
        {
            long[] shape = [rows, k];
            var allocation = new object();
            long offset = _alloc.Allocate(allocation, DataType.F16.ByteSize(rows * k), scratch: true);
            group.Panels.Add(allocation);
            panel = new TensorRef(_arena, offset, DataType.F16, shape, TensorRef.DenseStrides(shape), null);
        }
        else
        {
            panel = Temp(DataType.F16, [rows, k], null);
        }

        bool vector = inGroup == 8 && books.ByteOffset % 16 == 0 && panel.ByteOffset % 16 == 0;
        int scaleType = scales.Type == DataType.F32 ? 0 : scales.Type == DataType.F16 ? 1 : 2;
        CodebookTileSource? tile = null;
        if (NativeGemmF16 && CodebookTileMaxRows >= LibraryGemmMinRows && count == 1 && codes.Type.BlockBytes == 2 && outGroup == 1 && inGroup == 8
            && size <= 65536 && books.ByteOffset % 16 == 0 && codes.ByteOffset % 16 == 0 && k % 64 == 0)
        {
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            tile = new CodebookTileSource(codes, books, scales, new Dictionary<string, string>
            {
                ["H_CB"] = "1",
                ["CB_S"] = size.ToString(inv),
                ["CB_BF16"] = books.Type == DataType.BF16 ? "1" : "0",
                ["CB_SCALE"] = scaleType.ToString(inv),
            }, CodebookTileMaxRows);
            _codebookTiles[(panel.Buffer, panel.ByteOffset)] = tile;
        }
        else
        {
            // Panels reuse places (slots, freed scratch): an earlier product's entry must not describe this one.
            _codebookTiles.Remove((panel.Buffer, panel.ByteOffset));
        }

        var decode = Lib("codebook.slang", "codebook_decode", Macros(("CB_N", rows), ("CB_K", k), ("CB_C", count), ("CB_S", size),
            ("CB_OG", outGroup), ("CB_IG", inGroup), ("CB_CODE_BYTES", codes.Type.BlockBytes), ("CB_BF16", books.Type == DataType.BF16), ("CB_SCALE", scaleType),
            ("CB_TT", 1), ("CB_WARPS", CodebookWarps), ("CB_VEC", vector), ("CB_XVEC", false), ("CB_LINE", CodebookDecodeLine)));
        uint groups = Grid.Div(rows * (k / inGroup), CodebookDecodeItems);
        var outer = _launchCondition;
        // The batches whose GEMMs all decode the weights in their tile loads (#1321) need no panel.
        _launchCondition = b => (outer?.Invoke(b) ?? true) && Rows(b, x) >= minRows && !(tile?.Fused(Rows(b, x)) ?? false);
        Emit($"codebook-decode {n.Output.Name} [{k}→{rows}]", [n], [Always(decode, _ => new Grid(Math.Min(groups, (uint)CodebookDecodeLine), Grid.Div(groups, CodebookDecodeLine)))],
            [Pointer(codes), Pointer(books), Pointer(scales), Pointer(panel)], [codes, books, scales], [panel]);
        _launchCondition = outer;
        return panel;
    }

    /// <summary>
    /// The codebook operands of decoded panel <paramref name="weight"/> when the hand-written f16 GEMM decodes its weights in the tile
    /// loads (<c>gemm_f16_native.cu</c> H_CB, #1321), else null. A launch of that GEMM reading the panel must take them and mark the rows
    /// from which it serves (<see cref="CodebookTileSource.FusedFrom"/>): the panel is no longer decoded for those batches.
    /// </summary>
    private CodebookTileSource? CodebookTileOf(TensorRef weight)
        => _codebookTiles.GetValueOrDefault((weight.Buffer, weight.ByteOffset));

    /// <summary>
    /// Most rows of the batches whose codebook products the hand-written f16 GEMM decodes in its weight tile loads (#1321;
    /// <c>SHARPLIGHT_CODEBOOK_TILE_DECODE_MAX_ROWS</c>, 0: never): batches of one 128-row token tile. Each token tile decodes the whole
    /// weight, one random 16-byte codebook row per 8 weights from the 1 MiB codebook in L2, and those gathers bound the GEMM (as they
    /// bound <c>codebook_decode</c>: ~1.4 M rows in 25 µs for a [2048 → 5632] panel, at ~60 G rows/s). TinyLlama AQLM on an RTX 4090
    /// (benchmarks/1321.md), ms per pass, panel → tile decode: 80 rows 5.62 → 5.47, 128 rows 5.82 → 5.68, 192 rows 6.40 → 7.37,
    /// 256 rows 6.98 → 8.09, 512 rows 10.5 → 14.0.
    /// </summary>
    private static long CodebookTileMaxRows => DiagnosticSwitches.CodebookTileDecodeMaxRows ?? 128;

    /// <summary>
    /// The hand-written f16 GEMM launches of a product: <paramref name="variants"/> (given the <c>streamK</c> argument of
    /// <see cref="NativeF16Variants"/>) as <see cref="EmitNativeF16"/> emits them, without launches no batch selects.
    /// </summary>
    private void EmitNativeF16Rows(string label, IEnumerable<Node> nodes, Func<bool, KernelVariant[]> variants, KernelArg[] args, TensorRef[] reads, TensorRef[] writes)
    {
        var whole = variants(false);
        if (whole.Length > 0)
        {
            Emit(label, nodes, whole, args, reads, writes);
        }

        EmitStreamK(label, nodes, variants(true), args, reads, writes, NativeF16StreamKSlotBytes);
    }

    /// <summary>Keeps the decode of panel <paramref name="panel"/> for every batch: a launch reads it at all its row counts.</summary>
    private void RequirePanel(TensorRef panel)
    {
        if (CodebookTileOf(panel) is { } tile)
        {
            tile.PanelRequired = true;
        }
    }

    /// <summary>Marks <paramref name="tile"/>'s batches of <paramref name="fromRows"/> rows and more as decoded in the GEMM's tile loads.</summary>
    private static void MarkCodebookTileRows(CodebookTileSource tile, long fromRows)
        => tile.FusedFrom = Math.Min(tile.FusedFrom ?? long.MaxValue, fromRows);

    /// <summary>
    /// The dense f16 GEMMs of codebook product <paramref name="n"/> on its decoded <paramref name="panel"/>, for batches of
    /// <paramref name="minRows"/> rows and more (#519): the library / hand-written f16 GEMM (as a member of a q / k / v group, its
    /// multi-output form, #635) and gemm_cm2 below its rows.
    /// </summary>
    private void EmitCodebookPanelGemm(Node n, TensorRef x, TensorRef panel, long minRows)
    {
        var outer = _launchCondition;
        Func<Bindings, bool> serves = b => (outer?.Invoke(b) ?? true) && Rows(b, x) >= minRows;
        var plan = PlanMatMul(n, x, panel, gemmOnly: true);
        bool library = UseLibraryGemm(plan, epilogue: false);
        // The f16 copy of x is emitted under the outer condition, so that the products reading the same rows (q / k / v, gate / up) share it.
        var half = plan.Coop && DiagnosticSwitches.Gemm2 && DiagnosticSwitches.GemmHalfActivations
            ? QuantizedActivations(MatMulLabel(plan), [n], n.Inputs[0], plan.X, plan.XStride, plan.RowsPerLead, plan.K, minRows, x.Shape[0], ActivationCode.F16)
            : null;
        _launchCondition = serves;
        if (!library)
        {
            // gemm_cm2 reads the panel at every row count.
            RequirePanel(panel);
        }

        if (library)
        {
            EmitLibraryGemm(plan, half);
            _launchCondition = b => serves(b) && plan.RowCount(b) < LibraryGemmMinRows;
        }

        EmitMatMulLaunches(plan, half);
        _launchCondition = outer;
    }

    /// <summary>
    /// Two codebook products of the same x and codebook shapes whose outputs only feed one elementwise group (gate / up and SiLU · mul)
    /// (#635): the dense dual f16 GEMM on their two decoded panels with the group in its store, as for f16 weights (CUDA's hand-written f16
    /// GEMM from <see cref="LibraryGemmMinRows"/>, the dual gemm_cm2 elsewhere). Batches below the panels' first row count, and those the
    /// dual GEMM does not serve, run each product (codebook kernels or panel GEMMs) and the group as their own launches.
    /// </summary>
    private void LowerDualCodebookMatMul(Node a, Node bNode, List<Node> group, Value output)
    {
        var x = LowerCodebookKernels(a);
        LowerCodebookKernels(bNode);
        long k = x.Shape[1];
        var outer = _launchCondition;
        if (CodebookPanelRows(x, k) is not { } minRows)
        {
            LowerElementwise(group, [output]);
            return;
        }

        var panelA = DecodeCodebookPanel(a, minRows);
        var panelB = DecodeCodebookPanel(bNode, minRows);
        long n = panelA.Shape[0];
        long rowsMax = x.Shape[0];
        var tx = x;
        Func<Bindings, long> rows = b => Rows(b, tx);
        Func<Bindings, bool> panelRows = b => (outer?.Invoke(b) ?? true) && rows(b) >= minRows;
        string label = $"matmul2 {output.Name} [{k}→{n}]x2 codebook panel fused[{string.Join(",", group.Select(g => g.Op.Name))}]";
        var y = Produce(output);
        _launchCondition = panelRows;
        Func<long, bool> served = _ => false;
        bool library = LibraryGemmUsable(DataType.F16, n, k, 1, rowsMax);
        if (!library)
        {
            // The dual gemm_cm2 reads the panels at every row count.
            RequirePanel(panelA);
            RequirePanel(panelB);
        }

        if (library && NativeGemmF16 && DualEpilogueCudaSource(a, bNode, group, output) is { } f16Epilogue)
        {
            var half = QuantizedActivations(label, [a, bNode, .. group], a.Inputs[0], x, k, 1, k, Math.Max(minRows, LibraryGemmMinRows), rowsMax, ActivationCode.F16);
            if (!_rangeScales.ContainsKey(half))
            {
                long from = Math.Max(minRows, LibraryGemmMinRows);
                Func<long, bool>? panelServed = null;
                if (CodebookTileOf(panelA) is { } tileA && CodebookTileOf(panelB) is { } tileB && tileA.Macros.SequenceEqual(tileB.Macros))
                {
                    // #1321: up to the tile decode's rows the codes in place of the panels, each matrix's codebook and scales after y.
                    long most = tileA.MaxRows;
                    EmitNativeF16Rows($"{label} native tile-decode", [a, bNode, .. group],
                        sk => NativeF16Variants(n, k, rowsMax, f16Epilogue, rows, from, extra: tileA.Macros, streamK: sk, servedRows: r => r <= most),
                        [Pointer(half), Pointer(tileA.Codes), Pointer(tileB.Codes), Pointer(y), Pointer(tileA.Books), Pointer(tileA.Scales),
                            Pointer(tileB.Books), Pointer(tileB.Scales), TokenArg(x)],
                        [half, tileA.Codes, tileB.Codes, tileA.Books, tileA.Scales, tileB.Books, tileB.Scales], [y]);
                    MarkCodebookTileRows(tileA, from);
                    MarkCodebookTileRows(tileB, from);
                    panelServed = r => r > most;
                }
                else
                {
                    RequirePanel(panelA);
                    RequirePanel(panelB);
                }

                EmitNativeF16Rows($"{label} native", [a, bNode, .. group], sk => NativeF16Variants(n, k, rowsMax, f16Epilogue, rows, from, streamK: sk, servedRows: panelServed),
                    [Pointer(half), Pointer(panelA), Pointer(panelB), Pointer(y), TokenArg(x)],
                    [half, panelA, panelB], [y]);

                served = r => r >= from;
            }
        }

        // Below the library GEMM's rows (Vulkan: all rows) the dual gemm_cm2, where its conditions hold.
        var nativeServed = served;
        var dual = EmitDualGemm2(label, [a, bNode, .. group], a.Inputs[0], x, k, 1, panelA, panelB, y, n, k,
            DualEpilogueSource(a, bNode, group, output, "matmul.slang"), output, library ? LibraryGemmMinRows : long.MaxValue);
        if (dual is not null)
        {
            served = r => nativeServed(r) || (r >= minRows && dual(r));
        }

        // The rows no dual launch serves: each product on its own (codes kernels below minRows, panel GEMMs above) and the group.
        _launchCondition = b => panelRows(b) && !served(rows(b));
        EmitCodebookPanelGemm(a, x, panelA, minRows);
        EmitCodebookPanelGemm(bNode, x, panelB, minRows);
        _launchCondition = b => (outer?.Invoke(b) ?? true) && !(rows(b) >= minRows && served(rows(b)));
        LowerElementwise(group, [output]);
        _launchCondition = outer;
    }

    /// <summary>
    /// Two codebook products that <see cref="LowerDualCodebookMatMul"/> can run as one dual GEMM on their panels: the same x, codes,
    /// codebook and scale types and shapes.
    /// </summary>
    private static bool AreDualCodebookPair(Node a, Node b)
        => a.Op.Name == "CodebookMatMul" && b.Op.Name == "CodebookMatMul" && a.Inputs[0] == b.Inputs[0]
           && Enumerable.Range(1, 3).All(i => a.Inputs[i].Type == b.Inputs[i].Type && a.Inputs[i].Shape.Equals(b.Inputs[i].Shape))
           && a.Output.Shape.Equals(b.Output.Shape);

    /// <summary>
    /// Groups single codebook-product units that read the same x with panels from the same row count (the q / k / v projections of an
    /// AQLM model, #635) as <see cref="FindMultiGemmGroups"/> groups dense matmuls: on their decoded panels the members' f16 GEMMs then
    /// run as the multi-output GEMM (one launch for q / k / v instead of three; k and v alone fill a fraction of a wave). At most one
    /// member's width is not a multiple of 128; it goes last.
    /// </summary>
    private void FindCodebookMultiGemmGroups(List<LoweringUnit> units)
    {
        var byInput = new Dictionary<(Value X, long K), List<Node>>();
        foreach (var unit in units)
        {
            if (unit.Node is not { Op.Name: "CodebookMatMul" } product || unit.Fused is not null || unit.Absorbed is not null
                || !CodebookPanelReader(product, long.MaxValue) || product.Output.Shape is not { Rank: 2 } ys || ys[1].IsSymbolic)
            {
                continue;
            }

            var key = (product.Inputs[0], product.Inputs[0].Shape[1].Fixed);
            if (!byInput.TryGetValue(key, out var list))
            {
                byInput[key] = list = [];
            }

            list.Add(product);
        }

        foreach (var candidates in byInput.Values)
        {
            static long Width(Node m) => m.Output.Shape[1].Fixed;
            var aligned = candidates.Where(m => Width(m) % 128 == 0).ToList();
            var unaligned = candidates.Where(m => Width(m) % 128 != 0).Take(1);
            var members = aligned.Take(MultiGemmMaxMembers - (unaligned.Any() && aligned.Count >= MultiGemmMaxMembers ? 1 : 0))
                .Concat(unaligned).Take(MultiGemmMaxMembers).ToList();
            if (members.Count < 2)
            {
                continue;
            }

            var group = new MultiGemmGroup { Members = members };
            foreach (var member in members)
            {
                _multiGemmOf[member] = group;
            }
        }
    }

    /// <summary>
    /// Lays out the decoded panels in two slots that alternate between consecutive panel uses (a q / k / v group, a gate / up pair, a
    /// single product; #635): a panel's decode then writes memory that only the GEMMs two uses back read, so it can run next to the
    /// previous use's GEMMs (a decode is bound by its f16 stores, a prompt GEMM by its multiply-adds) instead of after them. TinyLlama
    /// AQLM 512-row prompt on an RTX 4090: 11.13 → 10.89 ms per pass (<see cref="PanelSlots"/>). Costs the largest use of each slot for the segment, against the
    /// largest use while it runs. CUDA only: on Vulkan (RTX 4090) the slots lose 4 % (39.5k → 37.7k tok/s at 512 rows), the panels
    /// keep scratch of their own there. <c>SHARPLIGHT_CODEBOOK_PANEL_SLOTS=0|1</c> overrides.
    /// </summary>
    private void PlanCodebookPanelSlots(List<LoweringUnit> units)
    {
        if (!(DiagnosticSwitches.CodebookPanelSlots ?? _compiler.CompilesCuda(_opt.Target)))
        {
            return;
        }

        static long PanelBytes(Node product) => DataType.F16.ByteSize(product.Output.Shape[1].Fixed * product.Inputs[0].Shape[1].Fixed);
        var placedGroups = new HashSet<MultiGemmGroup>();
        int use = 0;
        foreach (var unit in units)
        {
            List<Node> products;
            if (unit.Dual is { A.Op.Name: "CodebookMatMul" } dual)
            {
                products = [dual.A, dual.B];
            }
            else if (unit.Node is { Op.Name: "CodebookMatMul" } single)
            {
                if (_multiGemmOf.TryGetValue(single, out var group))
                {
                    if (!placedGroups.Add(group))
                    {
                        continue;
                    }

                    products = group.Members;
                }
                else
                {
                    products = [single];
                }
            }
            else
            {
                continue;
            }

            if (!products.All(p => CodebookPanelReader(p, long.MaxValue) && p.Output.Shape is { Rank: 2 } ys && !ys[1].IsSymbolic))
            {
                continue;
            }

            int slot = use++ % PanelSlots;
            long offset = 0;
            foreach (var product in products)
            {
                _panelPlaces[product] = (slot, offset);
                offset += (PanelBytes(product) + 255) & ~255L;
            }

            _panelSlotBytes[slot] = Math.Max(_panelSlotBytes[slot], offset);
        }
    }
}
