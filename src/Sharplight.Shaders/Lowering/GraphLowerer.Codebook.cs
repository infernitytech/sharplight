using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// Additive codebook (AQLM) products (#186): codebook.slang decodes the weights from the codes as it multiplies.
internal sealed partial class GraphLowerer
{
    /// <summary>Most activation rows per <c>codebook_matmul</c> workgroup column (<see cref="CodebookTile"/>).</summary>
    private const int CodebookTileRows = 8;

    /// <summary>Subgroups (one output row each) per <c>codebook_matmul</c> workgroup.</summary>
    private const int CodebookWarps = 4;

    /// <summary>First row count of the decoded panel (<see cref="CodebookPanelRows"/>).</summary>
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
        if (panelRows is { } minRows)
        {
            LowerCodebookPanel(n, x, codes, books, scales, minRows);
        }
    }

    /// <summary>
    /// Fewest activation rows from which a codebook product decodes its weight once into an f16 panel and multiplies that with the dense
    /// GEMMs (#519, benchmarks §243.5); null when its batches stay below or the GEMMs' f16 weight loads do not fit K.
    /// <c>SHARPLIGHT_CODEBOOK_PANEL_MIN_ROWS=n</c> sets the first row count (0: never).
    /// </summary>
    private long? CodebookPanelRows(TensorRef x, long k)
    {
        long first = DiagnosticSwitches.CodebookPanelMinRows ?? CodebookPanelMinRows;
        return first > 0 && k % 8 == 0 && x.Shape[0] >= Math.Max(first, MatvecMaxRows + 1) ? Math.Max(first, MatvecMaxRows + 1) : null;
    }

    /// <summary>
    /// The product for batches of <paramref name="minRows"/> rows and more: one launch decodes the weight (the dense fallback's values, each
    /// sum and product rounded to the codebook type) into an f16 scratch panel, the dense f16 GEMMs multiply it. No skinny, dual or
    /// multi-output forms: the panels live for one node each.
    /// </summary>
    private void LowerCodebookPanel(Node n, TensorRef x, TensorRef codes, TensorRef books, TensorRef scales, long minRows)
    {
        long count = books.Shape[0];
        long size = books.Shape[1];
        long outGroup = books.Shape[2];
        long inGroup = books.Shape[3];
        long rows = codes.Shape[0] * outGroup;
        long k = codes.Shape[1] * inGroup;
        var outer = _launchCondition;
        Func<Bindings, bool> serves = b => (outer?.Invoke(b) ?? true) && Rows(b, x) >= minRows;
        var panel = Temp(DataType.F16, [rows, k], null);
        bool vector = inGroup == 8 && books.ByteOffset % 16 == 0 && panel.ByteOffset % 16 == 0;
        int scaleType = scales.Type == DataType.F32 ? 0 : scales.Type == DataType.F16 ? 1 : 2;
        var decode = Lib("codebook.slang", "codebook_decode", Macros(("CB_N", rows), ("CB_K", k), ("CB_C", count), ("CB_S", size),
            ("CB_OG", outGroup), ("CB_IG", inGroup), ("CB_CODE_BYTES", codes.Type.BlockBytes), ("CB_BF16", books.Type == DataType.BF16), ("CB_SCALE", scaleType),
            ("CB_TT", 1), ("CB_WARPS", CodebookWarps), ("CB_VEC", vector), ("CB_XVEC", false), ("CB_LINE", CodebookDecodeLine)));
        uint groups = Grid.Div(rows * (k / inGroup), CodebookDecodeItems);
        _launchCondition = serves;
        Emit($"codebook-decode {n.Output.Name}", [n], [Always(decode, _ => new Grid(Math.Min(groups, (uint)CodebookDecodeLine), Grid.Div(groups, CodebookDecodeLine)))],
            [Pointer(codes), Pointer(books), Pointer(scales), Pointer(panel)], [codes, books, scales], [panel]);
        _launchCondition = outer;

        var plan = PlanMatMul(n, x, panel, gemmOnly: true);
        bool library = UseLibraryGemm(plan, epilogue: false);
        // The f16 copy of x is emitted under the outer condition, so that the products reading the same rows (q / k / v, gate / up) share it.
        var half = plan.Coop && DiagnosticSwitches.Gemm2 && DiagnosticSwitches.GemmHalfActivations
            ? QuantizedActivations(MatMulLabel(plan), [n], n.Inputs[0], plan.X, plan.XStride, plan.RowsPerLead, plan.K, minRows, x.Shape[0], ActivationCode.F16)
            : null;
        _launchCondition = serves;
        if (library)
        {
            EmitLibraryGemm(plan, half);
            _launchCondition = b => serves(b) && plan.RowCount(b) < LibraryGemmMinRows;
        }

        EmitMatMulLaunches(plan, half);
        _launchCondition = outer;
    }
}
