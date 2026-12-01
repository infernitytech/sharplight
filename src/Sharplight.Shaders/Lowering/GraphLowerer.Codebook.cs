using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// Additive codebook (AQLM) products (#186): codebook.slang decodes the weights from the codes as it multiplies.
public sealed partial class GraphLowerer
{
    /// <summary>Most activation rows per <c>codebook_matmul</c> workgroup column (<see cref="CodebookTile"/>).</summary>
    private const int CodebookTileRows = 8;

    /// <summary>Subgroups (one output row each) per <c>codebook_matmul</c> workgroup.</summary>
    private const int CodebookWarps = 4;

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
        var tx = x;
        KernelVariant Variant(int tileRows) => new(b => CodebookTile(Rows(b, tx)) == tileRows, Kernel(tileRows),
            b => new Grid(Grid.Div(rows, CodebookWarps), Grid.Div(Rows(b, tx), tileRows)));
        Emit($"codebook-matmul {n.Output.Name}", [n], [.. Enumerable.Range(1, CodebookTileRows).Select(Variant)],
            [Pointer(codes), Pointer(books), Pointer(scales), Pointer(x), Pointer(y), TokenArg(x)],
            [codes, books, scales, x], [y]);
    }
}
