using Sharplight.Tensors;

namespace Sharplight.Graph;

// Additive codebook quantization (AQLM) products.
public static partial class StandardOps
{
    /// <summary>
    /// y = x · Wᵀ with W stored as additive codebook codes (AQLM). Inputs: x [..., K] (f32); codes [N / OG, K / IG, C] (i16, u8, i8 or i32:
    /// C codebook indices per output group and input group, used modulo the codebook size); codebooks [C, S, OG, IG] (f16 or bf16, S a
    /// power of two); scales [N / OG, 1, 1, 1] (f16, bf16 or f32, one per output group). Output f32 [..., N].
    /// Row r of W at columns [g·IG, (g + 1)·IG) is scale[r / OG] · Σ_c codebooks[c, codes[r / OG, g, c], r % OG, :]; kernels may apply the
    /// scale after the dot product and need not round the codebook sum to the codebook type (the reference dequantization does both, a
    /// difference of at most half an ulp of the codebook type per weight).
    /// </summary>
    public static readonly OpSchema CodebookMatMul = new("CodebookMatMul", OpCategory.MatMul, 4, 4, (i, a) =>
    {
        var x = i[0].Shape;
        var codes = i[1].Shape;
        var books = i[2].Shape;
        var scales = i[3].Shape;
        if (codes.Rank != 3 || books.Rank != 4 || scales.Rank != 4 || codes[2] != books[0] || scales[0] != codes[0])
        {
            throw new ArgumentException($"CodebookMatMul: codes{codes}, codebooks{books}, scales{scales} are not a codebook layout.");
        }

        long k = codes[1].Fixed * books[3].Fixed;
        if (x[-1] != k)
        {
            throw new ArgumentException($"CodebookMatMul K mismatch: x{x}, codes{codes}, codebooks{books}.");
        }

        return [new TensorType(DataType.F32, x.WithLast(codes[0].Fixed * books[2].Fixed))];
    });
}
