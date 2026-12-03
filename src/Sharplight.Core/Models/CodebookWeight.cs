using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// The additive codebook form (AQLM) of a matrix weight: the tensors that <see cref="Graph.StandardOps.CodebookMatMul"/> multiplies with,
/// kept next to the weight's dense (dequantized) bytes. <see cref="Graph.GraphBuilder.MatMul"/> emits the codebook product when a weight
/// has one, so the dense bytes are only read by paths that do not know the form (row slices, stacks, requantization, devices without
/// the op's kernel fall back to the product on another device). <see cref="ToDense"/> makes the dense weight that decodes these tensors
/// on demand; packages store only the codebook form of such a weight.
/// </summary>
internal sealed class CodebookWeight
{
    /// <summary>Codes [N / OG, K / IG, C]: i16, u8, i8 or i32 indices, used modulo the codebook size.</summary>
    public required WeightInfo Codes { get; init; }
    /// <summary>Codebooks [C, S, OG, IG], f16 or bf16.</summary>
    public required WeightInfo Codebooks { get; init; }
    /// <summary>Scales [N / OG, 1, 1, 1], f16, bf16 or f32.</summary>
    public required WeightInfo Scales { get; init; }
    /// <summary>Bytes of the three tensors.</summary>
    public long ByteSize => Codes.ByteSize + Codebooks.ByteSize + Scales.ByteSize;

    /// <summary>The three tensors.</summary>
    internal IEnumerable<WeightInfo> Tensors => [Codes, Codebooks, Scales];

    /// <summary>
    /// The dense weight [N, K] of this form, in the codebook type: its rows are decoded from the three tensors on every read, nothing is
    /// cached, and it carries this form as its <see cref="WeightInfo.Codebook"/>.
    /// </summary>
    /// <param name="name">Name of the dense weight.</param>
    /// <exception cref="NotSupportedException">The tensors are not a codebook layout (types, shapes, a codebook size that is no power of two).</exception>
    public WeightInfo ToDense(string name)
    {
        CheckLayout(name);
        var source = new CodebookWeightSource(this);
        var dense = new WeightInfo { Name = name, Type = Codebooks.Type, Shape = DenseShape, Source = source, Codebook = this };
        // The load may run the products on this weight instead of the codes (integrated GPUs, #630).
        Graph.Optimization.CodebookDensification.Remember(Codes, dense);
        return dense;
    }

    /// <summary>The dense shape [N, K].</summary>
    internal Shape DenseShape => new(Codes.Shape[0].Fixed * Codebooks.Shape[2].Fixed, Codes.Shape[1].Fixed * Codebooks.Shape[3].Fixed);

    private void CheckLayout(string name)
    {
        var codes = Codes.Shape;
        var books = Codebooks.Shape;
        var scales = Scales.Shape;
        if (!codes.IsStatic || !books.IsStatic || !scales.IsStatic || codes.Rank != 3 || books.Rank != 4 || scales.Rank != 4 || codes[2] != books[0]
            || scales[0] != codes[0] || scales[1] != 1 || scales[2] != 1 || scales[3] != 1 || codes.Elements() <= 0 || books.Elements() <= 0)
        {
            throw new NotSupportedException($"{name}: codes{codes}, codebooks{books}, scales{scales} are not a known codebook layout.");
        }

        if ((Codebooks.Type != DataType.F16 && Codebooks.Type != DataType.BF16)
            || (Codes.Type != DataType.I16 && Codes.Type != DataType.U8 && Codes.Type != DataType.I8 && Codes.Type != DataType.I32 && Codes.Type != DataType.U32)
            || (Scales.Type != DataType.F16 && Scales.Type != DataType.BF16 && Scales.Type != DataType.F32))
        {
            throw new NotSupportedException($"{name}: codes of type {Codes.Type}, codebooks of type {Codebooks.Type} and scales of type {Scales.Type} are not supported.");
        }

        long size = books[1].Fixed;
        if (size < 2 || (size & (size - 1)) != 0)
        {
            throw new NotSupportedException($"{name}: the codebook size {size} is not a power of two.");
        }
    }
}
