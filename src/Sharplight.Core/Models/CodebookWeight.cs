namespace Sharplight.Models;

/// <summary>
/// The additive codebook form (AQLM) of a matrix weight: the tensors that <see cref="Graph.StandardOps.CodebookMatMul"/> multiplies with,
/// kept next to the weight's dense (dequantized) bytes. <see cref="Graph.GraphBuilder.MatMul"/> emits the codebook product when a weight
/// has one, so the dense bytes are only read by paths that do not know the form (row slices, stacks, requantization, devices without
/// the op's kernel fall back to the product on another device).
/// </summary>
public sealed class CodebookWeight
{
    /// <summary>Codes [N / OG, K / IG, C]: i16, u8, i8 or i32 indices, used modulo the codebook size.</summary>
    public required WeightInfo Codes { get; init; }
    /// <summary>Codebooks [C, S, OG, IG], f16 or bf16.</summary>
    public required WeightInfo Codebooks { get; init; }
    /// <summary>Scales [N / OG, 1, 1, 1], f16, bf16 or f32.</summary>
    public required WeightInfo Scales { get; init; }
    /// <summary>Bytes of the three tensors.</summary>
    public long ByteSize => Codes.ByteSize + Codebooks.ByteSize + Scales.ByteSize;
}
