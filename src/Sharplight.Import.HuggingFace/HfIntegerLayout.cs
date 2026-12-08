using Sharplight.Import.Safetensors;
namespace Sharplight.Import.HuggingFace;

/// <summary>
/// One packed integer weight of a checkpoint (GPTQ, AWQ, compressed-tensors) described independently of its packing: the logical
/// [rows, columns] matrix of unsigned codes with a scale and a zero point per group of columns, value = (code - zero) * scale.
/// </summary>
internal sealed class HfIntegerLayout
{
    /// <summary>The canonical-to-be name of the weight (<c>X.weight</c>).</summary>
    public required string Name { get; init; }

    /// <summary>A tensor of the checkpoint the weight comes from (the converted tensor reuses its file entry).</summary>
    public required SafetensorsTensor Origin { get; init; }

    /// <summary>Bits per code (2 to 8).</summary>
    public required int Bits { get; init; }

    /// <summary>Output rows N.</summary>
    public required long Rows { get; init; }

    /// <summary>Input columns K.</summary>
    public required long Columns { get; init; }

    /// <summary>Columns per group (K for one group per row).</summary>
    public required long GroupSize { get; init; }

    /// <summary>
    /// The group of each column when the checkpoint stores one (GPTQ <c>g_idx</c>, act-order), else null (column k is in group
    /// k / <see cref="GroupSize"/>).
    /// </summary>
    public int[]? GroupIndex { get; init; }

    /// <summary>
    /// Decodes row <c>n</c> (the first argument): its K unsigned codes (in column order) into the first span, and the scale of each
    /// group and its zero point (an exact value, integer for every integer format) into the other two.
    /// </summary>
    public required HfIntegerRowDecoder DecodeRow { get; init; }

    /// <summary>
    /// Whether every scale is exactly an f16 value (always for f16 scales; for BF16 / F32 scales the importer checks them all).
    /// When not, the weight cannot keep the f16 scales of the integer block types and is decoded to BF16.
    /// </summary>
    public required bool ScalesFitHalf { get; init; }

    /// <summary>
    /// Whether every zero point is 2^(bits-1) (symmetric schemes: compressed-tensors without <c>weight_zero_point</c>, GPTQ <c>sym: true</c>,
    /// Marlin). 4- and 8-bit weights then carry <c>WeightInfo.SymmetricZero</c> (#1314).
    /// </summary>
    public bool SymmetricZero { get; init; }

    /// <summary>
    /// Whether every zero point <see cref="DecodeRow"/> produces is an integer code (GPTQ, AWQ, compressed-tensors, Marlin: stored as
    /// integers; not HQQ's float zero points). The weight then carries <c>WeightInfo.IntegerZero</c> (#1387).
    /// </summary>
    public bool IntegerZero { get; init; }

    /// <summary>
    /// Whether the third value <see cref="DecodeRow"/> produces per group is an additive bias instead of a zero point, value =
    /// scale * code + bias (AWQ <c>gemv_fast</c>, which stores -scale * zero in f16). Such weights keep their codes as
    /// <see cref="Sharplight.Tensors.DataType.Q4_1"/> / <see cref="Sharplight.Tensors.DataType.Q5_1"/> blocks (<see cref="HfAffineWeights"/>).
    /// </summary>
    public bool Affine { get; init; }

    /// <summary>
    /// For <see cref="Affine"/> layouts: what is subtracted from the unsigned code, value = scale * (code - offset) + bias (torchao's tinygemm
    /// format, 8). The folded bias - offset * scale is rounded to f16 (<see cref="HfAffineWeights"/>); the layout's <see cref="ScalesFitHalf"/>
    /// decides whether that is acceptable (torchao: every folded bias finite in f16).
    /// </summary>
    public int CodeOffset { get; init; }

    /// <summary>
    /// A factor per column that the library applies to the product's input (torchao <c>act_pre_scale</c>), or null. It is folded into the
    /// weight, which is then decoded to BF16.
    /// </summary>
    public float[]? ColumnScales { get; init; }

    /// <summary>Groups per row.</summary>
    public long Groups => (Columns + GroupSize - 1) / GroupSize;
}
