using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The device sums of one product weight's <see cref="MatMulInputStatistics"/> entry in a compiled segment: a
/// <see cref="BufferKind.State"/> buffer (without a <see cref="Sharplight.Models.StateDefinition"/>, untouched by state resets) holding f32 sums of squares
/// [experts, columns] at byte 0, f32 sums [experts, columns] after them and u32 row counts [experts] at <see cref="CountsOffset"/>.
/// The backend zeroes it after allocation and after every <see cref="MatMulInputStatistics.Flush"/> (see <see cref="InputStatisticsReadback"/>).
/// </summary>
/// <param name="Buffer">The device buffer.</param>
/// <param name="Entry">The entry its sums are added to.</param>
internal sealed record InputStatisticsBuffer(BufferDecl Buffer, MatMulInputStatistics.Entry Entry)
{
    /// <summary>Byte offset of the sums (after the squares).</summary>
    public long SumsOffset => (long)Entry.Experts * Entry.Columns * 4;

    /// <summary>Byte offset of the row counts.</summary>
    public long CountsOffset => 2 * SumsOffset;

    /// <summary>Bytes of the buffer.</summary>
    public long Bytes => CountsOffset + (long)Entry.Experts * 4;
}
