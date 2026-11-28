using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// Converts weight rows from one storage type to another (decode to f32, encode into the target format), for
/// <see cref="PackageQuantizer"/>. The core holds no format kernels; the CPU provider implements it
/// (<c>Sharplight.Cpu.CpuWeightRequantizer</c>).
/// </summary>
public interface IWeightRequantizer
{
    /// <summary>Whether rows stored as <paramref name="type"/> can be decoded.</summary>
    public bool CanDecode(DataType type);

    /// <summary>Whether rows can be encoded into <paramref name="type"/>.</summary>
    public bool CanEncode(DataType type);

    /// <summary>
    /// Converts <paramref name="rows"/> rows of <paramref name="rowElements"/> elements each from <paramref name="from"/>
    /// (<paramref name="source"/>, <c>rows · from.ByteSize(rowElements)</c> bytes) into <paramref name="to"/>
    /// (<paramref name="destination"/>, <c>rows · to.ByteSize(rowElements)</c> bytes). <paramref name="rowElements"/> is a multiple of
    /// both types' block sizes. May run rows in parallel.
    /// </summary>
    public void Convert(DataType from, ReadOnlySpan<byte> source, DataType to, Span<byte> destination, long rows, long rowElements);
}
