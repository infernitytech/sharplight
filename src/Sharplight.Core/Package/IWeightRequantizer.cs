using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// Converts weight rows from one storage type to another (decode to f32, encode into the target format), for
/// <see cref="PackageTools.Quantize"/>. The core holds no format kernels; the CPU provider implements it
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

    /// <summary>Whether <see cref="Convert(DataType, ReadOnlySpan{byte}, DataType, Span{byte}, long, long, ReadOnlySpan{float})"/> uses an importance vector for <paramref name="type"/>.</summary>
    public bool UsesImportance(DataType type) => false;

    /// <summary>
    /// Whether encoding into <paramref name="type"/> needs an importance vector (the encoder has no form without one; ggml's iq2_xxs,
    /// iq2_xs and iq1_s).
    /// </summary>
    public bool RequiresImportance(DataType type) => false;

    /// <summary>
    /// As <see cref="Convert(DataType, ReadOnlySpan{byte}, DataType, Span{byte}, long, long)"/>, encoding every row with the importance
    /// weights <paramref name="importance"/> (<paramref name="rowElements"/> values, one per column; llama.cpp's <c>quant_weights</c>).
    /// An empty <paramref name="importance"/> means the reference encoders.
    /// </summary>
    /// <exception cref="NotSupportedException">The requantizer has no importance-weighted encoder for <paramref name="to"/>.</exception>
    public void Convert(DataType from, ReadOnlySpan<byte> source, DataType to, Span<byte> destination, long rows, long rowElements, ReadOnlySpan<float> importance)
    {
        if (!importance.IsEmpty)
        {
            throw new NotSupportedException($"Importance-weighted encoding into {to.Name}");
        }

        Convert(from, source, to, destination, rows, rowElements);
    }
}
