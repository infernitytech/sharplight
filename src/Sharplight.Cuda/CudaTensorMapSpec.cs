using System.Globalization;

namespace Sharplight.Cuda;

/// <summary>
/// A tensor map a kernel takes in its parameters (see <see cref="Shaders.SlangCompiler.CudaTensorMapsHeader"/>): byte elements over
/// the memory of one of its pointer arguments, encoded at launch recording with that pointer's address.
/// </summary>
/// <param name="Pointer">Index of the pointer argument (in the order of the kernel's pointers).</param>
/// <param name="Dims">Dimensions, innermost first (elements = bytes).</param>
/// <param name="Strides">Byte strides of the dimensions after the innermost.</param>
/// <param name="Box">Box copied per tensor copy, innermost first.</param>
/// <param name="Swizzle">Bytes of the swizzle span the copies apply to the box rows: 128 (the default), 64, or 0 for unswizzled rows (a
/// description's optional sixth field).</param>
internal sealed record CudaTensorMapSpec(int Pointer, ulong[] Dims, ulong[] Strides, uint[] Box, int Swizzle = 128)
{
    /// <summary>Parses the descriptions of a tensor-map header line (without its prefix).</summary>
    /// <exception cref="FormatException">A description is malformed.</exception>
    public static CudaTensorMapSpec[] ParseList(string text) =>
        [.. text.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(Parse)];

    private static CudaTensorMapSpec Parse(string description)
    {
        var parts = description.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        bool valid = parts.Length is 5 or 6;
        int rank = valid ? int.Parse(parts[1], CultureInfo.InvariantCulture) : 0;
        var dims = valid ? parts[2].Split(',').Select(v => ulong.Parse(v, CultureInfo.InvariantCulture)).ToArray() : [];
        var strides = valid ? parts[3].Split(',').Select(v => ulong.Parse(v, CultureInfo.InvariantCulture)).ToArray() : [];
        var box = valid ? parts[4].Split(',').Select(v => uint.Parse(v, CultureInfo.InvariantCulture)).ToArray() : [];
        if (rank < 1 || rank > 5 || dims.Length != rank || strides.Length != rank - 1 || box.Length != rank || (parts.Length == 6 && parts[5] is not ("0" or "64" or "128")))
        {
            throw new FormatException($"Malformed tensor map description '{description}'.");
        }

        return new CudaTensorMapSpec(int.Parse(parts[0], CultureInfo.InvariantCulture), dims, strides, box,
            parts.Length == 5 ? 128 : int.Parse(parts[5], CultureInfo.InvariantCulture));
    }
}
