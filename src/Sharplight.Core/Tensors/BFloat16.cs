using System.Buffers.Binary;
using System.Runtime.CompilerServices;

namespace Sharplight.Tensors;

/// <summary>
/// Host-side bfloat16 conversion: the one round-to-nearest-even used by importers, the CPU provider, the distributed boundary codec and
/// the lowering passes (#1536). A NaN becomes a quiet NaN that keeps its sign and the top of its payload (<c>(bits &gt;&gt; 16) | 0x40</c>),
/// so it never rounds into an infinity; every finite value and infinity rounds to nearest, ties to even.
/// </summary>
internal static class BFloat16
{
    /// <summary>The bfloat16 bits of the f32 bit pattern <paramref name="bits"/>, rounded to nearest even (NaN stays a quiet NaN).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FromBits(uint bits)
    {
        if ((bits & 0x7FFF_FFFF) > 0x7F80_0000)
        {
            return (ushort)((bits >> 16) | 0x0040);
        }

        return (ushort)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
    }

    /// <summary>The bfloat16 bits of <paramref name="value"/>, rounded to nearest even (NaN stays a quiet NaN).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FromFloat(float value) => FromBits(BitConverter.SingleToUInt32Bits(value));

    /// <summary>The f32 value of the bfloat16 bits <paramref name="bits"/> (exact).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ToFloat(ushort bits) => BitConverter.UInt32BitsToSingle((uint)bits << 16);

    /// <summary><paramref name="value"/> rounded to bfloat16 precision and widened back to f32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Round(float value) => ToFloat(FromFloat(value));

    /// <summary>Writes <paramref name="values"/> as little-endian bfloat16 into <paramref name="destination"/> (two bytes per value).</summary>
    /// <param name="values">The values.</param>
    /// <param name="destination">At least <c>2 * values.Length</c> bytes.</param>
    public static void Encode(ReadOnlySpan<float> values, Span<byte> destination)
    {
        if (destination.Length < values.Length * 2)
        {
            throw new ArgumentException($"{destination.Length} bytes cannot hold {values.Length} bfloat16 values.", nameof(destination));
        }

        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(destination[(i * 2)..], FromFloat(values[i]));
        }
    }
}
