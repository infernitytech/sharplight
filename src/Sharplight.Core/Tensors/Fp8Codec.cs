using System.Buffers.Binary;

namespace Sharplight.Tensors;

/// <summary>Host-side decoding of the FP8 / FP4 element codes and the FP8 storage types (<see cref="DataType.F8E4M3"/>, <see cref="DataType.F8E5M2"/> and the block-scaled E4M3 formats), shared by the importers (#1528).</summary>
internal static class Fp8Codec
{
    private static readonly float[] s_e4m3 = [.. Enumerable.Range(0, 256).Select(code => E4m3ToFloat((byte)code))];

    /// <summary>The 16 E2M1 (FP4) values by 4-bit code: sign bit 3, exponent bits 1-2 (bias 1), mantissa bit 0; codes 8-15 are the negatives.</summary>
    private static readonly float[] s_e2m1 = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f, -0f, -0.5f, -1f, -1.5f, -2f, -3f, -4f, -6f];

    /// <summary>The 16 E2M1 (FP4) values by 4-bit code (codes 8-15 are the negatives of 0-7, code 8 is -0).</summary>
    public static ReadOnlySpan<float> E2m1Values => s_e2m1;

    /// <summary>The value of an E2M1 (FP4) code; only the low 4 bits of <paramref name="code"/> are used.</summary>
    public static float E2m1(int code) => s_e2m1[code & 0xF];

    /// <summary>Whether <paramref name="type"/> is one of the FP8 storage types.</summary>
    public static bool IsFp8(DataType type)
        => type == DataType.F8E4M3 || type == DataType.F8E5M2 || type == DataType.F8E4M3_B32 || type == DataType.F8E4M3_B128;

    /// <summary>The value of an E4M3FN code: bias 7, exponent 0 subnormal (m * 2^-9), no infinity, 0x7F / 0xFF NaN.</summary>
    public static float E4m3ToFloat(byte code)
    {
        int exponent = (code >> 3) & 0xF;
        int mantissa = code & 7;
        if (exponent == 0xF && mantissa == 7)
        {
            return float.NaN;
        }

        float magnitude = exponent == 0 ? MathF.ScaleB(mantissa, -9) : MathF.ScaleB(1f + mantissa / 8f, exponent - 7);
        return (code & 0x80) != 0 ? -magnitude : magnitude;
    }

    /// <summary>The value of an E4M3FN code from a lookup table.</summary>
    public static float E4m3(byte code) => s_e4m3[code];

    /// <summary>Decodes the bytes of an FP8 tensor of <paramref name="type"/> to F32 values.</summary>
    /// <exception cref="NotSupportedException"><paramref name="type"/> is not an FP8 type.</exception>
    public static float[] Decode(DataType type, ReadOnlySpan<byte> bytes)
    {
        var values = new float[bytes.Length / type.BlockBytes * (long)type.BlockSize];
        Decode(type, bytes, values);
        return values;
    }

    /// <summary>Decodes the first <c>destination.Length</c> elements of an FP8 tensor of <paramref name="type"/> into <paramref name="destination"/>.</summary>
    /// <param name="type">An FP8 type.</param>
    /// <param name="bytes">The tensor bytes (for the block-scaled types a whole number of blocks covering <paramref name="destination"/>).</param>
    /// <param name="destination">The decoded values; for the block-scaled types a multiple of the block size.</param>
    /// <exception cref="ArgumentException"><paramref name="destination"/> is not a whole number of blocks.</exception>
    /// <exception cref="NotSupportedException"><paramref name="type"/> is not an FP8 type.</exception>
    public static void Decode(DataType type, ReadOnlySpan<byte> bytes, Span<float> destination)
    {
        if (type == DataType.F8E4M3)
        {
            bytes = bytes[..destination.Length];
            for (int i = 0; i < destination.Length; i++)
            {
                destination[i] = s_e4m3[bytes[i]];
            }

            return;
        }

        if (type == DataType.F8E5M2)
        {
            bytes = bytes[..destination.Length];
            for (int i = 0; i < destination.Length; i++)
            {
                destination[i] = (float)BitConverter.UInt16BitsToHalf((ushort)(bytes[i] << 8));
            }

            return;
        }

        if (type == DataType.F8E4M3_B32 || type == DataType.F8E4M3_B128)
        {
            int block = type.BlockSize;
            if (destination.Length % block != 0)
            {
                throw new ArgumentException($"{destination.Length} elements are not a whole number of {type} blocks.", nameof(destination));
            }

            int blocks = destination.Length / block;
            for (int b = 0; b < blocks; b++)
            {
                var blockBytes = bytes.Slice(b * type.BlockBytes, type.BlockBytes);
                float scale = BinaryPrimitives.ReadSingleLittleEndian(blockBytes);
                for (int i = 0; i < block; i++)
                {
                    destination[b * block + i] = s_e4m3[blockBytes[4 + i]] * scale;
                }
            }

            return;
        }

        throw new NotSupportedException($"{type} is not an FP8 type.");
    }
}
