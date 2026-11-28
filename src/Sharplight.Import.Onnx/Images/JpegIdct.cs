using System.Runtime.CompilerServices;

namespace Sharplight.Import.Onnx.Images;

/// <summary>
/// The accurate integer inverse DCT of libjpeg-turbo (jidctint.c <c>jpeg_idct_islow</c>: CONST_BITS 13, PASS1_BITS 2),
/// including its 10-bit wrap-around range limiting, so decoded samples match libjpeg-turbo bit for bit.
/// </summary>
internal static class JpegIdct
{
    private const int ConstBits = 13;
    private const int Pass1Bits = 2;
    private const int Fix0298631336 = 2446;
    private const int Fix0390180644 = 3196;
    private const int Fix0541196100 = 4433;
    private const int Fix0765366865 = 6270;
    private const int Fix0899976223 = 7373;
    private const int Fix1175875602 = 9633;
    private const int Fix1501321110 = 12299;
    private const int Fix1847759065 = 15137;
    private const int Fix1961570560 = 16069;
    private const int Fix2053119869 = 16819;
    private const int Fix2562915447 = 20995;
    private const int Fix3072711026 = 25172;

    /// <summary>
    /// Transforms one 8x8 block of quantized coefficients (natural order) with its quantization table (natural order)
    /// and writes the 8x8 samples to <paramref name="output"/> at <paramref name="offset"/> with row pitch <paramref name="stride"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Transform(ReadOnlySpan<short> coefficients, ReadOnlySpan<ushort> quantization, Span<byte> output, int offset, int stride)
    {
        Span<int> workspace = stackalloc int[64];
        for (int column = 0; column < 8; column++)
        {
            TransformColumn(coefficients, quantization, workspace, column);
        }

        for (int row = 0; row < 8; row++)
        {
            TransformRow(workspace.Slice(row * 8, 8), output.Slice(offset + (row * stride), 8));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Dequantize(ReadOnlySpan<short> coefficients, ReadOnlySpan<ushort> quantization, int index)
    {
        return coefficients[index] * quantization[index];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Descale(int value, int bits)
    {
        return (value + (1 << (bits - 1))) >> bits;
    }

    /// <summary>libjpeg's IDCT range limit: the low 10 bits as a signed value, recentered by +128 and clamped.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte RangeLimit(int value)
    {
        int wrapped = ((value & 1023) ^ 512) - 512 + 128;
        return (byte)Math.Clamp(wrapped, 0, 255);
    }

    private static void TransformColumn(ReadOnlySpan<short> coefficients, ReadOnlySpan<ushort> quantization, Span<int> workspace, int column)
    {
        bool acZero = coefficients[8 + column] == 0
            && coefficients[16 + column] == 0
            && coefficients[24 + column] == 0
            && coefficients[32 + column] == 0
            && coefficients[40 + column] == 0
            && coefficients[48 + column] == 0
            && coefficients[56 + column] == 0;
        if (acZero)
        {
            int dc = Dequantize(coefficients, quantization, column) << Pass1Bits;
            for (int row = 0; row < 8; row++)
            {
                workspace[(row * 8) + column] = dc;
            }

            return;
        }

        int z2 = Dequantize(coefficients, quantization, 16 + column);
        int z3 = Dequantize(coefficients, quantization, 48 + column);
        int z1 = (z2 + z3) * Fix0541196100;
        int tmp2 = z1 + (z3 * -Fix1847759065);
        int tmp3 = z1 + (z2 * Fix0765366865);

        z2 = Dequantize(coefficients, quantization, column);
        z3 = Dequantize(coefficients, quantization, 32 + column);
        int tmp0 = (z2 + z3) << ConstBits;
        int tmp1 = (z2 - z3) << ConstBits;

        int tmp10 = tmp0 + tmp3;
        int tmp13 = tmp0 - tmp3;
        int tmp11 = tmp1 + tmp2;
        int tmp12 = tmp1 - tmp2;

        (int odd0, int odd1, int odd2, int odd3) = OddPart(
            Dequantize(coefficients, quantization, 56 + column),
            Dequantize(coefficients, quantization, 40 + column),
            Dequantize(coefficients, quantization, 24 + column),
            Dequantize(coefficients, quantization, 8 + column));

        const int shift = ConstBits - Pass1Bits;
        workspace[column] = Descale(tmp10 + odd3, shift);
        workspace[56 + column] = Descale(tmp10 - odd3, shift);
        workspace[8 + column] = Descale(tmp11 + odd2, shift);
        workspace[48 + column] = Descale(tmp11 - odd2, shift);
        workspace[16 + column] = Descale(tmp12 + odd1, shift);
        workspace[40 + column] = Descale(tmp12 - odd1, shift);
        workspace[24 + column] = Descale(tmp13 + odd0, shift);
        workspace[32 + column] = Descale(tmp13 - odd0, shift);
    }

    private static void TransformRow(ReadOnlySpan<int> row, Span<byte> output)
    {
        const int shift = ConstBits + Pass1Bits + 3;
        if (row[1] == 0 && row[2] == 0 && row[3] == 0 && row[4] == 0 && row[5] == 0 && row[6] == 0 && row[7] == 0)
        {
            byte flat = RangeLimit(Descale(row[0], Pass1Bits + 3));
            output.Fill(flat);
            return;
        }

        int z2 = row[2];
        int z3 = row[6];
        int z1 = (z2 + z3) * Fix0541196100;
        int tmp2 = z1 + (z3 * -Fix1847759065);
        int tmp3 = z1 + (z2 * Fix0765366865);

        int tmp0 = (row[0] + row[4]) << ConstBits;
        int tmp1 = (row[0] - row[4]) << ConstBits;

        int tmp10 = tmp0 + tmp3;
        int tmp13 = tmp0 - tmp3;
        int tmp11 = tmp1 + tmp2;
        int tmp12 = tmp1 - tmp2;

        (int odd0, int odd1, int odd2, int odd3) = OddPart(row[7], row[5], row[3], row[1]);

        output[0] = RangeLimit(Descale(tmp10 + odd3, shift));
        output[7] = RangeLimit(Descale(tmp10 - odd3, shift));
        output[1] = RangeLimit(Descale(tmp11 + odd2, shift));
        output[6] = RangeLimit(Descale(tmp11 - odd2, shift));
        output[2] = RangeLimit(Descale(tmp12 + odd1, shift));
        output[5] = RangeLimit(Descale(tmp12 - odd1, shift));
        output[3] = RangeLimit(Descale(tmp13 + odd0, shift));
        output[4] = RangeLimit(Descale(tmp13 - odd0, shift));
    }

    /// <summary>The odd part of the 8-point IDCT; inputs are the terms 7, 5, 3 and 1, outputs tmp0..tmp3 of jidctint.c.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (int Tmp0, int Tmp1, int Tmp2, int Tmp3) OddPart(int tmp0, int tmp1, int tmp2, int tmp3)
    {
        int z1 = tmp0 + tmp3;
        int z2 = tmp1 + tmp2;
        int z3 = tmp0 + tmp2;
        int z4 = tmp1 + tmp3;
        int z5 = (z3 + z4) * Fix1175875602;

        tmp0 *= Fix0298631336;
        tmp1 *= Fix2053119869;
        tmp2 *= Fix3072711026;
        tmp3 *= Fix1501321110;
        z1 *= -Fix0899976223;
        z2 *= -Fix2562915447;
        z3 *= -Fix1961570560;
        z4 *= -Fix0390180644;

        z3 += z5;
        z4 += z5;

        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;
        return (tmp0, tmp1, tmp2, tmp3);
    }
}
