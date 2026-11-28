namespace Sharplight.ImageCodecs.WebP;

/// <summary>VP8 inverse transforms (RFC 6386 section 14) in libwebp's integer arithmetic.</summary>
internal static class Vp8Transform
{
    /// <summary>Inverse DCT of the 16 coefficients at <paramref name="offset"/>, added to the 4x4 prediction at <paramref name="position"/> with clamping.</summary>
    public static void InverseDctAdd(short[] coefficients, int offset, byte[] destination, int position, int stride)
    {
        Span<int> columns = stackalloc int[16];
        for (int i = 0; i < 4; i++)
        {
            int c0 = coefficients[offset + i];
            int c4 = coefficients[offset + 4 + i];
            int c8 = coefficients[offset + 8 + i];
            int c12 = coefficients[offset + 12 + i];
            int a = c0 + c8;
            int b = c0 - c8;
            int c = MultiplySin(c4) - MultiplyCos(c12);
            int d = MultiplyCos(c4) + MultiplySin(c12);
            columns[4 * i] = a + d;
            columns[4 * i + 1] = b + c;
            columns[4 * i + 2] = b - c;
            columns[4 * i + 3] = a - d;
        }

        for (int row = 0; row < 4; row++)
        {
            int dc = columns[row] + 4;
            int a = dc + columns[8 + row];
            int b = dc - columns[8 + row];
            int c = MultiplySin(columns[4 + row]) - MultiplyCos(columns[12 + row]);
            int d = MultiplyCos(columns[4 + row]) + MultiplySin(columns[12 + row]);
            int p = position + row * stride;
            destination[p] = ClampAdd(destination[p], (a + d) >> 3);
            destination[p + 1] = ClampAdd(destination[p + 1], (b + c) >> 3);
            destination[p + 2] = ClampAdd(destination[p + 2], (b - c) >> 3);
            destination[p + 3] = ClampAdd(destination[p + 3], (a - d) >> 3);
        }
    }

    /// <summary>Inverse Walsh-Hadamard transform of the second-order block; writes the DC of luma block n to <c>output[16 * n]</c>.</summary>
    public static void InverseWalshHadamard(ReadOnlySpan<short> input, short[] output)
    {
        Span<int> rows = stackalloc int[16];
        for (int i = 0; i < 4; i++)
        {
            int a0 = input[i] + input[12 + i];
            int a1 = input[4 + i] + input[8 + i];
            int a2 = input[4 + i] - input[8 + i];
            int a3 = input[i] - input[12 + i];
            rows[i] = a0 + a1;
            rows[8 + i] = a0 - a1;
            rows[4 + i] = a3 + a2;
            rows[12 + i] = a3 - a2;
        }

        for (int i = 0; i < 4; i++)
        {
            int dc = rows[4 * i] + 3;
            int a0 = dc + rows[4 * i + 3];
            int a1 = rows[4 * i + 1] + rows[4 * i + 2];
            int a2 = rows[4 * i + 1] - rows[4 * i + 2];
            int a3 = dc - rows[4 * i + 3];
            int baseIndex = 64 * i;
            output[baseIndex] = (short)((a0 + a1) >> 3);
            output[baseIndex + 16] = (short)((a3 + a2) >> 3);
            output[baseIndex + 32] = (short)((a0 - a1) >> 3);
            output[baseIndex + 48] = (short)((a3 - a2) >> 3);
        }
    }

    /// <summary>x * sqrt(2) * cos(pi / 8), as <c>x + (x * 20091 &gt;&gt; 16)</c>.</summary>
    private static int MultiplyCos(int x) => ((x * 20091) >> 16) + x;

    /// <summary>x * sqrt(2) * sin(pi / 8), as <c>x * 35468 &gt;&gt; 16</c>.</summary>
    private static int MultiplySin(int x) => (x * 35468) >> 16;

    private static byte ClampAdd(byte pixel, int delta)
    {
        int v = pixel + delta;
        return (byte)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
}
