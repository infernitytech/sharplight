namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// VP8 intra predictors (RFC 6386 sections 12.2 and 12.3). Blocks are predicted in place in a work buffer whose row above
/// (including the above-left and, for 4x4 blocks, four above-right pixels) and left column are already filled in.
/// </summary>
internal static class Vp8Predictor
{
    /// <summary>Predicts a 16x16 luma or 8x8 chroma block of <paramref name="size"/> pixels.</summary>
    /// <param name="buffer">Work buffer.</param>
    /// <param name="position">Index of the block's top-left pixel.</param>
    /// <param name="stride">Row stride of the buffer.</param>
    /// <param name="size">16 or 8.</param>
    /// <param name="mode">DC, TM, V or H.</param>
    /// <param name="hasTop">Whether a macroblock row exists above (DC prediction only).</param>
    /// <param name="hasLeft">Whether a macroblock exists to the left (DC prediction only).</param>
    public static void PredictBlock(byte[] buffer, int position, int stride, int size, Vp8PredictionMode mode, bool hasTop, bool hasLeft)
    {
        switch (mode)
        {
            case Vp8PredictionMode.Dc:
                Fill(buffer, position, stride, size, DcValue(buffer, position, stride, size, hasTop, hasLeft));
                break;
            case Vp8PredictionMode.TrueMotion:
                TrueMotion(buffer, position, stride, size);
                break;
            case Vp8PredictionMode.Vertical:
                for (int y = 0; y < size; y++)
                {
                    Array.Copy(buffer, position - stride, buffer, position + y * stride, size);
                }

                break;
            case Vp8PredictionMode.Horizontal:
                for (int y = 0; y < size; y++)
                {
                    int row = position + y * stride;
                    buffer.AsSpan(row, size).Fill(buffer[row - 1]);
                }

                break;
            default:
                throw new InvalidDataException($"Invalid VP8 macroblock prediction mode {mode}.");
        }
    }

    /// <summary>Predicts a 4x4 luma sub-block.</summary>
    public static void PredictSubblock(byte[] b, int p, int s, Vp8PredictionMode mode)
    {
        int top = p - s;
        int x = b[top - 1];
        int a0 = b[top];
        int a1 = b[top + 1];
        int a2 = b[top + 2];
        int a3 = b[top + 3];
        int a4 = b[top + 4];
        int a5 = b[top + 5];
        int a6 = b[top + 6];
        int a7 = b[top + 7];
        int l0 = b[p - 1];
        int l1 = b[p + s - 1];
        int l2 = b[p + 2 * s - 1];
        int l3 = b[p + 3 * s - 1];
        switch (mode)
        {
            case Vp8PredictionMode.Dc:
                Fill(b, p, s, 4, (a0 + a1 + a2 + a3 + l0 + l1 + l2 + l3 + 4) >> 3);
                break;
            case Vp8PredictionMode.TrueMotion:
                TrueMotion(b, p, s, 4);
                break;
            case Vp8PredictionMode.Vertical:
                for (int row = 0; row < 4; row++)
                {
                    Row(b, p + row * s, Avg3(x, a0, a1), Avg3(a0, a1, a2), Avg3(a1, a2, a3), Avg3(a2, a3, a4));
                }

                break;
            case Vp8PredictionMode.Horizontal:
                Row(b, p, Avg3(x, l0, l1));
                Row(b, p + s, Avg3(l0, l1, l2));
                Row(b, p + 2 * s, Avg3(l1, l2, l3));
                Row(b, p + 3 * s, Avg3(l2, l3, l3));
                break;
            case Vp8PredictionMode.DownRight:
                Row(b, p, Avg3(l0, x, a0), Avg3(x, a0, a1), Avg3(a0, a1, a2), Avg3(a1, a2, a3));
                Row(b, p + s, Avg3(l1, l0, x), Avg3(l0, x, a0), Avg3(x, a0, a1), Avg3(a0, a1, a2));
                Row(b, p + 2 * s, Avg3(l2, l1, l0), Avg3(l1, l0, x), Avg3(l0, x, a0), Avg3(x, a0, a1));
                Row(b, p + 3 * s, Avg3(l3, l2, l1), Avg3(l2, l1, l0), Avg3(l1, l0, x), Avg3(l0, x, a0));
                break;
            case Vp8PredictionMode.VerticalRight:
                Row(b, p, Avg2(x, a0), Avg2(a0, a1), Avg2(a1, a2), Avg2(a2, a3));
                Row(b, p + s, Avg3(l0, x, a0), Avg3(x, a0, a1), Avg3(a0, a1, a2), Avg3(a1, a2, a3));
                Row(b, p + 2 * s, Avg3(l1, l0, x), Avg2(x, a0), Avg2(a0, a1), Avg2(a1, a2));
                Row(b, p + 3 * s, Avg3(l2, l1, l0), Avg3(l0, x, a0), Avg3(x, a0, a1), Avg3(a0, a1, a2));
                break;
            case Vp8PredictionMode.DownLeft:
                Row(b, p, Avg3(a0, a1, a2), Avg3(a1, a2, a3), Avg3(a2, a3, a4), Avg3(a3, a4, a5));
                Row(b, p + s, Avg3(a1, a2, a3), Avg3(a2, a3, a4), Avg3(a3, a4, a5), Avg3(a4, a5, a6));
                Row(b, p + 2 * s, Avg3(a2, a3, a4), Avg3(a3, a4, a5), Avg3(a4, a5, a6), Avg3(a5, a6, a7));
                Row(b, p + 3 * s, Avg3(a3, a4, a5), Avg3(a4, a5, a6), Avg3(a5, a6, a7), Avg3(a6, a7, a7));
                break;
            case Vp8PredictionMode.VerticalLeft:
                Row(b, p, Avg2(a0, a1), Avg2(a1, a2), Avg2(a2, a3), Avg2(a3, a4));
                Row(b, p + s, Avg3(a0, a1, a2), Avg3(a1, a2, a3), Avg3(a2, a3, a4), Avg3(a3, a4, a5));
                Row(b, p + 2 * s, Avg2(a1, a2), Avg2(a2, a3), Avg2(a3, a4), Avg3(a4, a5, a6));
                Row(b, p + 3 * s, Avg3(a1, a2, a3), Avg3(a2, a3, a4), Avg3(a3, a4, a5), Avg3(a5, a6, a7));
                break;
            case Vp8PredictionMode.HorizontalDown:
                Row(b, p, Avg2(l0, x), Avg3(l0, x, a0), Avg3(x, a0, a1), Avg3(a0, a1, a2));
                Row(b, p + s, Avg2(l1, l0), Avg3(l1, l0, x), Avg2(l0, x), Avg3(l0, x, a0));
                Row(b, p + 2 * s, Avg2(l2, l1), Avg3(l2, l1, l0), Avg2(l1, l0), Avg3(l1, l0, x));
                Row(b, p + 3 * s, Avg2(l3, l2), Avg3(l3, l2, l1), Avg2(l2, l1), Avg3(l2, l1, l0));
                break;
            case Vp8PredictionMode.HorizontalUp:
                Row(b, p, Avg2(l0, l1), Avg3(l0, l1, l2), Avg2(l1, l2), Avg3(l1, l2, l3));
                Row(b, p + s, Avg2(l1, l2), Avg3(l1, l2, l3), Avg2(l2, l3), Avg3(l2, l3, l3));
                Row(b, p + 2 * s, Avg2(l2, l3), Avg3(l2, l3, l3), l3, l3);
                Row(b, p + 3 * s, l3);
                break;
            default:
                throw new InvalidDataException($"Invalid VP8 sub-block prediction mode {mode}.");
        }
    }

    private static int DcValue(byte[] buffer, int position, int stride, int size, bool hasTop, bool hasLeft)
    {
        int shift = size == 16 ? 4 : 3;
        int top = 0;
        int left = 0;
        for (int i = 0; i < size; i++)
        {
            top += buffer[position - stride + i];
            left += buffer[position + i * stride - 1];
        }

        if (hasTop && hasLeft)
        {
            return (top + left + size) >> (shift + 1);
        }

        if (hasTop)
        {
            return (top + (size >> 1)) >> shift;
        }

        if (hasLeft)
        {
            return (left + (size >> 1)) >> shift;
        }

        return 0x80;
    }

    private static void TrueMotion(byte[] buffer, int position, int stride, int size)
    {
        int topLeft = buffer[position - stride - 1];
        for (int y = 0; y < size; y++)
        {
            int row = position + y * stride;
            int left = buffer[row - 1] - topLeft;
            for (int x = 0; x < size; x++)
            {
                int v = buffer[position - stride + x] + left;
                buffer[row + x] = (byte)(v < 0 ? 0 : v > 255 ? 255 : v);
            }
        }
    }

    private static void Fill(byte[] buffer, int position, int stride, int size, int value)
    {
        for (int y = 0; y < size; y++)
        {
            buffer.AsSpan(position + y * stride, size).Fill((byte)value);
        }
    }

    private static void Row(byte[] b, int p, int v0, int v1, int v2, int v3)
    {
        b[p] = (byte)v0;
        b[p + 1] = (byte)v1;
        b[p + 2] = (byte)v2;
        b[p + 3] = (byte)v3;
    }

    private static void Row(byte[] b, int p, int v) => Row(b, p, v, v, v, v);

    private static int Avg2(int a, int b) => (a + b + 1) >> 1;

    private static int Avg3(int a, int b, int c) => (a + 2 * b + c + 2) >> 2;
}
