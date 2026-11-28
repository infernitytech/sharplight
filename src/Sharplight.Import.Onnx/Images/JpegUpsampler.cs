using System.Runtime.CompilerServices;

namespace Sharplight.Import.Onnx.Images;

/// <summary>
/// Chroma upsampling exactly as libjpeg-turbo's default (fancy) decoder does it (jdsample.c): triangle filters for 2:1
/// horizontal (<c>h2v1_fancy_upsample</c>), 2:1 vertical (<c>h1v2_fancy_upsample</c>) and 2:1 both
/// (<c>h2v2_fancy_upsample</c>), and pixel replication (<c>int_upsample</c>) for other integer ratios.
/// </summary>
internal static class JpegUpsampler
{
    /// <summary>
    /// Upsamples a component plane (<paramref name="width"/> x <paramref name="height"/> valid samples, row pitch
    /// <paramref name="stride"/>) by the integer factors to a dense <paramref name="outWidth"/> x <paramref name="outHeight"/> plane.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static byte[] Upsample(byte[] plane, int stride, int width, int height, int horizontalFactor, int verticalFactor, int outWidth, int outHeight)
    {
        var output = new byte[outWidth * outHeight];
        bool fancyHorizontal = horizontalFactor == 2 && width > 2;
        if (horizontalFactor == 1 && verticalFactor == 1)
        {
            for (int y = 0; y < outHeight; y++)
            {
                plane.AsSpan(y * stride, outWidth).CopyTo(output.AsSpan(y * outWidth));
            }
        }
        else if (horizontalFactor == 2 && verticalFactor == 1 && fancyHorizontal)
        {
            UpsampleH2V1(plane, stride, width, output, outWidth, outHeight);
        }
        else if (horizontalFactor == 1 && verticalFactor == 2)
        {
            UpsampleH1V2(plane, stride, height, output, outWidth, outHeight);
        }
        else if (horizontalFactor == 2 && verticalFactor == 2 && fancyHorizontal)
        {
            UpsampleH2V2(plane, stride, width, height, output, outWidth, outHeight);
        }
        else
        {
            Replicate(plane, stride, horizontalFactor, verticalFactor, output, outWidth, outHeight);
        }

        return output;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void UpsampleH2V1(byte[] plane, int stride, int width, byte[] output, int outWidth, int outHeight)
    {
        var row = new byte[width * 2];
        for (int y = 0; y < outHeight; y++)
        {
            ReadOnlySpan<byte> input = plane.AsSpan(y * stride, width);
            row[0] = input[0];
            row[1] = (byte)(((input[0] * 3) + input[1] + 2) >> 2);
            for (int x = 1; x < width - 1; x++)
            {
                int near = input[x] * 3;
                row[2 * x] = (byte)((near + input[x - 1] + 1) >> 2);
                row[(2 * x) + 1] = (byte)((near + input[x + 1] + 2) >> 2);
            }

            int last = width - 1;
            row[2 * last] = (byte)(((input[last] * 3) + input[last - 1] + 1) >> 2);
            row[(2 * last) + 1] = input[last];
            row.AsSpan(0, outWidth).CopyTo(output.AsSpan(y * outWidth));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void UpsampleH1V2(byte[] plane, int stride, int height, byte[] output, int outWidth, int outHeight)
    {
        for (int y = 0; y < outHeight; y++)
        {
            int inRow = y / 2;
            bool upper = (y & 1) == 0;
            int neighbor = NeighborRow(inRow, upper, height);
            int bias = upper ? 1 : 2;
            ReadOnlySpan<byte> near = plane.AsSpan(inRow * stride, outWidth);
            ReadOnlySpan<byte> far = plane.AsSpan(neighbor * stride, outWidth);
            Span<byte> target = output.AsSpan(y * outWidth, outWidth);
            for (int x = 0; x < outWidth; x++)
            {
                target[x] = (byte)(((near[x] * 3) + far[x] + bias) >> 2);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void UpsampleH2V2(byte[] plane, int stride, int width, int height, byte[] output, int outWidth, int outHeight)
    {
        var columnSums = new int[width];
        var row = new byte[width * 2];
        for (int y = 0; y < outHeight; y++)
        {
            int inRow = y / 2;
            int neighbor = NeighborRow(inRow, (y & 1) == 0, height);
            ReadOnlySpan<byte> near = plane.AsSpan(inRow * stride, width);
            ReadOnlySpan<byte> far = plane.AsSpan(neighbor * stride, width);
            for (int x = 0; x < width; x++)
            {
                columnSums[x] = (near[x] * 3) + far[x];
            }

            row[0] = (byte)(((columnSums[0] * 4) + 8) >> 4);
            row[1] = (byte)(((columnSums[0] * 3) + columnSums[1] + 7) >> 4);
            for (int x = 1; x < width - 1; x++)
            {
                int center = columnSums[x] * 3;
                row[2 * x] = (byte)((center + columnSums[x - 1] + 8) >> 4);
                row[(2 * x) + 1] = (byte)((center + columnSums[x + 1] + 7) >> 4);
            }

            int last = width - 1;
            row[2 * last] = (byte)(((columnSums[last] * 3) + columnSums[last - 1] + 8) >> 4);
            row[(2 * last) + 1] = (byte)(((columnSums[last] * 4) + 7) >> 4);
            row.AsSpan(0, outWidth).CopyTo(output.AsSpan(y * outWidth));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Replicate(byte[] plane, int stride, int horizontalFactor, int verticalFactor, byte[] output, int outWidth, int outHeight)
    {
        for (int y = 0; y < outHeight; y++)
        {
            ReadOnlySpan<byte> input = plane.AsSpan((y / verticalFactor) * stride);
            Span<byte> target = output.AsSpan(y * outWidth, outWidth);
            for (int x = 0; x < outWidth; x++)
            {
                target[x] = input[x / horizontalFactor];
            }
        }
    }

    /// <summary>
    /// The context row for vertical fancy upsampling: the row above for the upper output row, below for the lower one.
    /// At the image top and bottom libjpeg replicates the edge row (jdmainct.c), i.e. the index is clamped.
    /// </summary>
    private static int NeighborRow(int row, bool upper, int height)
    {
        int neighbor = upper ? row - 1 : row + 1;
        return Math.Clamp(neighbor, 0, height - 1);
    }
}
