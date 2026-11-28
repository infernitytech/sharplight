namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// YUV 4:2:0 to RGB conversion as libwebp's default decode does it: "fancy" upsampling of the chroma planes (9-3-3-1 bilinear
/// weights, computed in two rounding stages along the diagonals) followed by its 14-bit fixed-point BT.601 conversion.
/// </summary>
internal static class Vp8YuvToRgb
{
    /// <summary>Converts the visible <paramref name="width"/> x <paramref name="height"/> area to interleaved RGB.</summary>
    public static byte[] Convert(byte[] luma, int lumaStride, byte[] u, byte[] v, int chromaStride, int width, int height)
    {
        byte[] rgb = new byte[width * height * 3];
        int chromaRows = (height + 1) / 2;
        int[] upsampledU = new int[width];
        int[] upsampledV = new int[width];
        for (int y = 0; y < height; y++)
        {
            int near;
            int far;
            if (y == 0)
            {
                near = 0;
                far = 0;
            }
            else if ((y & 1) == 1)
            {
                near = (y - 1) / 2;
                far = Math.Min((y + 1) / 2, chromaRows - 1);
            }
            else
            {
                near = y / 2;
                far = (y / 2) - 1;
            }

            UpsampleRow(u, near * chromaStride, far * chromaStride, width, upsampledU);
            UpsampleRow(v, near * chromaStride, far * chromaStride, width, upsampledV);
            int lumaRow = y * lumaStride;
            int output = y * width * 3;
            for (int x = 0; x < width; x++)
            {
                int scaledY = MultiplyHigh(luma[lumaRow + x], 19077);
                int cu = upsampledU[x];
                int cv = upsampledV[x];
                rgb[output++] = Clip(scaledY + MultiplyHigh(cv, 26149) - 14234);
                rgb[output++] = Clip(scaledY - MultiplyHigh(cu, 6419) - MultiplyHigh(cv, 13320) + 8708);
                rgb[output++] = Clip(scaledY + MultiplyHigh(cu, 33050) - 17685);
            }
        }

        return rgb;
    }

    /// <summary>Horizontally and vertically interpolates one chroma row; <paramref name="near"/> is the chroma row closer to the luma row.</summary>
    private static void UpsampleRow(byte[] plane, int near, int far, int width, int[] output)
    {
        int nearLeft = plane[near];
        int farLeft = plane[far];
        output[0] = (3 * nearLeft + farLeft + 2) >> 2;
        int lastPair = (width - 1) >> 1;
        for (int k = 1; k <= lastPair; k++)
        {
            int nearRight = plane[near + k];
            int farRight = plane[far + k];
            int sum = nearLeft + nearRight + farLeft + farRight + 8;
            int diagonal12 = (sum + 2 * (nearRight + farLeft)) >> 3;
            int diagonal03 = (sum + 2 * (nearLeft + farRight)) >> 3;
            output[2 * k - 1] = (diagonal12 + nearLeft) >> 1;
            output[2 * k] = (diagonal03 + nearRight) >> 1;
            nearLeft = nearRight;
            farLeft = farRight;
        }

        if ((width & 1) == 0)
        {
            output[width - 1] = (3 * nearLeft + farLeft + 2) >> 2;
        }
    }

    private static int MultiplyHigh(int value, int coefficient) => (value * coefficient) >> 8;

    /// <summary>Converts a 14-bit fixed-point value (6 fractional bits) to 8 bits with clamping.</summary>
    private static byte Clip(int v) => (v & ~16383) == 0 ? (byte)(v >> 6) : v < 0 ? (byte)0 : (byte)255;
}
