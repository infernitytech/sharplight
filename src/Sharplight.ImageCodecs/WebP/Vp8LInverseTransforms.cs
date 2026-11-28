namespace Sharplight.ImageCodecs.WebP;

/// <summary>Inverses of the VP8L transforms (RFC 9649 section 4) on ARGB pixels.</summary>
internal static class Vp8LInverseTransforms
{
    /// <summary>Applies the inverse of <paramref name="transform"/> to an image of <paramref name="height"/> rows; returns the output pixels.</summary>
    public static uint[] Apply(Vp8LTransform transform, uint[] pixels, int height)
    {
        switch (transform.Type)
        {
            case Vp8LTransformType.Predictor:
                Predict(transform, pixels, height);
                return pixels;
            case Vp8LTransformType.CrossColor:
                CrossColor(transform, pixels, height);
                return pixels;
            case Vp8LTransformType.SubtractGreen:
                AddGreen(pixels);
                return pixels;
            default:
                return ExpandColorIndices(transform, pixels, height);
        }
    }

    /// <summary>Adds per-channel (mod 256) two ARGB pixels.</summary>
    public static uint AddPixels(uint a, uint b)
    {
        uint alphaGreen = (a & 0xff00ff00u) + (b & 0xff00ff00u);
        uint redBlue = (a & 0x00ff00ffu) + (b & 0x00ff00ffu);
        return (alphaGreen & 0xff00ff00u) | (redBlue & 0x00ff00ffu);
    }

    private static void Predict(Vp8LTransform transform, uint[] pixels, int height)
    {
        int width = transform.Width;
        int blocksPerRow = SubSampleSize(width, transform.Bits);
        pixels[0] = AddPixels(pixels[0], 0xff000000u);
        for (int x = 1; x < width; x++)
        {
            pixels[x] = AddPixels(pixels[x], pixels[x - 1]);
        }

        for (int y = 1; y < height; y++)
        {
            int row = y * width;
            int blockRow = (y >> transform.Bits) * blocksPerRow;
            pixels[row] = AddPixels(pixels[row], pixels[row - width]);
            for (int x = 1; x < width; x++)
            {
                int mode = (int)((transform.Data[blockRow + (x >> transform.Bits)] >> 8) & 0xf);
                int i = row + x;
                pixels[i] = AddPixels(pixels[i], Prediction(mode, pixels, i, width));
            }
        }
    }

    private static uint Prediction(int mode, uint[] pixels, int i, int width)
    {
        uint left = pixels[i - 1];
        uint top = pixels[i - width];
        uint topRight = pixels[i - width + 1];
        uint topLeft = pixels[i - width - 1];
        return mode switch
        {
            1 => left,
            2 => top,
            3 => topRight,
            4 => topLeft,
            5 => Average(Average(left, topRight), top),
            6 => Average(left, topLeft),
            7 => Average(left, top),
            8 => Average(topLeft, top),
            9 => Average(top, topRight),
            10 => Average(Average(left, topLeft), Average(top, topRight)),
            11 => Select(top, left, topLeft),
            12 => ClampedAddSubtractFull(left, top, topLeft),
            13 => ClampedAddSubtractHalf(Average(left, top), topLeft),
            _ => 0xff000000u,
        };
    }

    private static uint Average(uint a, uint b) => (((a ^ b) & 0xfefefefeu) >> 1) + (a & b);

    /// <summary>Picks <paramref name="top"/> or <paramref name="left"/>, whichever is closer to the gradient estimate L + T - TL.</summary>
    private static uint Select(uint top, uint left, uint topLeft)
    {
        int score = 0;
        for (int shift = 0; shift < 32; shift += 8)
        {
            int t = (int)((top >> shift) & 0xff);
            int l = (int)((left >> shift) & 0xff);
            int tl = (int)((topLeft >> shift) & 0xff);
            score += Math.Abs(l - tl) - Math.Abs(t - tl);
        }

        return score <= 0 ? top : left;
    }

    private static uint ClampedAddSubtractFull(uint a, uint b, uint c)
    {
        uint result = 0;
        for (int shift = 0; shift < 32; shift += 8)
        {
            int v = (int)((a >> shift) & 0xff) + (int)((b >> shift) & 0xff) - (int)((c >> shift) & 0xff);
            result |= (uint)Math.Clamp(v, 0, 255) << shift;
        }

        return result;
    }

    private static uint ClampedAddSubtractHalf(uint a, uint b)
    {
        uint result = 0;
        for (int shift = 0; shift < 32; shift += 8)
        {
            int ca = (int)((a >> shift) & 0xff);
            int cb = (int)((b >> shift) & 0xff);
            int v = ca + (ca - cb) / 2;
            result |= (uint)Math.Clamp(v, 0, 255) << shift;
        }

        return result;
    }

    private static void CrossColor(Vp8LTransform transform, uint[] pixels, int height)
    {
        int width = transform.Width;
        int blocksPerRow = SubSampleSize(width, transform.Bits);
        for (int y = 0; y < height; y++)
        {
            int blockRow = (y >> transform.Bits) * blocksPerRow;
            for (int x = 0; x < width; x++)
            {
                uint multipliers = transform.Data[blockRow + (x >> transform.Bits)];
                sbyte greenToRed = (sbyte)(multipliers & 0xff);
                sbyte greenToBlue = (sbyte)((multipliers >> 8) & 0xff);
                sbyte redToBlue = (sbyte)((multipliers >> 16) & 0xff);
                int i = y * width + x;
                uint argb = pixels[i];
                sbyte green = (sbyte)(argb >> 8);
                int red = (int)((argb >> 16) & 0xff);
                int blue = (int)(argb & 0xff);
                red = (red + ColorDelta(greenToRed, green)) & 0xff;
                blue += ColorDelta(greenToBlue, green);
                blue = (blue + ColorDelta(redToBlue, (sbyte)red)) & 0xff;
                pixels[i] = (argb & 0xff00ff00u) | ((uint)red << 16) | (uint)blue;
            }
        }
    }

    private static int ColorDelta(sbyte multiplier, sbyte color) => (multiplier * color) >> 5;

    private static void AddGreen(uint[] pixels)
    {
        for (int i = 0; i < pixels.Length; i++)
        {
            uint argb = pixels[i];
            uint green = (argb >> 8) & 0xff;
            uint redBlue = ((argb & 0x00ff00ffu) + ((green << 16) | green)) & 0x00ff00ffu;
            pixels[i] = (argb & 0xff00ff00u) | redBlue;
        }
    }

    private static uint[] ExpandColorIndices(Vp8LTransform transform, uint[] packed, int height)
    {
        int width = transform.Width;
        int bits = transform.Bits;
        int packedWidth = SubSampleSize(width, bits);
        int bitsPerIndex = 8 >> bits;
        int perPixelMask = (1 << bits) - 1;
        uint indexMask = (1u << bitsPerIndex) - 1;
        uint[] palette = transform.Data;
        uint[] output = new uint[width * height];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                uint green = (packed[y * packedWidth + (x >> bits)] >> 8) & 0xff;
                uint index = (green >> ((x & perPixelMask) * bitsPerIndex)) & indexMask;
                output[y * width + x] = palette[index];
            }
        }

        return output;
    }

    /// <summary>Number of blocks of 2^<paramref name="bits"/> covering <paramref name="size"/>.</summary>
    public static int SubSampleSize(int size, int bits) => (size + (1 << bits) - 1) >> bits;
}
