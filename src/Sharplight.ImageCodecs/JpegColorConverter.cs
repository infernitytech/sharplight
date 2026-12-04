using System.Runtime.CompilerServices;

namespace Sharplight.ImageCodecs;

/// <summary>YCbCr to RGB conversion with libjpeg's fixed-point tables (jdcolor.c <c>ycc_rgb_convert</c>, SCALEBITS 16).</summary>
internal static class JpegColorConverter
{
    private const int ScaleBits = 16;
    private const int OneHalf = 1 << (ScaleBits - 1);

    private static readonly int[] CrToRed = BuildTable(x => ((Fix(1.40200) * x) + OneHalf) >> ScaleBits);
    private static readonly int[] CbToBlue = BuildTable(x => ((Fix(1.77200) * x) + OneHalf) >> ScaleBits);
    private static readonly int[] CrToGreen = BuildTable(x => -Fix(0.71414) * x);
    private static readonly int[] CbToGreen = BuildTable(x => (-Fix(0.34414) * x) + OneHalf);

    /// <summary>Converts full-size Y, Cb and Cr planes to interleaved RGB.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static PooledBuffer<byte> YCbCrToRgb(byte[] luma, byte[] blue, byte[] red)
    {
        var buffer = BufferPool.Shared.Rent<byte>(luma.Length * 3);
        var rgb = buffer.Span;
        for (int i = 0; i < luma.Length; i++)
        {
            int y = luma[i];
            int cb = blue[i];
            int cr = red[i];
            rgb[3 * i] = Clamp(y + CrToRed[cr]);
            rgb[(3 * i) + 1] = Clamp(y + ((CbToGreen[cb] + CrToGreen[cr]) >> ScaleBits));
            rgb[(3 * i) + 2] = Clamp(y + CbToBlue[cb]);
        }

        return buffer;
    }

    /// <summary>Tabulates <paramref name="entry"/> for every sample value, centered at 128 as libjpeg does.</summary>
    private static int[] BuildTable(Func<int, int> entry)
    {
        var table = new int[256];
        for (int i = 0; i < 256; i++)
        {
            table[i] = entry(i - 128);
        }

        return table;
    }

    private static int Fix(double value)
    {
        return (int)((value * (1 << ScaleBits)) + 0.5);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte Clamp(int value)
    {
        return (byte)Math.Clamp(value, 0, 255);
    }
}
