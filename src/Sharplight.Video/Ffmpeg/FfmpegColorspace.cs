using FFmpeg.AutoGen;

namespace Sharplight.Video.Ffmpeg;

/// <summary>Colorspace helpers for the swscale conversions.</summary>
internal static unsafe class FfmpegColorspace
{
    /// <summary>The four swscale coefficients of <paramref name="colorspace"/> (an <c>SWS_CS_*</c> value).</summary>
    /// <param name="colorspace">The <c>SWS_CS_*</c> colorspace.</param>
    /// <returns>The coefficient table, copied into a managed array.</returns>
    public static int_array4 Coefficients(int colorspace)
    {
        int* table = ffmpeg.sws_getCoefficients(colorspace);
        var result = new int_array4();
        for (uint i = 0; i < 4; i++)
        {
            result[i] = table[i];
        }

        return result;
    }
}
