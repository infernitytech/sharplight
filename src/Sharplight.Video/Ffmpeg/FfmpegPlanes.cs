using FFmpeg.AutoGen;

namespace Sharplight.Video.Ffmpeg;

/// <summary>
/// Plane pointer and stride arrays for <c>sws_scale</c>, always <see cref="Count"/> entries long (#1185).
/// </summary>
/// <remarks>
/// FFmpeg reads four planes of every image argument (<c>check_image_pointers</c>, then a 4-pointer copy), so shorter
/// arrays are read past their end. A frame's planes are read through the frame's address, never through FFmpeg.AutoGen's
/// implicit <c>byte_ptrArray8</c> / <c>int_array8</c> to array conversions: those copy the struct by value and then read
/// <c>&amp;_0</c> as an array, which a JIT that promotes the copy's fields may break (on .NET 11 rc.3 planes 1-3 came out
/// null: "bad src/dst image pointers", black frames, crashes).
/// </remarks>
internal static unsafe class FfmpegPlanes
{
    /// <summary>Entries of every plane and stride array FFmpeg reads.</summary>
    public const int Count = 4;

    /// <summary>The first <see cref="Count"/> plane pointers of <paramref name="frame"/>.</summary>
    public static byte*[] Data(AVFrame* frame)
    {
        byte** data = (byte**)&frame->data;
        return [data[0], data[1], data[2], data[3]];
    }

    /// <summary>The first <see cref="Count"/> line sizes of <paramref name="frame"/>.</summary>
    public static int[] Strides(AVFrame* frame)
    {
        int* linesize = (int*)&frame->linesize;
        return [linesize[0], linesize[1], linesize[2], linesize[3]];
    }

    /// <summary>A plane array of one packed image (planes 1-3 null).</summary>
    public static byte*[] Packed(byte* pixels)
    {
        return [pixels, null, null, null];
    }

    /// <summary>A stride array of one packed image (strides 1-3 zero).</summary>
    public static int[] Packed(int stride)
    {
        return [stride, 0, 0, 0];
    }
}
