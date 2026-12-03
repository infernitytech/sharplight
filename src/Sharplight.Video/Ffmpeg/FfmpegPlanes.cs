using FFmpeg.AutoGen;

namespace Sharplight.Video.Ffmpeg;

/// <summary>
/// Plane pointer and stride arrays for <c>sws_scale</c>, always <see cref="Count"/> entries long, and the <c>sws_scale</c> call itself (#1185).
/// </summary>
/// <remarks>
/// <para>
/// <see cref="Scale"/> calls <c>sws_scale</c> through an unmanaged function pointer with pinned arrays, never through FFmpeg.AutoGen's
/// <c>ffmpeg.sws_scale</c>: that binding is a delegate taking <c>byte*[]</c>, and the .NET 11 rc.3 delegate marshaller passes pointer-element arrays
/// wrongly (garbage after element 0, nothing copied back), which gave "bad src/dst image pointers", black frames and segfaults. .NET 11.0.0 GA
/// marshals them correctly; the function pointer works on both.
/// </para>
/// <para>
/// FFmpeg reads four planes of every image argument (<c>check_image_pointers</c>, then a 4-pointer copy), so shorter arrays would be read past
/// their end. A frame's planes are read through the frame's address rather than FFmpeg.AutoGen's implicit <c>byte_ptrArray8</c> /
/// <c>int_array8</c> to array conversions, which copy the struct by value and then read <c>&amp;_0</c> as an array.
/// </para>
/// </remarks>
internal static unsafe class FfmpegPlanes
{
    /// <summary>Entries of every plane and stride array FFmpeg reads.</summary>
    public const int Count = 4;

    private static delegate* unmanaged[Cdecl]<SwsContext*, byte**, int*, int, int, byte**, int*, int> s_scale;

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

    /// <summary><c>sws_scale</c> of one slice, with the arrays pinned and passed as plain pointers.</summary>
    /// <param name="context">The scaler.</param>
    /// <param name="source">The source planes (<see cref="Count"/> entries).</param>
    /// <param name="sourceStrides">The source line sizes (<see cref="Count"/> entries).</param>
    /// <param name="sliceY">The first source row of the slice.</param>
    /// <param name="sliceHeight">The rows of the slice.</param>
    /// <param name="destination">The destination planes (<see cref="Count"/> entries).</param>
    /// <param name="destinationStrides">The destination line sizes (<see cref="Count"/> entries).</param>
    /// <returns>The height of the output slice, or a negative FFmpeg error.</returns>
    /// <exception cref="ArgumentException">An array has fewer than <see cref="Count"/> entries.</exception>
    public static int Scale(SwsContext* context, byte*[] source, int[] sourceStrides, int sliceY, int sliceHeight, byte*[] destination, int[] destinationStrides)
    {
        if (source.Length < Count || sourceStrides.Length < Count || destination.Length < Count || destinationStrides.Length < Count)
        {
            throw new ArgumentException($"sws_scale reads {Count} planes and strides of each image.");
        }

        if (s_scale == null)
        {
            s_scale = (delegate* unmanaged[Cdecl]<SwsContext*, byte**, int*, int, int, byte**, int*, int>)FfmpegLoader.Export("swscale", "sws_scale");
        }

        fixed (byte** sourcePlanes = source)
        fixed (int* sourceLines = sourceStrides)
        fixed (byte** destinationPlanes = destination)
        fixed (int* destinationLines = destinationStrides)
        {
            return s_scale(context, sourcePlanes, sourceLines, sliceY, sliceHeight, destinationPlanes, destinationLines);
        }
    }
}
