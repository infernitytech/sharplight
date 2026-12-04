using Sharplight.Vision;

namespace Sharplight.Native;

/// <summary>
/// <c>sharplight_image</c> across the boundary (#1487): reads an image argument into an <see cref="RgbImage"/> (copied, any of the
/// <c>SHARPLIGHT_PIXEL_*</c> formats) and writes images of results into a <see cref="NativeBlock"/> (tightly packed rows).
/// </summary>
internal static unsafe class NativeImages
{
    /// <summary><c>SHARPLIGHT_PIXEL_*</c>.</summary>
    public const int Rgb8 = 0;
    public const int Rgba8 = 1;
    public const int Bgra8 = 2;
    public const int Gray8 = 3;

    /// <summary>Width and height at most: a garbage size must not read through the host's memory.</summary>
    public const int MaxSide = 1 << 15;

    /// <summary>Pixels of one image at most (e.g. 16384 x 16384).</summary>
    public const long MaxPixels = 1L << 28;

    /// <summary>Bytes per pixel of a format.</summary>
    public static int BytesPerPixel(int format) => format switch
    {
        Rgb8 => 3,
        Rgba8 or Bgra8 => 4,
        Gray8 => 1,
        _ => throw NativeApiException.InvalidArgument($"format {format} is not a SHARPLIGHT_PIXEL_* format."),
    };

    /// <summary>Checks and copies an image argument as 8-bit RGB.</summary>
    /// <param name="image">The <c>sharplight_image</c>.</param>
    /// <param name="name">The argument's name, for errors.</param>
    public static RgbImage Read(void* image, string name)
    {
        var read = ReadStruct(image, name);
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument($"{name}.reserved is not 0.");
        }

        if (read.Width is <= 0 or > MaxSide || read.Height is <= 0 or > MaxSide || (long)read.Width * read.Height > MaxPixels)
        {
            throw NativeApiException.InvalidArgument($"{name} is {read.Width} x {read.Height} pixels; each side must be 1..{MaxSide}, at most {MaxPixels} pixels.");
        }

        int bytesPerPixel;
        try
        {
            bytesPerPixel = BytesPerPixel(read.Format);
        }
        catch (NativeApiException)
        {
            throw NativeApiException.InvalidArgument($"{name}.format {read.Format} is not a SHARPLIGHT_PIXEL_* format.");
        }

        int row = read.Width * bytesPerPixel;
        int stride = read.Stride == 0 ? row : read.Stride;
        if (stride < row)
        {
            throw NativeApiException.InvalidArgument($"{name}.stride {read.Stride} is less than width * bytes per pixel ({row}).");
        }

        if (read.Pixels == null)
        {
            throw NativeApiException.InvalidArgument($"{name}.pixels is NULL.");
        }

        var rgb = new byte[checked(read.Width * read.Height * 3)];
        for (int y = 0; y < read.Height; y++)
        {
            var source = new ReadOnlySpan<byte>(read.Pixels + ((long)y * stride), row);
            var target = rgb.AsSpan(y * read.Width * 3, read.Width * 3);
            switch (read.Format)
            {
                case Rgb8:
                    source.CopyTo(target);
                    break;
                case Rgba8:
                    for (int x = 0; x < read.Width; x++)
                    {
                        target[x * 3] = source[x * 4];
                        target[(x * 3) + 1] = source[(x * 4) + 1];
                        target[(x * 3) + 2] = source[(x * 4) + 2];
                    }

                    break;
                case Bgra8:
                    for (int x = 0; x < read.Width; x++)
                    {
                        target[x * 3] = source[(x * 4) + 2];
                        target[(x * 3) + 1] = source[(x * 4) + 1];
                        target[(x * 3) + 2] = source[x * 4];
                    }

                    break;
                default:
                    for (int x = 0; x < read.Width; x++)
                    {
                        target[x * 3] = target[(x * 3) + 1] = target[(x * 3) + 2] = source[x];
                    }

                    break;
            }
        }

        return new RgbImage(read.Width, read.Height, rgb);
    }

    /// <summary>Reserves the pixels of a <paramref name="width"/> x <paramref name="height"/> image of <paramref name="format"/> in a result.</summary>
    public static int Reserve(NativeBlock block, int width, int height, int format)
        => block.ReserveOutput<byte>(checked(width * height * BytesPerPixel(format)));

    /// <summary>
    /// Copies <paramref name="pixels"/> (tightly packed rows) into the room reserved at <paramref name="offset"/>; returns the image struct. With
    /// <paramref name="fill"/> false the caller writes the pixels itself (through <see cref="NativeImage.Pixels"/>) and <paramref name="pixels"/> is empty.
    /// </summary>
    public static NativeImage Put(NativeBlock block, int offset, int width, int height, int format, ReadOnlySpan<byte> pixels, bool fill = true)
    {
        int size = checked(width * height * BytesPerPixel(format));
        if (fill && pixels.Length != size)
        {
            throw new InvalidOperationException($"The image has {pixels.Length} bytes, not {size} ({width} x {height}, format {format}).");
        }

        var target = block.At<byte>(offset);
        if (target != null && fill)
        {
            pixels.CopyTo(new Span<byte>(target, size));
        }

        return new NativeImage
        {
            StructSize = (uint)sizeof(NativeImage),
            Width = width,
            Height = height,
            Stride = width * BytesPerPixel(format),
            Format = format,
            Pixels = target,
        };
    }

    /// <summary>Reserves the pixels of an RGB image of a result.</summary>
    public static int Reserve(NativeBlock block, RgbImage image) => Reserve(block, image.Width, image.Height, Rgb8);

    /// <summary>Copies an RGB image into the room reserved at <paramref name="offset"/>.</summary>
    public static NativeImage Put(NativeBlock block, int offset, RgbImage image)
        => Put(block, offset, image.Width, image.Height, Rgb8, image.Rgb.Span);

    private static NativeImage ReadStruct(void* image, string name)
    {
        if (image == null)
        {
            throw NativeApiException.InvalidArgument($"{name} is NULL.");
        }

        // A newer header may append fields: they must be 0. 1 MiB at most: a garbage size must not read through the host's memory.
        uint size = *(uint*)image;
        if (size < sizeof(NativeImage) || size > 1 << 20)
        {
            throw NativeApiException.InvalidArgument($"{name}.struct_size {size} is not valid (sizeof(sharplight_image) is {sizeof(NativeImage)}).");
        }

        var bytes = new ReadOnlySpan<byte>(image, (int)size);
        if (bytes[sizeof(NativeImage)..].ContainsAnyExcept((byte)0))
        {
            throw NativeApiException.InvalidArgument($"{name} has fields this library (Sharplight {NativeVersion.Text}) does not know; it is older than the host's header.");
        }

        return *(NativeImage*)image;
    }
}
