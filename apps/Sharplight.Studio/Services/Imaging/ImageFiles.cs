using System.Diagnostics.CodeAnalysis;
using Avalonia.Media.Imaging;
using Sharplight.ImageCodecs;
using Sharplight.Imaging;
using Sharplight.Studio.Services.Platform;
using Sharplight.Vision;

namespace Sharplight.Studio.Services.Imaging;

/// <summary>Reads and writes the image files of the vision and image pages: PNG through the engine's codec, other formats through Avalonia's decoders.</summary>
internal static class ImageFiles
{
    private static readonly byte[] s_pngSignature = [0x89, (byte)'P', (byte)'N', (byte)'G'];

    /// <summary>The file extensions the pages accept.</summary>
    public static IReadOnlyList<string> Extensions { get; } = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"];

    /// <summary>The filter of the file picker.</summary>
    public static FileFilter Filter { get; } = new("Images", [.. Extensions.Select(extension => "*" + extension)]);

    /// <summary>Whether the path names a file type the pages read.</summary>
    /// <param name="path">The file.</param>
    public static bool IsImage(string path) => Extensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase);

    /// <summary>Reads an image file as 8-bit RGB (transparency is dropped).</summary>
    /// <param name="path">The file.</param>
    /// <exception cref="InvalidDataException">The file is not an image this machine can decode.</exception>
    public static RgbImage Read(string path) => Read(path, out _);

    /// <summary>Reads an image file as 8-bit RGB and its transparency as a separate plane.</summary>
    /// <param name="path">The file.</param>
    /// <param name="alpha">The opacity of every pixel (<c>Width · Height</c> bytes, 255 opaque), or null when the file has none or every pixel is opaque.</param>
    /// <exception cref="InvalidDataException">The file is not an image this machine can decode.</exception>
    public static RgbImage Read(string path, out byte[]? alpha)
    {
        byte[] bytes;
        try
        {
            bytes = File.ReadAllBytes(path);
        }
        catch (UnauthorizedAccessException error)
        {
            throw new IOException(error.Message, error);
        }

        return Decode(bytes, out alpha);
    }

    /// <summary>Decodes the bytes of an image file as 8-bit RGB.</summary>
    /// <param name="bytes">The file's contents.</param>
    /// <exception cref="InvalidDataException">The data is not an image this machine can decode.</exception>
    public static RgbImage Decode(byte[] bytes) => Decode(bytes, out _);

    /// <summary>Decodes the bytes of an image file as 8-bit RGB and its transparency as a separate plane.</summary>
    /// <param name="bytes">The file's contents.</param>
    /// <param name="alpha">The opacity of every pixel (<c>Width · Height</c> bytes, 255 opaque), or null when the file has none or every pixel is opaque.</param>
    /// <exception cref="InvalidDataException">The data is not an image this machine can decode.</exception>
    public static RgbImage Decode(byte[] bytes, out byte[]? alpha)
    {
        if (!bytes.AsSpan().StartsWith(s_pngSignature))
        {
            // Not a PNG (a JPEG, a WebP, ...): the platform decoders read it and re-encode it as PNG, which keeps an alpha channel (WebP with alpha).
            return DecodeWithPlatform(bytes, null, out alpha);
        }

        try
        {
            return ImageCodec.Decode(bytes, out alpha);
        }
        catch (Exception error) when (error is InvalidDataException or NotSupportedException)
        {
            return DecodeWithPlatform(bytes, error, out alpha);
        }
    }

    /// <summary>Encodes an image as PNG (fast compression) into an array Studio keeps (run history, clipboard, files).</summary>
    /// <param name="image">The image.</param>
    public static byte[] ToPng(RgbImage image) => ToPng(image, System.IO.Compression.CompressionLevel.Fastest);

    /// <summary>Encodes an image as PNG into an array Studio keeps: the pooled encoder output is copied once and returned to the pool (#1514).</summary>
    /// <param name="image">The image.</param>
    /// <param name="level">The compression level.</param>
    public static byte[] ToPng(RgbImage image, System.IO.Compression.CompressionLevel level)
    {
        using var png = PngCodec.Encode(image, level);
        return png.ToArray();
    }

    /// <summary>Encodes an image as PNG, with its alpha plane (RGBA) when there is one.</summary>
    /// <param name="image">The image.</param>
    /// <param name="alpha">The opacity of every pixel, or null.</param>
    public static byte[] ToPng(RgbImage image, ReadOnlySpan<byte> alpha)
    {
        if (alpha.IsEmpty)
        {
            return ToPng(image);
        }

        using var png = PngCodec.EncodeRgba(image, alpha, System.IO.Compression.CompressionLevel.Fastest);
        return png.ToArray();
    }

    [SuppressMessage("Design", "CA1031", Justification = "Platform decoders throw several exception types for damaged files.")]
    private static RgbImage DecodeWithPlatform(byte[] bytes, Exception? first, out byte[]? alpha)
    {
        try
        {
            using var input = new MemoryStream(bytes);
            using var bitmap = new Bitmap(input);
            using var output = new MemoryStream();
            bitmap.Save(output, PngBitmapEncoderOptions.Default);
            return ImageCodec.Decode(output.ToArray(), out alpha);
        }
        catch (Exception)
        {
            throw new InvalidDataException("The file is not an image this machine can decode (PNG, JPEG, WebP, BMP and GIF are supported).", first);
        }
    }
}
