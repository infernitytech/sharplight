using System.Buffers.Binary;
using System.Text;
using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.ImageCodecs.Tests;

/// <summary>
/// The <c>maxPixels</c> limit of <see cref="ImageCodec.DecodeSamples(ReadOnlySpan{byte}, long)"/>: files whose headers declare huge images fail
/// with <see cref="ImageTooLargeException"/> before the decoders allocate image-sized buffers, and real images exactly at the limit decode.
/// </summary>
public sealed class PixelLimitTests
{
    private const long Limit = 4_194_304;

    /// <summary>Allocation budget of a rejected header: far below the gigabytes the declared sizes would need.</summary>
    private const long AllocationBudget = 1 << 20;

    public static TheoryData<string, byte[]> HostileHeaders => new()
    {
        { "jpeg", Jpeg(16384, 16384) },
        { "webp-vp8l", WebP("VP8L", [0x2F, 0xFF, 0xFF, 0xFF, 0x0F]) },
        { "webp-vp8", WebP("VP8 ", [0x10, 0x00, 0x00, 0x9D, 0x01, 0x2A, 0xFF, 0x3F, 0xFF, 0x3F, 0, 0]) },
        { "webp-vp8x", AnimatedWebP(16384, 16384) },
        { "png", Png(15_000, 15_000) },
    };

    public static TheoryData<string> Fixtures()
    {
        var data = new TheoryData<string>();
        foreach (string format in new[] { "jpeg", "webp" })
        {
            string folder = Path.Combine(AppContext.BaseDirectory, "Fixtures", format);
            if (!Directory.Exists(folder))
            {
                continue;
            }

            foreach (string file in Directory.GetFiles(folder).Order(StringComparer.Ordinal).Take(6))
            {
                data.Add(Path.Combine(format, Path.GetFileName(file)));
            }
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(HostileHeaders))]
    public void HostileHeader_FailsBeforeAllocating(string name, byte[] file)
    {
        long before = GC.GetAllocatedBytesForCurrentThread();
        var error = Assert.Throws<ImageTooLargeException>(() => ImageCodec.DecodeSamples(file, ImagePixelFormat.Rgb, Limit));
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.Equal(Limit, error.MaxPixels);
        Assert.True(error.Width * error.Height > Limit, name);
        Assert.True(allocated < AllocationBudget, $"{name}: {allocated} bytes allocated before the limit check");
    }

    [Theory]
    [MemberData(nameof(Fixtures))]
    public void RealImage_DecodesAtTheLimitAndFailsBelowIt(string file)
    {
        byte[] data = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", file));
        var image = ImageCodec.DecodeSamples(data);
        long pixels = (long)image.Width * image.Height;

        var atLimit = ImageCodec.DecodeSamples(data, pixels);
        Assert.Equal(image.Pixels, atLimit.Pixels);
        if (pixels > 1)
        {
            Assert.Throws<ImageTooLargeException>(() => ImageCodec.DecodeSamples(data, pixels - 1));
        }
    }

    [Fact]
    public void NonPositiveLimit_IsRejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageCodec.DecodeSamples(Jpeg(8, 8), 0L));
    }

    /// <summary>A real JPEG whose frame header (SOF0) declares <paramref name="width"/> x <paramref name="height"/>; Skia reads up to the first scan.</summary>
    private static byte[] Jpeg(int width, int height)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "jpeg", "baseline-420-64x48.jpg"));
        int sof = bytes.AsSpan().IndexOf((ReadOnlySpan<byte>)[0xFF, 0xC0]);
        BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(sof + 5), (ushort)height);
        BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(sof + 7), (ushort)width);
        return bytes;
    }

    /// <summary>A real animated WebP whose VP8X canvas is <paramref name="width"/> x <paramref name="height"/> (its frames stay small).</summary>
    private static byte[] AnimatedWebP(int width, int height)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "webp", "anim-lossy-20x14.webp"));
        Assert.True(bytes.AsSpan(12, 4).SequenceEqual("VP8X"u8));
        WriteUInt24(bytes.AsSpan(24), width - 1);
        WriteUInt24(bytes.AsSpan(27), height - 1);
        return bytes;
    }

    private static void WriteUInt24(Span<byte> target, int value)
    {
        target[0] = (byte)value;
        target[1] = (byte)(value >> 8);
        target[2] = (byte)(value >> 16);
    }

    private static byte[] WebP(string fourCc, byte[] payload)
    {
        int padded = payload.Length + (payload.Length & 1);
        var bytes = new byte[12 + 8 + padded];
        "RIFF"u8.CopyTo(bytes);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), (uint)(bytes.Length - 8));
        "WEBP"u8.CopyTo(bytes.AsSpan(8));
        Encoding.ASCII.GetBytes(fourCc).CopyTo(bytes, 12);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(16), (uint)payload.Length);
        payload.CopyTo(bytes, 20);
        return bytes;
    }

    /// <summary>A real PNG whose IHDR declares <paramref name="width"/> x <paramref name="height"/> (with a valid CRC: libpng checks it).</summary>
    private static byte[] Png(uint width, uint height)
    {
        byte[] bytes = PngCodec.Encode(new RgbImage(2, 2, new byte[12])).ToArray();
        Assert.True(bytes.AsSpan(12, 4).SequenceEqual("IHDR"u8));
        BinaryPrimitives.WriteUInt32BigEndian(bytes.AsSpan(16), width);
        BinaryPrimitives.WriteUInt32BigEndian(bytes.AsSpan(20), height);
        BinaryPrimitives.WriteUInt32BigEndian(bytes.AsSpan(29), Crc32(bytes.AsSpan(12, 17)));
        return bytes;
    }

    private static uint Crc32(ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFF;
        foreach (byte value in data)
        {
            crc ^= value;
            for (int bit = 0; bit < 8; bit++)
            {
                crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320 : crc >> 1;
            }
        }

        return ~crc;
    }
}
