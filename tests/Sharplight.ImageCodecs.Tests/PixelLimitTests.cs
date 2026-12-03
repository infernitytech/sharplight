using System.Buffers.Binary;
using System.Text;

namespace Sharplight.ImageCodecs.Tests;

/// <summary>
/// The <c>maxPixels</c> limit of <see cref="ImageCodec.DecodeSamples(ReadOnlySpan{byte}, long)"/>: tiny files whose headers declare huge images fail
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
        { "pnm", Encoding.ASCII.GetBytes("P6\n20000 20000\n255\n") },
        { "tiff", Tiff(100_000, 100_000) },
        { "jpeg2000", Jpeg2000Codestream(100_000, 100_000) },
        { "webp-vp8l", WebP("VP8L", [0x2F, 0xFF, 0xFF, 0xFF, 0x0F]) },
        { "webp-vp8", WebP("VP8 ", [0x10, 0x00, 0x00, 0x9D, 0x01, 0x2A, 0xFF, 0x3F, 0xFF, 0x3F, 0, 0]) },
        { "webp-vp8x", WebP("VP8X", [0x00, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]) },
        { "png", Png(15_000, 15_000) },
    };

    public static TheoryData<string> Fixtures()
    {
        var data = new TheoryData<string>();
        foreach (string format in new[] { "jpeg2000", "webp" })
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

    private static byte[] Jpeg(int width, int height)
    {
        var bytes = new List<byte> { 0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08 };
        bytes.AddRange([(byte)(height >> 8), (byte)height, (byte)(width >> 8), (byte)width, 0x03]);
        bytes.AddRange([0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xD9]);
        return [.. bytes];
    }

    private static byte[] Tiff(uint width, uint height)
    {
        var bytes = new byte[8 + 2 + (2 * 12) + 4];
        "II*\0"u8.CopyTo(bytes);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), 8);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(8), 2);
        WriteTiffEntry(bytes.AsSpan(10), 256, width);
        WriteTiffEntry(bytes.AsSpan(22), 257, height);
        return bytes;
    }

    private static void WriteTiffEntry(Span<byte> entry, ushort tag, uint value)
    {
        BinaryPrimitives.WriteUInt16LittleEndian(entry, tag);
        BinaryPrimitives.WriteUInt16LittleEndian(entry[2..], 4);
        BinaryPrimitives.WriteUInt32LittleEndian(entry[4..], 1);
        BinaryPrimitives.WriteUInt32LittleEndian(entry[8..], value);
    }

    private static byte[] Jpeg2000Codestream(uint width, uint height)
    {
        var bytes = new byte[2 + 2 + 41 + 2];
        bytes[0] = 0xFF;
        bytes[1] = 0x4F;
        bytes[2] = 0xFF;
        bytes[3] = 0x51;
        var siz = bytes.AsSpan(4);
        BinaryPrimitives.WriteUInt16BigEndian(siz, 41);
        BinaryPrimitives.WriteUInt32BigEndian(siz[4..], width);
        BinaryPrimitives.WriteUInt32BigEndian(siz[8..], height);
        BinaryPrimitives.WriteUInt32BigEndian(siz[20..], width);
        BinaryPrimitives.WriteUInt32BigEndian(siz[24..], height);
        BinaryPrimitives.WriteUInt16BigEndian(siz[36..], 1);
        siz[38] = 7;
        siz[39] = 1;
        siz[40] = 1;
        bytes[^2] = 0xFF;
        bytes[^1] = 0x90;
        return bytes;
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

    private static byte[] Png(uint width, uint height)
    {
        var bytes = new byte[8 + 25 + 12];
        new byte[] { 0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A }.CopyTo(bytes, 0);
        BinaryPrimitives.WriteUInt32BigEndian(bytes.AsSpan(8), 13);
        "IHDR"u8.CopyTo(bytes.AsSpan(12));
        BinaryPrimitives.WriteUInt32BigEndian(bytes.AsSpan(16), width);
        BinaryPrimitives.WriteUInt32BigEndian(bytes.AsSpan(20), height);
        bytes[24] = 8;
        bytes[25] = 2;
        "IEND"u8.CopyTo(bytes.AsSpan(37));   // stb reads the header only from a complete file (CRCs are not checked)
        return bytes;
    }
}
