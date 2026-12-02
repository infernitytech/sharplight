using System.Buffers.Binary;
using System.Text;

namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// WebP decoder (RIFF container per RFC 9649, VP8 lossy per RFC 6386, VP8L lossless) producing RGB bit-exact with Pillow's
/// <c>Image.open(f).convert("RGB")</c> over libwebp: alpha is dropped without premultiplication, and an animation yields its
/// first frame composited onto a transparent-black canvas, as libwebp's WebPAnimDecoder does.
/// </summary>
internal static class WebPDecoder
{
    private const int RiffHeaderSize = 12;
    private const int ChunkHeaderSize = 8;
    private const byte AnimationFlag = 0x02;

    /// <summary>Decodes a WebP file to 3-channel RGB.</summary>
    /// <param name="data">The WebP file.</param>
    /// <param name="maxPixels">The largest width · height accepted (canvas and bitstream), checked before any pixel buffer is allocated.</param>
    /// <exception cref="InvalidDataException">The data is not a well-formed WebP file.</exception>
    /// <exception cref="ImageTooLargeException">The canvas or the bitstream declares more than <paramref name="maxPixels"/> pixels.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        if (data.Length < RiffHeaderSize + ChunkHeaderSize || !data[..4].SequenceEqual("RIFF"u8) || !data[8..12].SequenceEqual("WEBP"u8))
        {
            throw new InvalidDataException("Not a WebP file (RIFF/WEBP header missing).");
        }

        long riffEnd = 8L + BinaryPrimitives.ReadUInt32LittleEndian(data[4..]);
        if (riffEnd < RiffHeaderSize + ChunkHeaderSize || riffEnd > data.Length)
        {
            throw new InvalidDataException("WebP RIFF size is invalid or the file is truncated.");
        }

        ReadOnlySpan<byte> body = data[RiffHeaderSize..(int)riffEnd];
        int offset = 0;
        string fourCc = NextChunk(body, ref offset, out ReadOnlySpan<byte> payload);
        if (fourCc == "VP8 " || fourCc == "VP8L")
        {
            return DecodeBitstream(fourCc, payload, maxPixels);
        }

        if (fourCc != "VP8X")
        {
            throw new InvalidDataException("WebP file does not start with a VP8, VP8L or VP8X chunk.");
        }

        if (payload.Length < 10)
        {
            throw new InvalidDataException("WebP VP8X chunk is truncated.");
        }

        int canvasWidth = ReadUInt24(payload[4..]) + 1;
        int canvasHeight = ReadUInt24(payload[7..]) + 1;
        PixelLimit.Check("WebP", canvasWidth, canvasHeight, maxPixels);
        if ((long)canvasWidth * canvasHeight * 3 > Array.MaxLength)
        {
            throw new InvalidDataException($"WebP canvas of {canvasWidth}x{canvasHeight} pixels is too large.");
        }

        // The bitstreams inside are checked against the canvas: they must match it (still) or fit in it (animation frame).
        long canvasPixels = (long)canvasWidth * canvasHeight;
        return (payload[0] & AnimationFlag) != 0
            ? DecodeFirstFrame(body, offset, canvasWidth, canvasHeight, canvasPixels)
            : DecodeStill(body, offset, canvasWidth, canvasHeight, canvasPixels);
    }

    private static DecodedImage DecodeStill(ReadOnlySpan<byte> body, int offset, int canvasWidth, int canvasHeight, long maxPixels)
    {
        while (offset < body.Length)
        {
            string fourCc = NextChunk(body, ref offset, out ReadOnlySpan<byte> payload);
            if (fourCc == "VP8 " || fourCc == "VP8L")
            {
                DecodedImage image = DecodeBitstream(fourCc, payload, maxPixels);
                if (image.Width != canvasWidth || image.Height != canvasHeight)
                {
                    throw new InvalidDataException("WebP image size does not match the VP8X canvas.");
                }

                return image;
            }
        }

        throw new InvalidDataException("WebP file has no image data.");
    }

    /// <summary>Decodes the first ANMF frame and places it on a zero (transparent black) canvas.</summary>
    private static DecodedImage DecodeFirstFrame(ReadOnlySpan<byte> body, int offset, int canvasWidth, int canvasHeight, long maxPixels)
    {
        while (offset < body.Length)
        {
            string fourCc = NextChunk(body, ref offset, out ReadOnlySpan<byte> payload);
            if (fourCc != "ANMF")
            {
                continue;
            }

            if (payload.Length < 16)
            {
                throw new InvalidDataException("WebP ANMF chunk is truncated.");
            }

            int frameX = 2 * ReadUInt24(payload);
            int frameY = 2 * ReadUInt24(payload[3..]);
            int frameWidth = ReadUInt24(payload[6..]) + 1;
            int frameHeight = ReadUInt24(payload[9..]) + 1;
            if (frameX + frameWidth > canvasWidth || frameY + frameHeight > canvasHeight)
            {
                throw new InvalidDataException("WebP animation frame lies outside the canvas.");
            }

            DecodedImage frame = DecodeFrameData(payload[16..], maxPixels);
            if (frame.Width != frameWidth || frame.Height != frameHeight)
            {
                throw new InvalidDataException("WebP animation frame size does not match its ANMF header.");
            }

            byte[] canvas = new byte[canvasWidth * canvasHeight * 3];
            for (int y = 0; y < frameHeight; y++)
            {
                frame.Pixels.Span.Slice(y * frameWidth * 3, frameWidth * 3)
                    .CopyTo(canvas.AsSpan(((frameY + y) * canvasWidth + frameX) * 3));
            }

            return new DecodedImage(canvasWidth, canvasHeight, 3, canvas);
        }

        throw new InvalidDataException("WebP animation has no frames.");
    }

    private static DecodedImage DecodeFrameData(ReadOnlySpan<byte> frameData, long maxPixels)
    {
        int offset = 0;
        while (offset < frameData.Length)
        {
            string fourCc = NextChunk(frameData, ref offset, out ReadOnlySpan<byte> payload);
            if (fourCc == "VP8 " || fourCc == "VP8L")
            {
                return DecodeBitstream(fourCc, payload, maxPixels);
            }
        }

        throw new InvalidDataException("WebP animation frame has no image data.");
    }

    private static DecodedImage DecodeBitstream(string fourCc, ReadOnlySpan<byte> payload, long maxPixels) =>
        fourCc == "VP8L" ? Vp8LDecoder.Decode(payload, maxPixels) : Vp8Decoder.Decode(payload, maxPixels);

    /// <summary>Returns the FourCC of the chunk at <paramref name="offset"/> and advances past it (and its padding byte).</summary>
    private static string NextChunk(ReadOnlySpan<byte> data, ref int offset, out ReadOnlySpan<byte> payload)
    {
        if (data.Length - offset < ChunkHeaderSize)
        {
            throw new InvalidDataException("WebP chunk header is truncated.");
        }

        string fourCc = Encoding.ASCII.GetString(data.Slice(offset, 4));
        uint size = BinaryPrimitives.ReadUInt32LittleEndian(data[(offset + 4)..]);
        int start = offset + ChunkHeaderSize;
        if (size > (uint)(data.Length - start))
        {
            throw new InvalidDataException($"WebP chunk '{fourCc}' is truncated.");
        }

        offset = Math.Min(data.Length, start + (int)size + (int)(size & 1));
        payload = data.Slice(start, (int)size);
        return fourCc;
    }

    private static int ReadUInt24(ReadOnlySpan<byte> data) => data[0] | (data[1] << 8) | (data[2] << 16);
}
