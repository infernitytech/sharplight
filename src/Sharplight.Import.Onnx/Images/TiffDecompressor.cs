using System.IO.Compression;

namespace Sharplight.Import.Onnx.Images;

/// <summary>Decompresses TIFF strips or tiles: PackBits (32773), LZW (5) and Deflate (8, 32946).</summary>
internal static class TiffDecompressor
{
    private const int LzwClear = 256;
    private const int LzwEnd = 257;

    /// <summary>Decompresses one strip or tile into <paramref name="output"/> (its expected decoded size); missing bytes stay zero.</summary>
    /// <exception cref="NotSupportedException">The compression scheme is not supported.</exception>
    public static void Decompress(int compression, ReadOnlySpan<byte> input, Span<byte> output)
    {
        switch (compression)
        {
            case 1:
                input[..Math.Min(input.Length, output.Length)].CopyTo(output);
                break;
            case 32773:
                UnpackBits(input, output);
                break;
            case 5:
                DecodeLzw(input, output);
                break;
            case 8 or 32946:
                Inflate(input, output);
                break;
            default:
                throw new NotSupportedException($"TIFF: compression {compression} is not supported");
        }
    }

    private static void UnpackBits(ReadOnlySpan<byte> input, Span<byte> output)
    {
        int read = 0;
        int written = 0;
        while (read < input.Length && written < output.Length)
        {
            int header = (sbyte)input[read++];
            if (header >= 0)
            {
                int count = Math.Min(header + 1, Math.Min(input.Length - read, output.Length - written));
                input.Slice(read, count).CopyTo(output[written..]);
                read += header + 1;
                written += count;
            }
            else if (header != -128 && read < input.Length)
            {
                int count = Math.Min(1 - header, output.Length - written);
                output.Slice(written, count).Fill(input[read++]);
                written += count;
            }
        }
    }

    /// <summary>TIFF LZW: MSB-first codes of 9 to 12 bits with the "early change" width increase.</summary>
    private static void DecodeLzw(ReadOnlySpan<byte> input, Span<byte> output)
    {
        if (input.Length >= 2 && input[0] == 0 && (input[1] & 1) != 0)
        {
            throw new NotSupportedException("TIFF: old-style (LSB-first) LZW is not supported");
        }

        var prefix = new int[4096];
        var suffix = new byte[4096];
        var first = new byte[4096];
        var stack = new byte[4096];
        for (int i = 0; i < 256; i++)
        {
            suffix[i] = (byte)i;
            first[i] = (byte)i;
            prefix[i] = -1;
        }

        int nextCode = 258;
        int width = 9;
        int previous = -1;
        int written = 0;
        long bitPosition = 0;
        long totalBits = (long)input.Length * 8;
        while (written < output.Length && bitPosition + width <= totalBits)
        {
            int code = ReadCode(input, bitPosition, width);
            bitPosition += width;
            if (code == LzwEnd)
            {
                break;
            }

            if (code == LzwClear)
            {
                nextCode = 258;
                width = 9;
                previous = -1;
                continue;
            }

            if (previous < 0)
            {
                if (code > 255)
                {
                    throw new InvalidDataException("TIFF: invalid LZW code");
                }

                output[written++] = (byte)code;
                previous = code;
                continue;
            }

            int emit = code;
            byte firstByte;
            if (code < nextCode)
            {
                firstByte = first[code];
            }
            else if (code == nextCode)
            {
                firstByte = first[previous];
            }
            else
            {
                throw new InvalidDataException("TIFF: invalid LZW code");
            }

            if (nextCode < 4096)
            {
                prefix[nextCode] = previous;
                suffix[nextCode] = firstByte;
                first[nextCode] = first[previous];
                nextCode++;
            }

            written = WriteString(emit, prefix, suffix, stack, output, written);
            previous = code;
            width = nextCode >= 2047 ? 12 : nextCode >= 1023 ? 11 : nextCode >= 511 ? 10 : 9;
        }
    }

    private static int ReadCode(ReadOnlySpan<byte> input, long bitPosition, int width)
    {
        int value = 0;
        for (int i = 0; i < width; i++)
        {
            long bit = bitPosition + i;
            value = (value << 1) | ((input[(int)(bit >> 3)] >> (7 - (int)(bit & 7))) & 1);
        }

        return value;
    }

    private static int WriteString(int code, int[] prefix, byte[] suffix, byte[] stack, Span<byte> output, int written)
    {
        int depth = 0;
        for (int c = code; c >= 0; c = prefix[c])
        {
            stack[depth++] = suffix[c];
        }

        while (depth > 0 && written < output.Length)
        {
            output[written++] = stack[--depth];
        }

        return written;
    }

    private static void Inflate(ReadOnlySpan<byte> input, Span<byte> output)
    {
        using var stream = new ZLibStream(new MemoryStream(input.ToArray()), CompressionMode.Decompress);
        try
        {
            stream.ReadAtLeast(output, output.Length, throwOnEndOfStream: false);
        }
        catch (InvalidDataException exception)
        {
            throw new InvalidDataException("TIFF: corrupt Deflate data", exception);
        }
    }
}
