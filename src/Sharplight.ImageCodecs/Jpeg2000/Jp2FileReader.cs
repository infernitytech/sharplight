using System.Buffers.Binary;

namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Reads the box structure of a JP2 file: the ihdr / colr / pclr boxes of the JP2 header box and the first jp2c box.</summary>
internal static class Jp2FileReader
{
    private const uint HeaderBox = 0x6A703268;
    private const uint ImageHeaderBox = 0x69686472;
    private const uint ColourSpecificationBox = 0x636F6C72;
    private const uint PaletteBox = 0x70636C72;
    private const uint CodestreamBox = 0x6A703263;

    /// <summary>Parses the JP2 file <paramref name="data"/> (its signature box has already been recognised).</summary>
    /// <exception cref="InvalidDataException">The box structure is malformed or a required box is missing.</exception>
    public static Jp2Header Read(ReadOnlySpan<byte> data)
    {
        int position = 0;
        Jp2Header? header = null;
        while (position < data.Length)
        {
            var (type, contentStart, contentEnd) = ReadBox(data, position);
            if (type == HeaderBox && header is null)
            {
                header = ReadHeaderBox(data[contentStart..contentEnd]);
            }
            else if (type == CodestreamBox && header is not null)
            {
                return header with { CodestreamOffset = contentStart, CodestreamLength = contentEnd - contentStart };
            }

            position = contentEnd;
        }

        throw new InvalidDataException(header is null ? "JP2 file has no JP2 header box" : "JP2 file has no codestream box");
    }

    /// <summary>Parses the sub-boxes of the JP2 header box.</summary>
    private static Jp2Header ReadHeaderBox(ReadOnlySpan<byte> box)
    {
        int position = 0;
        int width = 0;
        int height = 0;
        int components = 0;
        int bitsPerComponent = 0;
        bool hasImageHeader = false;
        int? colorSpace = null;
        bool hasPalette = false;
        while (position < box.Length)
        {
            var (type, contentStart, contentEnd) = ReadBox(box, position);
            var content = box[contentStart..contentEnd];
            switch (type)
            {
                case ImageHeaderBox when content.Length >= 14:
                    height = ToInt(BinaryPrimitives.ReadUInt32BigEndian(content));
                    width = ToInt(BinaryPrimitives.ReadUInt32BigEndian(content[4..]));
                    components = BinaryPrimitives.ReadUInt16BigEndian(content[8..]);
                    bitsPerComponent = content[10];
                    hasImageHeader = true;
                    break;
                case ColourSpecificationBox when content.Length >= 7 && content[0] == 1 && colorSpace is null:
                    colorSpace = ToInt(BinaryPrimitives.ReadUInt32BigEndian(content[3..]));
                    break;
                case PaletteBox:
                    hasPalette = true;
                    break;
                default:
                    break;
            }

            position = contentEnd;
        }

        if (!hasImageHeader)
        {
            throw new InvalidDataException("JP2 header box has no image header box");
        }

        return new Jp2Header(width, height, components, bitsPerComponent, colorSpace, hasPalette, 0, 0);
    }

    /// <summary>Reads a box header at <paramref name="position"/> and returns its type and content range.</summary>
    private static (uint Type, int ContentStart, int ContentEnd) ReadBox(ReadOnlySpan<byte> data, int position)
    {
        if (position + 8 > data.Length)
        {
            throw new InvalidDataException("JP2 box header is truncated");
        }

        ulong length = BinaryPrimitives.ReadUInt32BigEndian(data[position..]);
        uint type = BinaryPrimitives.ReadUInt32BigEndian(data[(position + 4)..]);
        int headerLength = 8;
        if (length == 1)
        {
            if (position + 16 > data.Length)
            {
                throw new InvalidDataException("JP2 box header is truncated");
            }

            length = BinaryPrimitives.ReadUInt64BigEndian(data[(position + 8)..]);
            headerLength = 16;
        }
        else if (length == 0)
        {
            length = (ulong)(data.Length - position);
        }

        if (length < (ulong)headerLength || length > (ulong)(data.Length - position))
        {
            throw new InvalidDataException("JP2 box length is invalid");
        }

        return (type, position + headerLength, position + (int)length);
    }

    /// <summary>Converts a 32-bit box field to <see cref="int"/>.</summary>
    private static int ToInt(uint value)
    {
        if (value > int.MaxValue)
        {
            throw new InvalidDataException("JP2 box field is out of range");
        }

        return (int)value;
    }
}
