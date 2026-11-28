using System.Buffers.Binary;

namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Parses the SIZ, COD, COC, QCD, QCC, RGN and POC marker segments (T.800 A.5 and A.6).</summary>
internal static class HeaderMarkerParser
{
    private const int MaxDecompositionLevels = 32;
    private const int DefaultPrecinctExponent = 15;
    private const int MaxSupportedPrecision = 31;

    /// <summary>Parses the SIZ payload (after the Lsiz field).</summary>
    /// <exception cref="InvalidDataException">The geometry is inconsistent.</exception>
    /// <exception cref="NotSupportedException">The image uses more than four components, sizes above 2^31 or precisions above 31 bits.</exception>
    public static ImageHeader ParseImageHeader(ReadOnlySpan<byte> payload)
    {
        if (payload.Length < 36)
        {
            throw new InvalidDataException("JPEG 2000 SIZ marker segment is truncated");
        }

        uint width = BinaryPrimitives.ReadUInt32BigEndian(payload[2..]);
        uint height = BinaryPrimitives.ReadUInt32BigEndian(payload[6..]);
        uint offsetX = BinaryPrimitives.ReadUInt32BigEndian(payload[10..]);
        uint offsetY = BinaryPrimitives.ReadUInt32BigEndian(payload[14..]);
        uint tileWidth = BinaryPrimitives.ReadUInt32BigEndian(payload[18..]);
        uint tileHeight = BinaryPrimitives.ReadUInt32BigEndian(payload[22..]);
        uint tileOffsetX = BinaryPrimitives.ReadUInt32BigEndian(payload[26..]);
        uint tileOffsetY = BinaryPrimitives.ReadUInt32BigEndian(payload[30..]);
        int componentCount = BinaryPrimitives.ReadUInt16BigEndian(payload[34..]);
        if (width > int.MaxValue || height > int.MaxValue || tileWidth > int.MaxValue || tileHeight > int.MaxValue)
        {
            throw new NotSupportedException("JPEG 2000 images larger than 2^31 on the reference grid are not supported");
        }

        bool validGeometry = offsetX < width && offsetY < height && tileWidth > 0 && tileHeight > 0
            && tileOffsetX <= offsetX && tileOffsetY <= offsetY
            && tileOffsetX + (ulong)tileWidth > offsetX && tileOffsetY + (ulong)tileHeight > offsetY;
        if (!validGeometry)
        {
            throw new InvalidDataException("JPEG 2000 SIZ marker segment has an invalid image or tile geometry");
        }

        if (componentCount < 1 || payload.Length < 36 + (3 * componentCount))
        {
            throw new InvalidDataException("JPEG 2000 SIZ marker segment has an invalid component count");
        }

        if (componentCount > 4)
        {
            throw new NotSupportedException($"JPEG 2000 images with {componentCount} components are not supported (at most 4)");
        }

        var components = new ImageComponent[componentCount];
        for (int c = 0; c < componentCount; c++)
        {
            var entry = payload.Slice(36 + (3 * c), 3);
            int precision = (entry[0] & 0x7F) + 1;
            if (precision > MaxSupportedPrecision)
            {
                throw new NotSupportedException($"JPEG 2000 component precision {precision} is not supported (at most 31 bits)");
            }

            if (entry[1] == 0 || entry[2] == 0)
            {
                throw new InvalidDataException("JPEG 2000 SIZ marker segment has a zero component subsampling factor");
            }

            components[c] = new ImageComponent(precision, (entry[0] & 0x80) != 0, entry[1], entry[2]);
        }

        long tileCount = ImageHeader.CeilDiv(width - (long)tileOffsetX, tileWidth) * ImageHeader.CeilDiv(height - (long)tileOffsetY, tileHeight);
        if (tileCount > 65535)
        {
            throw new InvalidDataException("JPEG 2000 SIZ marker segment declares more than 65535 tiles");
        }

        return new ImageHeader(
            (int)width,
            (int)height,
            (int)offsetX,
            (int)offsetY,
            (int)tileWidth,
            (int)tileHeight,
            (int)tileOffsetX,
            (int)tileOffsetY,
            components);
    }

    /// <summary>Applies one coding marker segment (COD, COC, QCD, QCC, RGN or POC) to <paramref name="markers"/>.</summary>
    /// <param name="marker">The marker code.</param>
    /// <param name="payload">The marker segment after its length field.</param>
    /// <param name="image">The SIZ parameters (component count decides the width of component indices).</param>
    /// <param name="markers">The header being built.</param>
    public static void Apply(int marker, ReadOnlySpan<byte> payload, ImageHeader image, HeaderMarkers markers)
    {
        int componentCount = image.Components.Count;
        int componentBytes = componentCount < 257 ? 1 : 2;
        switch (marker)
        {
            case CodestreamMarker.CodingStyleDefault:
                markers.CodingStyle = ParseCodingStyle(payload);
                break;
            case CodestreamMarker.CodingStyleComponent:
            {
                int component = ReadComponentIndex(payload, componentBytes, componentCount);
                var rest = payload[componentBytes..];
                RequireLength(rest, 1);
                markers.ComponentCodingStyles[component] = ParseComponentCodingStyle(rest[1..], (rest[0] & 1) != 0);
                break;
            }

            case CodestreamMarker.QuantizationDefault:
                markers.Quantization = ParseQuantization(payload);
                break;
            case CodestreamMarker.QuantizationComponent:
            {
                int component = ReadComponentIndex(payload, componentBytes, componentCount);
                markers.ComponentQuantizations[component] = ParseQuantization(payload[componentBytes..]);
                break;
            }

            case CodestreamMarker.RegionOfInterest:
            {
                int component = ReadComponentIndex(payload, componentBytes, componentCount);
                var rest = payload[componentBytes..];
                RequireLength(rest, 2);
                if (rest[0] != 0)
                {
                    throw new NotSupportedException($"JPEG 2000 region-of-interest style {rest[0]} is not supported");
                }

                markers.RegionOfInterestShifts[component] = rest[1];
                break;
            }

            case CodestreamMarker.ProgressionOrderChange:
                ParseProgressionChanges(payload, componentBytes, markers.ProgressionChanges);
                break;
            default:
                throw new InvalidOperationException($"marker 0x{marker:X4} is not a coding marker");
        }
    }

    /// <summary>Parses a COD payload.</summary>
    private static CodingStyle ParseCodingStyle(ReadOnlySpan<byte> payload)
    {
        RequireLength(payload, 5);
        int scod = payload[0];
        int order = payload[1];
        int layers = BinaryPrimitives.ReadUInt16BigEndian(payload[2..]);
        int transform = payload[4];
        if (order > (int)ProgressionOrder.ComponentPositionResolutionLayer)
        {
            throw new InvalidDataException($"JPEG 2000 COD marker has an unknown progression order {order}");
        }

        if (layers == 0)
        {
            throw new InvalidDataException("JPEG 2000 COD marker declares zero quality layers");
        }

        if (transform > 1)
        {
            throw new NotSupportedException($"JPEG 2000 multiple component transform {transform} (Part 2) is not supported");
        }

        var component = ParseComponentCodingStyle(payload[5..], (scod & 1) != 0);
        return new CodingStyle((scod & 2) != 0, (scod & 4) != 0, (ProgressionOrder)order, layers, transform, component);
    }

    /// <summary>Parses SPcod / SPcoc.</summary>
    private static ComponentCodingStyle ParseComponentCodingStyle(ReadOnlySpan<byte> payload, bool hasPrecincts)
    {
        RequireLength(payload, 5);
        int levels = payload[0];
        int widthExponent = payload[1] + 2;
        int heightExponent = payload[2] + 2;
        var style = (CodeBlockStyles)payload[3];
        int wavelet = payload[4];
        if (levels > MaxDecompositionLevels)
        {
            throw new InvalidDataException($"JPEG 2000 coding style declares {levels} decomposition levels (at most 32)");
        }

        if (widthExponent > 10 || heightExponent > 10 || widthExponent + heightExponent > 12)
        {
            throw new InvalidDataException("JPEG 2000 coding style has an invalid code-block size");
        }

        if ((payload[3] & 0xC0) != 0)
        {
            throw new NotSupportedException("JPEG 2000 high-throughput (HTJ2K) code-blocks are not supported");
        }

        if (wavelet > 1)
        {
            throw new NotSupportedException($"JPEG 2000 wavelet transform {wavelet} (Part 2) is not supported");
        }

        var widths = new int[levels + 1];
        var heights = new int[levels + 1];
        if (hasPrecincts)
        {
            RequireLength(payload, 5 + levels + 1);
        }

        for (int r = 0; r <= levels; r++)
        {
            widths[r] = hasPrecincts ? payload[5 + r] & 0x0F : DefaultPrecinctExponent;
            heights[r] = hasPrecincts ? payload[5 + r] >> 4 : DefaultPrecinctExponent;
            if (r > 0 && (widths[r] == 0 || heights[r] == 0))
            {
                throw new InvalidDataException("JPEG 2000 precinct size exponent 0 is only allowed for the lowest resolution");
            }
        }

        return new ComponentCodingStyle(levels, widthExponent, heightExponent, style, wavelet == 1, widths, heights);
    }

    /// <summary>Parses Sqcd / Sqcc and the step sizes that follow.</summary>
    private static QuantizationStyle ParseQuantization(ReadOnlySpan<byte> payload)
    {
        RequireLength(payload, 1);
        int kind = payload[0] & 0x1F;
        int guardBits = payload[0] >> 5;
        var values = payload[1..];
        var steps = new List<StepSize>();
        switch (kind)
        {
            case (int)QuantizationKind.None:
                foreach (byte value in values)
                {
                    steps.Add(new StepSize(value >> 3, 0));
                }

                break;
            case (int)QuantizationKind.ScalarDerived:
            case (int)QuantizationKind.ScalarExpounded:
                for (int i = 0; i + 1 < values.Length; i += 2)
                {
                    int value = BinaryPrimitives.ReadUInt16BigEndian(values[i..]);
                    steps.Add(new StepSize(value >> 11, value & 0x7FF));
                }

                break;
            default:
                throw new InvalidDataException($"JPEG 2000 quantization style {kind} is invalid");
        }

        if (steps.Count == 0)
        {
            throw new InvalidDataException("JPEG 2000 quantization marker has no step sizes");
        }

        return new QuantizationStyle((QuantizationKind)kind, guardBits, steps);
    }

    /// <summary>Parses the entries of a POC payload.</summary>
    private static void ParseProgressionChanges(ReadOnlySpan<byte> payload, int componentBytes, List<ProgressionChange> changes)
    {
        int entryLength = 5 + (2 * componentBytes);
        if (payload.Length == 0 || payload.Length % entryLength != 0)
        {
            throw new InvalidDataException("JPEG 2000 POC marker segment has an invalid length");
        }

        for (int offset = 0; offset < payload.Length; offset += entryLength)
        {
            var entry = payload.Slice(offset, entryLength);
            int resolutionStart = entry[0];
            int componentStart = ReadIndex(entry[1..], componentBytes);
            int layerEnd = BinaryPrimitives.ReadUInt16BigEndian(entry[(1 + componentBytes)..]);
            int resolutionEnd = entry[3 + componentBytes];
            int componentEnd = ReadIndex(entry[(4 + componentBytes)..], componentBytes);
            int order = entry[4 + (2 * componentBytes)];
            if (order > (int)ProgressionOrder.ComponentPositionResolutionLayer)
            {
                throw new InvalidDataException($"JPEG 2000 POC marker has an unknown progression order {order}");
            }

            // T.800 A.6.6: CEpoc = 0 stands for 256 (only meaningful with one-byte component indices).
            if (componentEnd == 0)
            {
                componentEnd = 256;
            }

            changes.Add(new ProgressionChange(resolutionStart, componentStart, layerEnd, resolutionEnd, componentEnd, (ProgressionOrder)order));
        }
    }

    /// <summary>Reads the component index that starts COC / QCC / RGN payloads.</summary>
    private static int ReadComponentIndex(ReadOnlySpan<byte> payload, int componentBytes, int componentCount)
    {
        RequireLength(payload, componentBytes);
        int component = ReadIndex(payload, componentBytes);
        if (component >= componentCount)
        {
            throw new InvalidDataException($"JPEG 2000 marker refers to component {component} of {componentCount}");
        }

        return component;
    }

    /// <summary>Reads a one- or two-byte big-endian index.</summary>
    private static int ReadIndex(ReadOnlySpan<byte> bytes, int width)
    {
        return width == 1 ? bytes[0] : BinaryPrimitives.ReadUInt16BigEndian(bytes);
    }

    /// <summary>Throws when <paramref name="payload"/> is shorter than <paramref name="length"/>.</summary>
    private static void RequireLength(ReadOnlySpan<byte> payload, int length)
    {
        if (payload.Length < length)
        {
            throw new InvalidDataException("JPEG 2000 marker segment is truncated");
        }
    }
}
