using System.Buffers.Binary;

namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Splits a JPEG 2000 codestream into its main header and per-tile packet data (T.800 Annex A).</summary>
internal static class CodestreamReader
{
    /// <summary>Parses <paramref name="data"/>, which starts with the SOC marker.</summary>
    /// <exception cref="InvalidDataException">The codestream is malformed.</exception>
    /// <exception cref="NotSupportedException">The codestream uses packed packet headers or Part 2 / Part 15 extensions.</exception>
    /// <exception cref="ImageTooLargeException">The SIZ image area (which sizes the tile planes) exceeds <paramref name="maxPixels"/>.</exception>
    /// <param name="data">The codestream.</param>
    /// <param name="maxPixels">The largest image area accepted, checked right after the SIZ marker segment.</param>
    public static Codestream Read(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        int position = 0;
        if (ReadMarker(data, ref position) != CodestreamMarker.StartOfCodestream
            || ReadMarker(data, ref position) != CodestreamMarker.ImageAndTileSize)
        {
            throw new InvalidDataException("JPEG 2000 codestream does not start with SOC and SIZ markers");
        }

        var image = HeaderMarkerParser.ParseImageHeader(ReadSegment(data, ref position));
        PixelLimit.Check("JPEG 2000", (long)image.Width - image.OffsetX, (long)image.Height - image.OffsetY, maxPixels);
        var main = new HeaderMarkers();
        int marker = ReadMarker(data, ref position);
        while (marker != CodestreamMarker.StartOfTile)
        {
            var payload = ReadSegment(data, ref position);
            ApplyHeaderMarker(marker, payload, image, main);
            marker = ReadMarker(data, ref position);
        }

        if (main.CodingStyle is null || main.Quantization is null)
        {
            throw new InvalidDataException("JPEG 2000 main header lacks a COD or QCD marker segment");
        }

        var tiles = new Dictionary<int, TileData>();
        var order = new List<TileData>();
        while (true)
        {
            int partStart = position - 2;
            var sot = ReadSegment(data, ref position);
            if (sot.Length < 8)
            {
                throw new InvalidDataException("JPEG 2000 SOT marker segment is truncated");
            }

            int tileIndex = BinaryPrimitives.ReadUInt16BigEndian(sot);
            uint partLength = BinaryPrimitives.ReadUInt32BigEndian(sot[2..]);
            if (tileIndex >= image.TileCount)
            {
                throw new InvalidDataException($"JPEG 2000 tile index {tileIndex} is out of range");
            }

            if (!tiles.TryGetValue(tileIndex, out var tile))
            {
                tile = new TileData(tileIndex);
                tiles.Add(tileIndex, tile);
                order.Add(tile);
            }

            marker = ReadMarker(data, ref position);
            while (marker != CodestreamMarker.StartOfData)
            {
                var payload = ReadSegment(data, ref position);
                ApplyTilePartMarker(marker, payload, image, tile);
                marker = ReadMarker(data, ref position);
            }

            int partEnd = partLength == 0 ? EndOfLastTilePart(data) : (int)Math.Min(partStart + (long)partLength, int.MaxValue);
            if (partEnd < position || partEnd > data.Length)
            {
                throw new InvalidDataException("JPEG 2000 tile-part length exceeds the codestream");
            }

            tile.AppendPart(data[position..partEnd]);
            position = partEnd;
            if (position + 2 > data.Length)
            {
                break;
            }

            marker = ReadMarker(data, ref position);
            if (marker == CodestreamMarker.EndOfCodestream)
            {
                break;
            }

            if (marker != CodestreamMarker.StartOfTile)
            {
                throw new InvalidDataException($"JPEG 2000 codestream has marker 0x{marker:X4} where SOT or EOC was expected");
            }
        }

        return new Codestream(image, main, order);
    }

    /// <summary>Handles one main-header marker segment.</summary>
    private static void ApplyHeaderMarker(int marker, ReadOnlySpan<byte> payload, ImageHeader image, HeaderMarkers markers)
    {
        switch (marker)
        {
            case CodestreamMarker.CodingStyleDefault:
            case CodestreamMarker.CodingStyleComponent:
            case CodestreamMarker.QuantizationDefault:
            case CodestreamMarker.QuantizationComponent:
            case CodestreamMarker.RegionOfInterest:
            case CodestreamMarker.ProgressionOrderChange:
                HeaderMarkerParser.Apply(marker, payload, image, markers);
                break;
            default:
                RejectUnsupported(marker);
                break;
        }
    }

    /// <summary>Handles one tile-part-header marker segment; coding markers only count in the first tile-part (POC in any).</summary>
    private static void ApplyTilePartMarker(int marker, ReadOnlySpan<byte> payload, ImageHeader image, TileData tile)
    {
        bool firstPart = tile.PartCount == 0;
        bool applies = marker == CodestreamMarker.ProgressionOrderChange || (firstPart && marker is CodestreamMarker.CodingStyleDefault
            or CodestreamMarker.CodingStyleComponent or CodestreamMarker.QuantizationDefault or CodestreamMarker.QuantizationComponent
            or CodestreamMarker.RegionOfInterest);
        if (applies)
        {
            HeaderMarkerParser.Apply(marker, payload, image, tile.Markers);
            return;
        }

        RejectUnsupported(marker);
    }

    /// <summary>Throws for markers whose content changes decoding but is not implemented; other markers (COM, TLM, PLM, PLT, CRG, ...) are skipped.</summary>
    private static void RejectUnsupported(int marker)
    {
        switch (marker)
        {
            case CodestreamMarker.PackedPacketHeadersMain:
            case CodestreamMarker.PackedPacketHeadersTile:
                throw new NotSupportedException("JPEG 2000 packed packet headers (PPM / PPT) are not supported");
            case CodestreamMarker.Capabilities:
                throw new NotSupportedException("JPEG 2000 Part 15 (HTJ2K) codestreams are not supported");
            case CodestreamMarker.ComponentTransformation:
            case CodestreamMarker.ComponentCollection:
            case CodestreamMarker.ComponentTransformOrdering:
                throw new NotSupportedException("JPEG 2000 Part 2 multiple component transforms are not supported");
            case CodestreamMarker.StartOfCodestream:
            case CodestreamMarker.ImageAndTileSize:
            case CodestreamMarker.StartOfData:
            case CodestreamMarker.EndOfCodestream:
                throw new InvalidDataException($"JPEG 2000 header has an unexpected marker 0x{marker:X4}");
            default:
                break;
        }
    }

    /// <summary>The end of a tile-part whose Psot is 0: it extends to the EOC marker (or the end of the data).</summary>
    private static int EndOfLastTilePart(ReadOnlySpan<byte> data)
    {
        bool endsWithEoc = data.Length >= 2 && data[^2] == 0xFF && data[^1] == 0xD9;
        return endsWithEoc ? data.Length - 2 : data.Length;
    }

    /// <summary>Reads a two-byte marker code.</summary>
    private static int ReadMarker(ReadOnlySpan<byte> data, ref int position)
    {
        if (position + 2 > data.Length)
        {
            throw new InvalidDataException("JPEG 2000 codestream is truncated");
        }

        int marker = BinaryPrimitives.ReadUInt16BigEndian(data[position..]);
        if ((marker & 0xFF00) != 0xFF00)
        {
            throw new InvalidDataException($"JPEG 2000 codestream has 0x{marker:X4} where a marker was expected");
        }

        position += 2;
        return marker;
    }

    /// <summary>Reads a marker segment's length and returns its payload (the bytes after the length field).</summary>
    private static ReadOnlySpan<byte> ReadSegment(ReadOnlySpan<byte> data, ref int position)
    {
        if (position + 2 > data.Length)
        {
            throw new InvalidDataException("JPEG 2000 marker segment is truncated");
        }

        int length = BinaryPrimitives.ReadUInt16BigEndian(data[position..]);
        if (length < 2 || position + length > data.Length)
        {
            throw new InvalidDataException("JPEG 2000 marker segment length is invalid");
        }

        var payload = data.Slice(position + 2, length - 2);
        position += length;
        return payload;
    }
}
