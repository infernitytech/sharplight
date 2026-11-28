namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Tier-2 decoding (T.800 Annex B.9 / B.10): reads packet headers and distributes packet bodies to code-blocks.</summary>
/// <param name="data">The concatenated tile-part data of the tile.</param>
/// <param name="components">The tile-components.</param>
/// <param name="codingStyle">The tile's coding style (SOP / EPH use).</param>
internal sealed class PacketDecoder(byte[] data, TileComponent[] components, CodingStyle codingStyle)
{
    private const int SopSegmentLength = 6;
    private const int EphMarkerLength = 2;
    private const int SinglePassSegment = 1;
    private const int BypassFirstSegment = 10;
    private const int BypassRawSegment = 2;
    private const int UnlimitedSegment = 109;

    private int position;

    /// <summary>Decodes the packets in order; packets beyond the end of the data are treated as empty.</summary>
    /// <exception cref="InvalidDataException">A packet body extends past the end of the tile data.</exception>
    public void DecodeAll(IEnumerable<PacketAddress> packets)
    {
        foreach (var packet in packets)
        {
            DecodePacket(packet);
        }
    }

    /// <summary>Decodes one packet.</summary>
    private void DecodePacket(PacketAddress packet)
    {
        var resolution = components[packet.Component].Resolutions[packet.Resolution];
        var style = components[packet.Component].Style.Style;
        if (codingStyle.UsesStartOfPacketMarkers && HasMarker(CodestreamMarker.StartOfPacket))
        {
            position += SopSegmentLength;
        }

        var reader = new PacketHeaderReader(data, position);
        bool present = reader.ReadBit() != 0;
        if (present)
        {
            foreach (var band in resolution.Subbands)
            {
                if (!band.IsEmpty)
                {
                    ReadBandHeader(reader, band, band.Precincts[packet.Precinct], packet.Layer, style);
                }
            }
        }

        reader.AlignToByte();
        position = reader.Position;
        if (codingStyle.UsesEndOfPacketHeaderMarkers && HasMarker(CodestreamMarker.EndOfPacketHeader))
        {
            position += EphMarkerLength;
        }

        if (!present)
        {
            return;
        }

        foreach (var band in resolution.Subbands)
        {
            if (!band.IsEmpty)
            {
                ReadBandBody(band.Precincts[packet.Precinct]);
            }
        }
    }

    /// <summary>Reads the header bits of the code-blocks of one precinct of one sub-band.</summary>
    private static void ReadBandHeader(PacketHeaderReader reader, Subband band, Precinct precinct, int layer, CodeBlockStyles style)
    {
        for (int index = 0; index < precinct.CodeBlocks.Length; index++)
        {
            var block = precinct.CodeBlocks[index];
            bool firstInclusion = block.Segments.Count == 0;
            bool included = firstInclusion ? precinct.InclusionTree.Decode(reader, index, layer + 1) : reader.ReadBit() != 0;
            if (!included)
            {
                continue;
            }

            if (firstInclusion)
            {
                int missing = 0;
                while (!precinct.ZeroBitPlaneTree.Decode(reader, index, missing))
                {
                    missing++;
                }

                block.BitPlanes = band.MagnitudeBitPlanes + 1 - missing;
            }

            int passes = ReadPassCount(reader);
            while (reader.ReadBit() != 0)
            {
                block.LengthBits++;
            }

            ReadSegmentLengths(reader, block, passes, style);
        }
    }

    /// <summary>Assigns <paramref name="passes"/> new coding passes to codeword segments and reads their lengths (T.800 B.10.7).</summary>
    private static void ReadSegmentLengths(PacketHeaderReader reader, CodeBlock block, int passes, CodeBlockStyles style)
    {
        var segments = block.Segments;
        if (segments.Count == 0)
        {
            segments.Add(new CodewordSegment(MaxPassesOfNewSegment(style, null)));
        }
        else if (segments[^1].PassCount == segments[^1].MaxPasses)
        {
            segments.Add(new CodewordSegment(MaxPassesOfNewSegment(style, segments[^1])));
        }

        int segment = segments.Count - 1;
        int remaining = passes;
        while (true)
        {
            int newPasses = Math.Min(segments[segment].MaxPasses - segments[segment].PassCount, remaining);
            int bits = block.LengthBits + FloorLog2(newPasses);
            if (bits > 32)
            {
                throw new InvalidDataException("JPEG 2000 packet header has a segment length wider than 32 bits");
            }

            uint length = reader.ReadBits(bits);
            if (length > int.MaxValue)
            {
                throw new InvalidDataException("JPEG 2000 code-block segment length is out of range");
            }

            block.Pending.Add((segment, newPasses, (int)length));
            remaining -= newPasses;
            if (remaining <= 0)
            {
                break;
            }

            segments.Add(new CodewordSegment(MaxPassesOfNewSegment(style, segments[segment])));
            segment++;
        }
    }

    /// <summary>The pass capacity of a new codeword segment given the code-block style and the previous segment.</summary>
    private static int MaxPassesOfNewSegment(CodeBlockStyles style, CodewordSegment? previous)
    {
        if ((style & CodeBlockStyles.TerminateEachPass) != 0)
        {
            return SinglePassSegment;
        }

        if ((style & CodeBlockStyles.Bypass) != 0)
        {
            if (previous is null)
            {
                return BypassFirstSegment;
            }

            // After the first ten MQ-coded passes, raw (significance + refinement) and MQ (cleanup) segments alternate.
            bool previousWasMq = previous.MaxPasses is SinglePassSegment or BypassFirstSegment;
            return previousWasMq ? BypassRawSegment : SinglePassSegment;
        }

        return UnlimitedSegment;
    }

    /// <summary>Copies the bytes announced by the packet header to the code-blocks of one precinct of one sub-band.</summary>
    private void ReadBandBody(Precinct precinct)
    {
        foreach (var block in precinct.CodeBlocks)
        {
            foreach (var (segment, passes, length) in block.Pending)
            {
                if (length > data.Length - position)
                {
                    throw new InvalidDataException("JPEG 2000 packet body extends past the end of the tile data");
                }

                block.AppendData(data.AsSpan(position, length));
                block.Segments[segment].Length += length;
                block.Segments[segment].PassCount += passes;
                position += length;
            }

            block.Pending.Clear();
        }
    }

    /// <summary>Reads the number of new coding passes (T.800 Table B.4).</summary>
    private static int ReadPassCount(PacketHeaderReader reader)
    {
        if (reader.ReadBit() == 0)
        {
            return 1;
        }

        if (reader.ReadBit() == 0)
        {
            return 2;
        }

        int twoBits = (int)reader.ReadBits(2);
        if (twoBits != 3)
        {
            return 3 + twoBits;
        }

        int fiveBits = (int)reader.ReadBits(5);
        if (fiveBits != 31)
        {
            return 6 + fiveBits;
        }

        return 37 + (int)reader.ReadBits(7);
    }

    /// <summary>Whether the bytes at the current position are <paramref name="marker"/>.</summary>
    private bool HasMarker(int marker)
    {
        return position + 2 <= data.Length && data[position] == marker >> 8 && data[position + 1] == (marker & 0xFF);
    }

    /// <summary>floor(log2(<paramref name="value"/>)) for positive values.</summary>
    private static int FloorLog2(int value)
    {
        return 31 - int.LeadingZeroCount(value);
    }
}
