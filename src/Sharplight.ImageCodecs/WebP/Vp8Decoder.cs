namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// Decodes a VP8 key frame (the payload of a WebP <c>VP8 </c> chunk, RFC 6386) to RGB with libwebp's arithmetic: the frame is
/// reconstructed unfiltered, loop-filtered in macroblock raster order, then converted with fancy upsampling.
/// </summary>
internal sealed class Vp8Decoder
{
    private const int SegmentCount = 4;
    private const int ProbabilityCount = 4 * 8 * 3 * 11;
    private const int WorkStride = 32;
    private const int LumaOrigin = WorkStride + 8;
    private const int ChromaStride = 16;
    private const int ChromaOrigin = ChromaStride + 4;
    private const int FilterNone = 0;
    private const int FilterSimple = 1;

    private readonly byte[] data;
    private readonly int[] segmentQuantizer = new int[SegmentCount];
    private readonly int[] segmentFilterLevel = new int[SegmentCount];
    private readonly byte[] segmentProbabilities = [255, 255, 255];
    private readonly int[] referenceFilterDelta = new int[4];
    private readonly int[] modeFilterDelta = new int[4];
    private readonly Vp8QuantMatrix[] quantizers = new Vp8QuantMatrix[SegmentCount];
    private readonly Vp8FilterInfo[] filterStrengths = new Vp8FilterInfo[SegmentCount * 2];
    private readonly byte[] probabilities = new byte[ProbabilityCount];
    private readonly short[] coefficients = new short[384];
    private readonly byte[] subblockModes = new byte[16];
    private readonly byte[] intraLeft = new byte[4];
    private readonly byte[] workLuma = new byte[WorkStride * 17];
    private readonly byte[] workU = new byte[ChromaStride * 9];
    private readonly byte[] workV = new byte[ChromaStride * 9];

    private int width;
    private int height;
    private int macroblockColumns;
    private int macroblockRows;
    private Vp8BoolDecoder header = null!;
    private Vp8BoolDecoder[] partitions = [];
    private bool useSegments;
    private bool updateSegmentMap;
    private bool absoluteSegmentValues = true;
    private bool simpleFilter;
    private int filterLevel;
    private int sharpness;
    private bool useFilterDeltas;
    private int filterType;
    private bool useSkipProbability;
    private int skipProbability;
    private byte[] lumaPlane = [];
    private byte[] uPlane = [];
    private byte[] vPlane = [];
    private int lumaStride;
    private int chromaStride;
    private byte[] intraTop = [];
    private byte[] nonZeroTop = [];
    private byte[] nonZeroDcTop = [];
    private int nonZeroLeft;
    private int nonZeroDcLeft;
    private Vp8FilterInfo[] macroblockFilters = [];

    private Vp8Decoder(byte[] data)
    {
        this.data = data;
    }

    /// <summary>Reads the frame dimensions from a VP8 key-frame header without decoding.</summary>
    /// <exception cref="InvalidDataException">The data is not a VP8 key frame.</exception>
    public static (int Width, int Height) ReadSize(ReadOnlySpan<byte> data)
    {
        if (data.Length < 10)
        {
            throw new InvalidDataException("VP8 frame header is truncated.");
        }

        if ((data[0] & 1) != 0)
        {
            throw new InvalidDataException("VP8 frame is not a key frame.");
        }

        if (data[3] != 0x9d || data[4] != 0x01 || data[5] != 0x2a)
        {
            throw new InvalidDataException("VP8 key frame start code is missing.");
        }

        int frameWidth = (data[6] | (data[7] << 8)) & 0x3fff;
        int frameHeight = (data[8] | (data[9] << 8)) & 0x3fff;
        if (frameWidth == 0 || frameHeight == 0)
        {
            throw new InvalidDataException("VP8 frame has zero size.");
        }

        return (frameWidth, frameHeight);
    }

    /// <summary>Decodes a VP8 key frame to interleaved RGB.</summary>
    /// <param name="data">The VP8 chunk payload.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked before the planes are allocated.</param>
    /// <exception cref="InvalidDataException">The bitstream is malformed or truncated.</exception>
    /// <exception cref="ImageTooLargeException">The frame header declares more than <paramref name="maxPixels"/> pixels.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        (int width, int height) = ReadSize(data);
        PixelLimit.Check("WebP (VP8)", width, height, maxPixels);
        var decoder = new Vp8Decoder(data.ToArray());
        decoder.ParseHeaders();
        decoder.DecodeMacroblocks();
        if (decoder.filterType != FilterNone)
        {
            decoder.ApplyLoopFilter();
        }

        byte[] rgb = Vp8YuvToRgb.Convert(
            decoder.lumaPlane, decoder.lumaStride, decoder.uPlane, decoder.vPlane, decoder.chromaStride, decoder.width, decoder.height);
        return new DecodedImage(decoder.width, decoder.height, 3, rgb);
    }

    private void ParseHeaders()
    {
        (width, height) = ReadSize(data);
        int tag = data[0] | (data[1] << 8) | (data[2] << 16);
        int profile = (tag >> 1) & 7;
        bool show = ((tag >> 4) & 1) != 0;
        int firstPartitionSize = tag >> 5;
        if (profile > 3)
        {
            throw new InvalidDataException($"VP8 profile {profile} is invalid.");
        }

        if (!show)
        {
            throw new InvalidDataException("VP8 frame is not displayable.");
        }

        const int firstPartitionStart = 10;
        if (firstPartitionSize > data.Length - firstPartitionStart)
        {
            throw new InvalidDataException("VP8 first partition is truncated.");
        }

        macroblockColumns = (width + 15) >> 4;
        macroblockRows = (height + 15) >> 4;
        header = new Vp8BoolDecoder(data, firstPartitionStart, firstPartitionSize);
        header.ReadFlag();
        header.ReadFlag();
        ParseSegmentHeader();
        ParseFilterHeader();
        ThrowIfPastEnd(header, "VP8 frame header is truncated.");
        ParsePartitions(firstPartitionStart + firstPartitionSize);
        ParseQuantizers();
        header.ReadFlag();
        ParseProbabilities();
        ComputeFilterStrengths();
    }

    private void ParseSegmentHeader()
    {
        useSegments = header.ReadFlag();
        if (!useSegments)
        {
            updateSegmentMap = false;
            return;
        }

        updateSegmentMap = header.ReadFlag();
        if (header.ReadFlag())
        {
            absoluteSegmentValues = header.ReadFlag();
            for (int s = 0; s < SegmentCount; s++)
            {
                segmentQuantizer[s] = header.ReadOptionalSigned(7);
            }

            for (int s = 0; s < SegmentCount; s++)
            {
                segmentFilterLevel[s] = header.ReadOptionalSigned(6);
            }
        }

        if (updateSegmentMap)
        {
            for (int i = 0; i < segmentProbabilities.Length; i++)
            {
                segmentProbabilities[i] = header.ReadFlag() ? (byte)header.ReadLiteral(8) : (byte)255;
            }
        }
    }

    private void ParseFilterHeader()
    {
        simpleFilter = header.ReadFlag();
        filterLevel = header.ReadLiteral(6);
        sharpness = header.ReadLiteral(3);
        useFilterDeltas = header.ReadFlag();
        if (useFilterDeltas && header.ReadFlag())
        {
            for (int i = 0; i < referenceFilterDelta.Length; i++)
            {
                if (header.ReadFlag())
                {
                    referenceFilterDelta[i] = header.ReadSigned(6);
                }
            }

            for (int i = 0; i < modeFilterDelta.Length; i++)
            {
                if (header.ReadFlag())
                {
                    modeFilterDelta[i] = header.ReadSigned(6);
                }
            }
        }

        filterType = filterLevel == 0 ? FilterNone : simpleFilter ? FilterSimple : 2;
    }

    private void ParsePartitions(int start)
    {
        int count = 1 << header.ReadLiteral(2);
        int last = count - 1;
        int sizeLeft = data.Length - start;
        if (sizeLeft < 3 * last)
        {
            throw new InvalidDataException("VP8 partition sizes are truncated.");
        }

        partitions = new Vp8BoolDecoder[count];
        int sizes = start;
        int partitionStart = start + 3 * last;
        sizeLeft -= 3 * last;
        for (int p = 0; p < last; p++)
        {
            int size = data[sizes] | (data[sizes + 1] << 8) | (data[sizes + 2] << 16);
            size = Math.Min(size, sizeLeft);
            partitions[p] = new Vp8BoolDecoder(data, partitionStart, size);
            partitionStart += size;
            sizeLeft -= size;
            sizes += 3;
        }

        partitions[last] = new Vp8BoolDecoder(data, partitionStart, sizeLeft);
        if (partitionStart >= data.Length)
        {
            throw new InvalidDataException("VP8 token partition is missing.");
        }
    }

    private void ParseQuantizers()
    {
        int baseIndex = header.ReadLiteral(7);
        int y1DcDelta = header.ReadOptionalSigned(4);
        int y2DcDelta = header.ReadOptionalSigned(4);
        int y2AcDelta = header.ReadOptionalSigned(4);
        int uvDcDelta = header.ReadOptionalSigned(4);
        int uvAcDelta = header.ReadOptionalSigned(4);
        for (int s = 0; s < SegmentCount; s++)
        {
            int q = baseIndex;
            if (useSegments)
            {
                q = segmentQuantizer[s] + (absoluteSegmentValues ? 0 : baseIndex);
            }

            int y2Ac = Vp8Tables.AcQuantizer[ClampIndex(q + y2AcDelta, 127)] * 101581 >> 16;
            quantizers[s] = new Vp8QuantMatrix(
                Y1Dc: Vp8Tables.DcQuantizer[ClampIndex(q + y1DcDelta, 127)],
                Y1Ac: Vp8Tables.AcQuantizer[ClampIndex(q, 127)],
                Y2Dc: Vp8Tables.DcQuantizer[ClampIndex(q + y2DcDelta, 127)] * 2,
                Y2Ac: Math.Max(y2Ac, 8),
                UvDc: Vp8Tables.DcQuantizer[ClampIndex(q + uvDcDelta, 117)],
                UvAc: Vp8Tables.AcQuantizer[ClampIndex(q + uvAcDelta, 127)]);
        }
    }

    private void ParseProbabilities()
    {
        ReadOnlySpan<byte> updates = Vp8Tables.CoefficientUpdateProbabilities;
        ReadOnlySpan<byte> defaults = Vp8Tables.DefaultCoefficientProbabilities;
        for (int i = 0; i < ProbabilityCount; i++)
        {
            probabilities[i] = header.ReadBit(updates[i]) ? (byte)header.ReadLiteral(8) : defaults[i];
        }

        useSkipProbability = header.ReadFlag();
        if (useSkipProbability)
        {
            skipProbability = header.ReadLiteral(8);
        }
    }

    /// <summary>Per segment and macroblock kind (16x16 / 4x4) filter parameters, as libwebp precomputes them.</summary>
    private void ComputeFilterStrengths()
    {
        if (filterType == FilterNone)
        {
            return;
        }

        for (int s = 0; s < SegmentCount; s++)
        {
            int baseLevel = filterLevel;
            if (useSegments)
            {
                baseLevel = segmentFilterLevel[s] + (absoluteSegmentValues ? 0 : filterLevel);
            }

            for (int subblocks = 0; subblocks <= 1; subblocks++)
            {
                int level = baseLevel;
                if (useFilterDeltas)
                {
                    level += referenceFilterDelta[0];
                    if (subblocks == 1)
                    {
                        level += modeFilterDelta[0];
                    }
                }

                level = Math.Clamp(level, 0, 63);
                Vp8FilterInfo info = new(0, 0, subblocks == 1, 0);
                if (level > 0)
                {
                    int interior = level;
                    if (sharpness > 0)
                    {
                        interior >>= sharpness > 4 ? 2 : 1;
                        interior = Math.Min(interior, 9 - sharpness);
                    }

                    interior = Math.Max(interior, 1);
                    int hev = level >= 40 ? 2 : level >= 15 ? 1 : 0;
                    info = new Vp8FilterInfo(2 * level + interior, interior, subblocks == 1, hev);
                }

                filterStrengths[s * 2 + subblocks] = info;
            }
        }
    }

    private void DecodeMacroblocks()
    {
        lumaStride = macroblockColumns * 16;
        chromaStride = macroblockColumns * 8;
        lumaPlane = new byte[lumaStride * macroblockRows * 16];
        uPlane = new byte[chromaStride * macroblockRows * 8];
        vPlane = new byte[chromaStride * macroblockRows * 8];
        intraTop = new byte[macroblockColumns * 4];
        nonZeroTop = new byte[macroblockColumns];
        nonZeroDcTop = new byte[macroblockColumns];
        macroblockFilters = new Vp8FilterInfo[macroblockColumns * macroblockRows];
        for (int mbY = 0; mbY < macroblockRows; mbY++)
        {
            Vp8BoolDecoder tokens = partitions[mbY & (partitions.Length - 1)];
            Array.Clear(intraLeft);
            nonZeroLeft = 0;
            nonZeroDcLeft = 0;
            for (int mbX = 0; mbX < macroblockColumns; mbX++)
            {
                DecodeMacroblock(mbX, mbY, tokens);
                ThrowIfPastEnd(tokens, "VP8 token partition is truncated.");
            }

            ThrowIfPastEnd(header, "VP8 first partition is truncated.");
        }
    }

    private void DecodeMacroblock(int mbX, int mbY, Vp8BoolDecoder tokens)
    {
        int segment = 0;
        if (updateSegmentMap)
        {
            segment = !header.ReadBit(segmentProbabilities[0])
                ? (header.ReadBit(segmentProbabilities[1]) ? 1 : 0)
                : (header.ReadBit(segmentProbabilities[2]) ? 3 : 2);
        }

        bool skip = useSkipProbability && header.ReadBit(skipProbability);
        bool subblockPrediction = !header.ReadBit(145);
        Vp8PredictionMode lumaMode = Vp8PredictionMode.Dc;
        if (subblockPrediction)
        {
            ReadSubblockModes(mbX);
        }
        else
        {
            lumaMode = header.ReadBit(156)
                ? (header.ReadBit(128) ? Vp8PredictionMode.TrueMotion : Vp8PredictionMode.Horizontal)
                : (header.ReadBit(163) ? Vp8PredictionMode.Vertical : Vp8PredictionMode.Dc);
            intraTop.AsSpan(mbX * 4, 4).Fill((byte)lumaMode);
            intraLeft.AsSpan().Fill((byte)lumaMode);
        }

        Vp8PredictionMode chromaMode = !header.ReadBit(142) ? Vp8PredictionMode.Dc
            : !header.ReadBit(114) ? Vp8PredictionMode.Vertical
            : header.ReadBit(183) ? Vp8PredictionMode.TrueMotion
            : Vp8PredictionMode.Horizontal;

        bool allZero = true;
        if (!skip)
        {
            allZero = ParseResiduals(mbX, subblockPrediction, quantizers[segment], tokens);
        }
        else
        {
            nonZeroTop[mbX] = 0;
            nonZeroLeft = 0;
            if (!subblockPrediction)
            {
                nonZeroDcTop[mbX] = 0;
                nonZeroDcLeft = 0;
            }
        }

        if (filterType != FilterNone)
        {
            Vp8FilterInfo info = filterStrengths[segment * 2 + (subblockPrediction ? 1 : 0)];
            macroblockFilters[mbY * macroblockColumns + mbX] = allZero ? info : info with { FilterInner = true };
        }

        Reconstruct(mbX, mbY, subblockPrediction, lumaMode, chromaMode, !allZero);
    }

    private void ReadSubblockModes(int mbX)
    {
        ReadOnlySpan<byte> modeProbabilities = Vp8Tables.SubblockModeProbabilities;
        ReadOnlySpan<sbyte> tree = Vp8Tables.SubblockModeTree;
        for (int y = 0; y < 4; y++)
        {
            int mode = intraLeft[y];
            for (int x = 0; x < 4; x++)
            {
                int p = (intraTop[mbX * 4 + x] * 10 + mode) * 9;
                int node = tree[header.ReadBit(modeProbabilities[p]) ? 1 : 0];
                while (node > 0)
                {
                    node = tree[2 * node + (header.ReadBit(modeProbabilities[p + node]) ? 1 : 0)];
                }

                mode = -node;
                intraTop[mbX * 4 + x] = (byte)mode;
                subblockModes[y * 4 + x] = (byte)mode;
            }

            intraLeft[y] = (byte)mode;
        }
    }

    /// <summary>Reads all coefficients of a macroblock; returns true when every block is zero (libwebp's notion of "skip").</summary>
    private bool ParseResiduals(int mbX, bool subblockPrediction, Vp8QuantMatrix q, Vp8BoolDecoder tokens)
    {
        Array.Clear(coefficients);
        bool nonZero = false;
        int first;
        int lumaType;
        if (!subblockPrediction)
        {
            Span<short> dc = stackalloc short[16];
            dc.Clear();
            int context = nonZeroDcTop[mbX] + nonZeroDcLeft;
            int count = ReadCoefficients(tokens, 1, context, q.Y2Dc, q.Y2Ac, 0, dc);
            byte flag = (byte)(count > 0 ? 1 : 0);
            nonZeroDcTop[mbX] = flag;
            nonZeroDcLeft = flag;
            Vp8Transform.InverseWalshHadamard(dc, coefficients);
            first = 1;
            lumaType = 0;
        }
        else
        {
            first = 0;
            lumaType = 3;
        }

        int top = nonZeroTop[mbX] & 0x0f;
        int left = nonZeroLeft & 0x0f;
        for (int y = 0; y < 4; y++)
        {
            int l = left & 1;
            for (int x = 0; x < 4; x++)
            {
                int offset = (y * 4 + x) * 16;
                int context = l + (top & 1);
                int count = ReadCoefficients(tokens, lumaType, context, q.Y1Dc, q.Y1Ac, first, coefficients.AsSpan(offset, 16));
                l = count > first ? 1 : 0;
                top = (top >> 1) | (l << 7);
                nonZero |= count > 1 || coefficients[offset] != 0;
            }

            top >>= 4;
            left = (left >> 1) | (l << 7);
        }

        int outTop = top;
        int outLeft = left >> 4;
        for (int channel = 0; channel < 4; channel += 2)
        {
            top = nonZeroTop[mbX] >> (4 + channel);
            left = nonZeroLeft >> (4 + channel);
            for (int y = 0; y < 2; y++)
            {
                int l = left & 1;
                for (int x = 0; x < 2; x++)
                {
                    int offset = (16 + channel * 2 + y * 2 + x) * 16;
                    int context = l + (top & 1);
                    int count = ReadCoefficients(tokens, 2, context, q.UvDc, q.UvAc, 0, coefficients.AsSpan(offset, 16));
                    l = count > 0 ? 1 : 0;
                    top = (top >> 1) | (l << 3);
                    nonZero |= count > 1 || coefficients[offset] != 0;
                }

                top >>= 2;
                left = (left >> 1) | (l << 5);
            }

            outTop |= (top << 4) << channel;
            outLeft |= (left & 0xf0) << channel;
        }

        nonZeroTop[mbX] = (byte)outTop;
        nonZeroLeft = outLeft;
        return !nonZero;
    }

    /// <summary>
    /// Reads the tokens of one block from position <paramref name="n"/> on, writing dequantized coefficients in raster order.
    /// Returns the position after the last token read (0 when the block is empty).
    /// </summary>
    private int ReadCoefficients(Vp8BoolDecoder tokens, int type, int context, int dcFactor, int acFactor, int n, Span<short> output)
    {
        ReadOnlySpan<byte> bands = Vp8Tables.Bands;
        int p = ProbabilityIndex(type, bands[n], context);
        for (; n < 16; n++)
        {
            if (!tokens.ReadBit(probabilities[p]))
            {
                return n;
            }

            while (!tokens.ReadBit(probabilities[p + 1]))
            {
                n++;
                if (n == 16)
                {
                    return 16;
                }

                p = ProbabilityIndex(type, bands[n], 0);
            }

            int value;
            int nextBand = bands[n + 1];
            if (!tokens.ReadBit(probabilities[p + 2]))
            {
                value = 1;
                p = ProbabilityIndex(type, nextBand, 1);
            }
            else
            {
                value = ReadLargeValue(tokens, p);
                p = ProbabilityIndex(type, nextBand, 2);
            }

            int factor = n > 0 ? acFactor : dcFactor;
            int signed = tokens.ReadFlag() ? -value : value;
            output[Vp8Tables.Zigzag[n]] = (short)(signed * factor);
        }

        return 16;
    }

    private int ReadLargeValue(Vp8BoolDecoder tokens, int p)
    {
        if (!tokens.ReadBit(probabilities[p + 3]))
        {
            if (!tokens.ReadBit(probabilities[p + 4]))
            {
                return 2;
            }

            return 3 + (tokens.ReadBit(probabilities[p + 5]) ? 1 : 0);
        }

        if (!tokens.ReadBit(probabilities[p + 6]))
        {
            if (!tokens.ReadBit(probabilities[p + 7]))
            {
                return 5 + (tokens.ReadBit(159) ? 1 : 0);
            }

            int v = 7 + 2 * (tokens.ReadBit(165) ? 1 : 0);
            return v + (tokens.ReadBit(145) ? 1 : 0);
        }

        int high = tokens.ReadBit(probabilities[p + 8]) ? 1 : 0;
        int low = tokens.ReadBit(probabilities[p + 9 + high]) ? 1 : 0;
        int category = 2 * high + low;
        int extra = 0;
        foreach (byte probability in Vp8Tables.ExtraBitProbabilities(category))
        {
            extra = 2 * extra + (tokens.ReadBit(probability) ? 1 : 0);
        }

        return extra + 3 + (8 << category);
    }

    private void Reconstruct(int mbX, int mbY, bool subblockPrediction, Vp8PredictionMode lumaMode, Vp8PredictionMode chromaMode, bool addResidual)
    {
        bool hasTop = mbY > 0;
        bool hasLeft = mbX > 0;
        LoadEdges(workLuma, LumaOrigin, WorkStride, 16, lumaPlane, lumaStride, mbX, mbY);
        if (subblockPrediction)
        {
            LoadTopRight(mbX, mbY);
            for (int n = 0; n < 16; n++)
            {
                int position = LumaOrigin + (n >> 2) * 4 * WorkStride + (n & 3) * 4;
                Vp8Predictor.PredictSubblock(workLuma, position, WorkStride, (Vp8PredictionMode)subblockModes[n]);
                if (addResidual)
                {
                    Vp8Transform.InverseDctAdd(coefficients, n * 16, workLuma, position, WorkStride);
                }
            }
        }
        else
        {
            Vp8Predictor.PredictBlock(workLuma, LumaOrigin, WorkStride, 16, lumaMode, hasTop, hasLeft);
            if (addResidual)
            {
                for (int n = 0; n < 16; n++)
                {
                    int position = LumaOrigin + (n >> 2) * 4 * WorkStride + (n & 3) * 4;
                    Vp8Transform.InverseDctAdd(coefficients, n * 16, workLuma, position, WorkStride);
                }
            }
        }

        ReconstructChroma(workU, uPlane, 16, mbX, mbY, chromaMode, addResidual);
        ReconstructChroma(workV, vPlane, 20, mbX, mbY, chromaMode, addResidual);
        StoreBlock(workLuma, LumaOrigin, WorkStride, 16, lumaPlane, lumaStride, mbX, mbY);
    }

    private void ReconstructChroma(byte[] work, byte[] plane, int firstBlock, int mbX, int mbY, Vp8PredictionMode mode, bool addResidual)
    {
        LoadEdges(work, ChromaOrigin, ChromaStride, 8, plane, chromaStride, mbX, mbY);
        Vp8Predictor.PredictBlock(work, ChromaOrigin, ChromaStride, 8, mode, mbY > 0, mbX > 0);
        if (addResidual)
        {
            for (int n = 0; n < 4; n++)
            {
                int position = ChromaOrigin + (n >> 1) * 4 * ChromaStride + (n & 1) * 4;
                Vp8Transform.InverseDctAdd(coefficients, (firstBlock + n) * 16, work, position, ChromaStride);
            }
        }

        StoreBlock(work, ChromaOrigin, ChromaStride, 8, plane, chromaStride, mbX, mbY);
    }

    /// <summary>
    /// Fills the work buffer's above row (with above-left) and left column the way libwebp's decoder sees them: 127 above the
    /// first macroblock row (above-left included), 129 left of the first column, else the unfiltered neighbours.
    /// </summary>
    private static void LoadEdges(byte[] work, int origin, int workStride, int size, byte[] plane, int planeStride, int mbX, int mbY)
    {
        int x0 = mbX * size;
        int y0 = mbY * size;
        int above = origin - workStride;
        if (mbY == 0)
        {
            work.AsSpan(above - 1, size + 5).Fill(127);
        }
        else
        {
            int planeAbove = (y0 - 1) * planeStride + x0;
            work[above - 1] = mbX == 0 ? (byte)129 : plane[planeAbove - 1];
            Array.Copy(plane, planeAbove, work, above, size);
        }

        for (int j = 0; j < size; j++)
        {
            work[origin + j * workStride - 1] = mbX == 0 ? (byte)129 : plane[(y0 + j) * planeStride + x0 - 1];
        }
    }

    /// <summary>Above-right pixels of a 4x4-predicted macroblock, replicated beside rows 3, 7 and 11 for the right sub-block column.</summary>
    private void LoadTopRight(int mbX, int mbY)
    {
        int topRight = LumaOrigin - WorkStride + 16;
        if (mbY > 0)
        {
            int planeAbove = (mbY * 16 - 1) * lumaStride + mbX * 16;
            if (mbX == macroblockColumns - 1)
            {
                workLuma.AsSpan(topRight, 4).Fill(lumaPlane[planeAbove + 15]);
            }
            else
            {
                Array.Copy(lumaPlane, planeAbove + 16, workLuma, topRight, 4);
            }
        }

        for (int row = 4; row <= 12; row += 4)
        {
            Array.Copy(workLuma, topRight, workLuma, topRight + row * WorkStride, 4);
        }
    }

    private static void StoreBlock(byte[] work, int origin, int workStride, int size, byte[] plane, int planeStride, int mbX, int mbY)
    {
        int destination = mbY * size * planeStride + mbX * size;
        for (int y = 0; y < size; y++)
        {
            Array.Copy(work, origin + y * workStride, plane, destination + y * planeStride, size);
        }
    }

    private void ApplyLoopFilter()
    {
        for (int mbY = 0; mbY < macroblockRows; mbY++)
        {
            for (int mbX = 0; mbX < macroblockColumns; mbX++)
            {
                Vp8FilterInfo info = macroblockFilters[mbY * macroblockColumns + mbX];
                if (info.Limit == 0)
                {
                    continue;
                }

                if (filterType == FilterSimple)
                {
                    FilterSimpleMacroblock(mbX, mbY, info);
                }
                else
                {
                    FilterNormalMacroblock(mbX, mbY, info);
                }
            }
        }
    }

    private void FilterSimpleMacroblock(int mbX, int mbY, Vp8FilterInfo info)
    {
        int position = mbY * 16 * lumaStride + mbX * 16;
        if (mbX > 0)
        {
            Vp8LoopFilter.SimpleEdge(lumaPlane, position, 1, lumaStride, info.Limit + 4);
        }

        if (info.FilterInner)
        {
            for (int i = 4; i < 16; i += 4)
            {
                Vp8LoopFilter.SimpleEdge(lumaPlane, position + i, 1, lumaStride, info.Limit);
            }
        }

        if (mbY > 0)
        {
            Vp8LoopFilter.SimpleEdge(lumaPlane, position, lumaStride, 1, info.Limit + 4);
        }

        if (info.FilterInner)
        {
            for (int i = 4; i < 16; i += 4)
            {
                Vp8LoopFilter.SimpleEdge(lumaPlane, position + i * lumaStride, lumaStride, 1, info.Limit);
            }
        }
    }

    private void FilterNormalMacroblock(int mbX, int mbY, Vp8FilterInfo info)
    {
        int luma = mbY * 16 * lumaStride + mbX * 16;
        int chroma = mbY * 8 * chromaStride + mbX * 8;
        int edgeLimit = info.Limit + 4;
        int interior = info.InteriorLimit;
        int hev = info.HighEdgeVarianceThreshold;
        if (mbX > 0)
        {
            Vp8LoopFilter.MacroblockEdge(lumaPlane, luma, 1, lumaStride, 16, edgeLimit, interior, hev);
            Vp8LoopFilter.MacroblockEdge(uPlane, chroma, 1, chromaStride, 8, edgeLimit, interior, hev);
            Vp8LoopFilter.MacroblockEdge(vPlane, chroma, 1, chromaStride, 8, edgeLimit, interior, hev);
        }

        if (info.FilterInner)
        {
            for (int i = 4; i < 16; i += 4)
            {
                Vp8LoopFilter.InnerEdge(lumaPlane, luma + i, 1, lumaStride, 16, info.Limit, interior, hev);
            }

            Vp8LoopFilter.InnerEdge(uPlane, chroma + 4, 1, chromaStride, 8, info.Limit, interior, hev);
            Vp8LoopFilter.InnerEdge(vPlane, chroma + 4, 1, chromaStride, 8, info.Limit, interior, hev);
        }

        if (mbY > 0)
        {
            Vp8LoopFilter.MacroblockEdge(lumaPlane, luma, lumaStride, 1, 16, edgeLimit, interior, hev);
            Vp8LoopFilter.MacroblockEdge(uPlane, chroma, chromaStride, 1, 8, edgeLimit, interior, hev);
            Vp8LoopFilter.MacroblockEdge(vPlane, chroma, chromaStride, 1, 8, edgeLimit, interior, hev);
        }

        if (info.FilterInner)
        {
            for (int i = 4; i < 16; i += 4)
            {
                Vp8LoopFilter.InnerEdge(lumaPlane, luma + i * lumaStride, lumaStride, 1, 16, info.Limit, interior, hev);
            }

            Vp8LoopFilter.InnerEdge(uPlane, chroma + 4 * chromaStride, chromaStride, 1, 8, info.Limit, interior, hev);
            Vp8LoopFilter.InnerEdge(vPlane, chroma + 4 * chromaStride, chromaStride, 1, 8, info.Limit, interior, hev);
        }
    }

    private static int ProbabilityIndex(int type, int band, int context) => ((type * 8 + band) * 3 + context) * 11;

    private static int ClampIndex(int value, int max) => value < 0 ? 0 : value > max ? max : value;

    private static void ThrowIfPastEnd(Vp8BoolDecoder decoder, string message)
    {
        if (decoder.IsPastEnd)
        {
            throw new InvalidDataException(message);
        }
    }
}
