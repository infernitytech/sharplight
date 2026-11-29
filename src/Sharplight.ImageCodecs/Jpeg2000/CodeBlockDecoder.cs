using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// EBCOT tier-1 decoding of one code-block (T.800 Annex D): significance propagation, magnitude refinement and cleanup passes,
/// with the bypass, reset, terminate-each-pass, vertically causal and segmentation-symbol options. Coefficients come out
/// scaled by two with OpenJPEG's half-step reconstruction bit, i.e. value = 2 * magnitude + 1 below the last decoded
/// bit-plane. Not thread-safe; reuse one instance per thread.
/// </summary>
/// <remarks>
/// The state is OpenJPEG's: one 32-bit word per column of a 4-row stripe (bordered raster of stripes, see <see cref="Prepare"/>) holding
/// the significance of the 3 x 6 samples around the column (rows -1..4, columns x-1..x+1), the signs of rows -1..4 and the refined /
/// visited bits of rows 0..3. Row <c>r</c>'s 3 x 3 neighbourhood is then <c>word &gt;&gt; 3r</c> (bit 4 = the sample itself), a column
/// with nothing to do is one test, and the MQ registers live in locals for a whole pass.
/// </remarks>
internal sealed unsafe class CodeBlockDecoder
{
    private const int SignContextBase = 9;
    private const int FirstRefinementContext = 14;
    private const int RefinementWithNeighboursContext = 15;
    private const int LaterRefinementContext = 16;
    private const int StripeHeight = 4;
    private const int RawStartPlaneDistance = 4;
    private const int MaxBitPlanes = 31;

    // Bits of a column word shifted right by 3 * row: the 3 x 3 neighbourhood (NW N NE / W self E / SW S SE in bits 0-8), the sample's sign,
    // refined and visited bits. The north neighbour's sign is bit 16 (bit 18 of the unshifted word for row 0), the south one's bit 22.
    private const uint Self = 1u << 4;
    private const uint Neighbours = 0x1EF;
    private const uint CausalNeighbours = 0x02F;
    private const int SignBit = 19;
    private const uint Refined = 1u << 20;
    private const uint Visited = 1u << 21;
    private const int SouthSignBit = 22;
    private const int RowZeroNorthSignBit = 18;

    // Unshifted column word masks.
    private const uint SelfRows = (Self << 0) | (Self << 3) | (Self << 6) | (Self << 9);
    private const uint VisitedRows = (Visited << 0) | (Visited << 3) | (Visited << 6) | (Visited << 9);
    private const uint NextStripeBits = (0x1C0u << 9) | (1u << 31);

    // Sign context lookup index (see BuildSignContexts): significance of N W E S in bits 1, 3, 5, 7 (as in the neighbourhood), their
    // signs in bits 0, 2, 4, 6.
    private const uint CardinalSignificance = 0xAA;
    private const uint CausalCardinalSignificance = 0x2A;

    // The 8-bit neighbour masks the context rules are written in.
    private const int West = 1;
    private const int East = 2;
    private const int North = 4;
    private const int South = 8;
    private const int NorthWest = 16;
    private const int NorthEast = 32;
    private const int SouthWest = 64;
    private const int SouthEast = 128;
    private const int ContextTableSize = 512;

    // Native memory for the life of the process, so the JIT folds the table addresses into the passes as constants.
    private static readonly byte* ZeroCodingContexts = BuildZeroCodingContexts();
    private static readonly byte* SignContexts = BuildSignContexts();

    private readonly MqDecoder mq = new();
    private readonly RawBitDecoder raw = new();
    private int[] coefficients = [];
    private uint[] flags = [];
    private int* coefficientPointer;
    private uint* flagPointer;
    private int width;
    private int height;
    private int flagStride;
    private int orientationOffset;
    private int causalRow;

    /// <summary>Decodes <paramref name="block"/> of a sub-band with orientation <paramref name="orientation"/>.</summary>
    /// <param name="block">The code-block with its received segments.</param>
    /// <param name="orientation">0 = LL, 1 = HL, 2 = LH, 3 = HH.</param>
    /// <param name="style">The code-block style flags.</param>
    /// <param name="regionOfInterestShift">The RGN max-shift value (raises the number of bit-planes).</param>
    /// <returns>Width x height coefficients in raster order (valid until the next call).</returns>
    /// <exception cref="NotSupportedException">The code-block has 31 or more bit-planes.</exception>
    public int[] Decode(CodeBlock block, int orientation, CodeBlockStyles style, int regionOfInterestShift)
    {
        Prepare(block.Width, block.Height, orientation, style);
        int bitPlanes = block.BitPlanes;
        int planePlusOne = regionOfInterestShift + bitPlanes;
        if (planePlusOne >= MaxBitPlanes)
        {
            throw new NotSupportedException($"JPEG 2000 code-blocks with {planePlusOne} bit-planes are not supported");
        }

        var segmentData = block.Data;
        bool bypass = (style & CodeBlockStyles.Bypass) != 0;
        bool reset = (style & CodeBlockStyles.ResetContexts) != 0;
        bool segmentationSymbols = (style & CodeBlockStyles.SegmentationSymbols) != 0;
        int passType = 2;
        int offset = 0;
        mq.ResetContexts();
        foreach (var segment in block.Segments)
        {
            bool isRaw = bypass && planePlusOne <= bitPlanes - RawStartPlaneDistance && passType < 2;
            if (segment.PassCount > 0 && planePlusOne >= 1)
            {
                if (isRaw)
                {
                    raw.Start(segmentData.Slice(offset, segment.Length));
                }
                else
                {
                    mq.Start(segmentData.Slice(offset, segment.Length));
                }
            }

            for (int pass = 0; pass < segment.PassCount && planePlusOne >= 1; pass++)
            {
                RunPass(passType, planePlusOne, isRaw, segmentationSymbols);
                if (reset && !isRaw)
                {
                    mq.ResetContexts();
                }

                passType++;
                if (passType == 3)
                {
                    passType = 0;
                    planePlusOne--;
                }
            }

            offset += segment.Length;
        }

        return coefficients;
    }

    /// <summary>Runs one coding pass at bit-plane <paramref name="planePlusOne"/> - 1.</summary>
    private void RunPass(int passType, int planePlusOne, bool isRaw, bool segmentationSymbols)
    {
        switch (passType)
        {
            case 0:
                if (isRaw)
                {
                    RawSignificancePropagation(planePlusOne);
                }
                else
                {
                    SignificancePropagation(planePlusOne);
                }

                break;
            case 1:
                if (isRaw)
                {
                    RawMagnitudeRefinement(planePlusOne);
                }
                else
                {
                    MagnitudeRefinement(planePlusOne);
                }

                break;
            default:
                Cleanup(planePlusOne);
                if (segmentationSymbols)
                {
                    for (int i = 0; i < 4; i++)
                    {
                        mq.Decode(MqDecoder.UniformContext);
                    }
                }

                break;
        }
    }

    /// <summary>Resizes and clears the state for a new code-block.</summary>
    /// <remarks>The flag raster has one border column on each side and one border stripe above and below, so updates need no checks.</remarks>
    private void Prepare(int blockWidth, int blockHeight, int orientation, CodeBlockStyles style)
    {
        width = blockWidth;
        height = blockHeight;
        flagStride = blockWidth + 2;
        int stripes = (blockHeight + StripeHeight - 1) / StripeHeight;
        int sampleCount = blockWidth * blockHeight;
        int flagCount = flagStride * (stripes + 2);
        if (coefficients.Length < sampleCount)
        {
            coefficients = GC.AllocateArray<int>(sampleCount, pinned: true);
            coefficientPointer = (int*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(coefficients));
        }

        if (flags.Length < flagCount)
        {
            flags = GC.AllocateArray<uint>(flagCount, pinned: true);
            flagPointer = (uint*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(flags));
        }

        Array.Clear(coefficients, 0, sampleCount);
        Array.Clear(flags, 0, flagCount);
        orientationOffset = orientation * ContextTableSize;
        causalRow = (style & CodeBlockStyles.VerticallyCausal) != 0 ? StripeHeight - 1 : -1;
    }

    /// <summary>Significance propagation pass: insignificant samples with a significant neighbour.</summary>
    private void SignificancePropagation(int planePlusOne)
    {
        int one = 1 << planePlusOne;
        int oneAndHalf = one | (one >> 1);
        int causal = causalRow;
        int stride = flagStride;
        int width = this.width;
        int height = this.height;
        uint a = mq.A;
        uint c = mq.C;
        int counter = mq.Counter;
        int position = mq.Position;
        byte* data = mq.Data;
        byte* zeroContexts = ZeroCodingContexts + orientationOffset;
        for (int stripe = 0; stripe * StripeHeight < height; stripe++)
        {
            int rows = Math.Min(StripeHeight, height - (stripe * StripeHeight));
            uint* p = flagPointer + ((stripe + 1) * stride) + 1;
            uint* end = p + width;
            int* column = coefficientPointer + (stripe * StripeHeight * width);
            if (rows == StripeHeight && causal < 0)
            {
                for (; p < end; p++, column++)
                {
                    if (*p == 0)
                    {
                        continue;
                    }

                    SignificanceSample(p, column, 0, false, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                    SignificanceSample(p, column + width, 1, false, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                    SignificanceSample(p, column + (2 * width), 2, false, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                    SignificanceSample(p, column + (3 * width), 3, false, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                }

                continue;
            }

            for (; p < end; p++, column++)
            {
                if (*p == 0)
                {
                    continue;
                }

                for (int row = 0; row < rows; row++)
                {
                    SignificanceSample(p, column + (row * width), row, row == causal, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                }
            }
        }

        mq.A = a;
        mq.C = c;
        mq.Counter = counter;
        mq.Position = position;
    }

    /// <summary>One sample of the significance propagation pass (row <paramref name="row"/> of the column word at <paramref name="p"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SignificanceSample(
        uint* p, int* sample, int row, bool causalRow, int oneAndHalf, int stride, byte* zeroContexts, byte* data, ref uint a, ref uint c, ref int counter, ref int position)
    {
        uint neighbourhood = *p >> (3 * row);
        uint neighbours = neighbourhood & (causalRow ? CausalNeighbours : Neighbours);
        if ((neighbourhood & (Self | Visited)) != 0 || neighbours == 0)
        {
            return;
        }

        if (MqDecoder.Decode(zeroContexts[neighbours], data, ref a, ref c, ref counter, ref position) != 0)
        {
            DecodeSign(p, sample, row, causalRow, oneAndHalf, stride, data, ref a, ref c, ref counter, ref position);
        }

        *p |= Visited << (3 * row);
    }

    /// <summary>Decodes the sign of a newly significant sample, sets it to 1.5 times the bit-plane and records it in the column words.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DecodeSign(
        uint* p, int* sample, int row, bool causalRow, int oneAndHalf, int stride, byte* data, ref uint a, ref uint c, ref int counter, ref int position)
    {
        int entry = SignContexts[SignContextIndex(p, row, causalRow)];
        int negative = MqDecoder.Decode(entry >> 1, data, ref a, ref c, ref counter, ref position) ^ (entry & 1);
        *sample = negative != 0 ? -oneAndHalf : oneAndHalf;
        MarkSignificant(p, row, negative, stride);
    }

    /// <summary>Magnitude refinement pass: samples that were significant before this bit-plane.</summary>
    private void MagnitudeRefinement(int planePlusOne)
    {
        int half = (1 << planePlusOne) >> 1;
        int causal = causalRow;
        int stride = flagStride;
        int width = this.width;
        int height = this.height;
        uint a = mq.A;
        uint c = mq.C;
        int counter = mq.Counter;
        int position = mq.Position;
        byte* data = mq.Data;
        for (int stripe = 0; stripe * StripeHeight < height; stripe++)
        {
            int rows = Math.Min(StripeHeight, height - (stripe * StripeHeight));
            uint* p = flagPointer + ((stripe + 1) * stride) + 1;
            uint* end = p + width;
            int* column = coefficientPointer + (stripe * StripeHeight * width);
            if (rows == StripeHeight && causal < 0)
            {
                for (; p < end; p++, column++)
                {
                    uint word = *p;
                    if ((word & SelfRows) == 0)
                    {
                        continue;
                    }

                    RefinementSample(ref word, column, 0, false, half, data, ref a, ref c, ref counter, ref position);
                    RefinementSample(ref word, column + width, 1, false, half, data, ref a, ref c, ref counter, ref position);
                    RefinementSample(ref word, column + (2 * width), 2, false, half, data, ref a, ref c, ref counter, ref position);
                    RefinementSample(ref word, column + (3 * width), 3, false, half, data, ref a, ref c, ref counter, ref position);
                    *p = word;
                }

                continue;
            }

            for (; p < end; p++, column++)
            {
                uint word = *p;
                if ((word & SelfRows) == 0)
                {
                    continue;
                }

                for (int row = 0; row < rows; row++)
                {
                    RefinementSample(ref word, column + (row * width), row, row == causal, half, data, ref a, ref c, ref counter, ref position);
                }

                *p = word;
            }
        }

        mq.A = a;
        mq.C = c;
        mq.Counter = counter;
        mq.Position = position;
    }

    /// <summary>One sample of the magnitude refinement pass (row <paramref name="row"/> of the column word <paramref name="word"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RefinementSample(
        ref uint word, int* sample, int row, bool causalRow, int half, byte* data, ref uint a, ref uint c, ref int counter, ref int position)
    {
        uint neighbourhood = word >> (3 * row);
        if ((neighbourhood & (Self | Visited)) != Self)
        {
            return;
        }

        int context = (neighbourhood & Refined) != 0 ? LaterRefinementContext
            : (neighbourhood & (causalRow ? CausalNeighbours : Neighbours)) != 0 ? RefinementWithNeighboursContext
            : FirstRefinementContext;
        int bit = MqDecoder.Decode(context, data, ref a, ref c, ref counter, ref position);
        int value = *sample;
        *sample = value + ((bit ^ (value >>> 31)) != 0 ? half : -half);
        word |= Refined << (3 * row);
    }

    /// <summary>Cleanup pass: all samples not yet coded in this bit-plane, with run-length coding of empty stripe columns.</summary>
    private void Cleanup(int planePlusOne)
    {
        int one = 1 << planePlusOne;
        int oneAndHalf = one | (one >> 1);
        int causal = causalRow;
        int stride = flagStride;
        int width = this.width;
        int height = this.height;
        uint runLengthMask = causal >= 0 ? ~NextStripeBits : ~0u;
        uint a = mq.A;
        uint c = mq.C;
        int counter = mq.Counter;
        int position = mq.Position;
        byte* data = mq.Data;
        byte* zeroContexts = ZeroCodingContexts + orientationOffset;
        for (int stripe = 0; stripe * StripeHeight < height; stripe++)
        {
            int rows = Math.Min(StripeHeight, height - (stripe * StripeHeight));
            uint* p = flagPointer + ((stripe + 1) * stride) + 1;
            uint* end = p + width;
            int* column = coefficientPointer + (stripe * StripeHeight * width);
            for (; p < end; p++, column++)
            {
                int row = 0;
                if (rows == StripeHeight)
                {
                    if ((*p & runLengthMask) == 0)
                    {
                        // A run-length column: nothing significant, visited or with a significant neighbour, so no visited bits to clear.
                        if (MqDecoder.Decode(MqDecoder.RunLengthContext, data, ref a, ref c, ref counter, ref position) == 0)
                        {
                            continue;
                        }

                        row = MqDecoder.Decode(MqDecoder.UniformContext, data, ref a, ref c, ref counter, ref position) << 1;
                        row |= MqDecoder.Decode(MqDecoder.UniformContext, data, ref a, ref c, ref counter, ref position);
                        DecodeSign(p, column + (row * width), row, row == causal, oneAndHalf, stride, data, ref a, ref c, ref counter, ref position);
                        row++;
                    }
                    else if (causal < 0)
                    {
                        CleanupSample(p, column, 0, false, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                        CleanupSample(p, column + width, 1, false, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                        CleanupSample(p, column + (2 * width), 2, false, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                        CleanupSample(p, column + (3 * width), 3, false, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                        *p &= ~VisitedRows;
                        continue;
                    }
                }

                for (; row < rows; row++)
                {
                    CleanupSample(p, column + (row * width), row, row == causal, oneAndHalf, stride, zeroContexts, data, ref a, ref c, ref counter, ref position);
                }

                *p &= ~VisitedRows;
            }
        }

        mq.A = a;
        mq.C = c;
        mq.Counter = counter;
        mq.Position = position;
    }

    /// <summary>One sample of the cleanup pass outside a run (row <paramref name="row"/> of the column word at <paramref name="p"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CleanupSample(
        uint* p, int* sample, int row, bool causalRow, int oneAndHalf, int stride, byte* zeroContexts, byte* data, ref uint a, ref uint c, ref int counter, ref int position)
    {
        uint neighbourhood = *p >> (3 * row);
        if ((neighbourhood & (Self | Visited)) != 0)
        {
            return;
        }

        uint neighbours = neighbourhood & (causalRow ? CausalNeighbours : Neighbours);
        if (MqDecoder.Decode(zeroContexts[neighbours], data, ref a, ref c, ref counter, ref position) != 0)
        {
            DecodeSign(p, sample, row, causalRow, oneAndHalf, stride, data, ref a, ref c, ref counter, ref position);
        }
    }

    /// <summary>Significance propagation pass of a raw (bypass) segment.</summary>
    private void RawSignificancePropagation(int planePlusOne)
    {
        int one = 1 << planePlusOne;
        int oneAndHalf = one | (one >> 1);
        int causal = causalRow;
        int stride = flagStride;
        int width = this.width;
        int height = this.height;
        int* coefficientBase = coefficientPointer;
        uint* flagBase = flagPointer;
        {
            for (int stripe = 0; stripe * StripeHeight < height; stripe++)
            {
                int rows = Math.Min(StripeHeight, height - (stripe * StripeHeight));
                uint* p = flagBase + ((stripe + 1) * stride) + 1;
                int* column = coefficientBase + (stripe * StripeHeight * width);
                for (int x = 0; x < width; x++, p++, column++)
                {
                    for (int row = 0; row < rows; row++)
                    {
                        uint neighbourhood = *p >> (3 * row);
                        uint neighbours = neighbourhood & (row == causal ? CausalNeighbours : Neighbours);
                        if ((neighbourhood & (Self | Visited)) != 0 || neighbours == 0)
                        {
                            continue;
                        }

                        if (raw.Decode() != 0)
                        {
                            int negative = raw.Decode();
                            column[row * width] = negative != 0 ? -oneAndHalf : oneAndHalf;
                            MarkSignificant(p, row, negative, stride);
                        }

                        *p |= Visited << (3 * row);
                    }
                }
            }
        }
    }

    /// <summary>Magnitude refinement pass of a raw (bypass) segment.</summary>
    private void RawMagnitudeRefinement(int planePlusOne)
    {
        int half = (1 << planePlusOne) >> 1;
        int stride = flagStride;
        int width = this.width;
        int height = this.height;
        int* coefficientBase = coefficientPointer;
        uint* flagBase = flagPointer;
        {
            for (int stripe = 0; stripe * StripeHeight < height; stripe++)
            {
                int rows = Math.Min(StripeHeight, height - (stripe * StripeHeight));
                uint* p = flagBase + ((stripe + 1) * stride) + 1;
                int* column = coefficientBase + (stripe * StripeHeight * width);
                for (int x = 0; x < width; x++, p++, column++)
                {
                    for (int row = 0; row < rows; row++)
                    {
                        uint neighbourhood = *p >> (3 * row);
                        if ((neighbourhood & (Self | Visited)) != Self)
                        {
                            continue;
                        }

                        int bit = raw.Decode();
                        int* sample = column + (row * width);
                        int value = *sample;
                        *sample = value + ((bit ^ (value >>> 31)) != 0 ? half : -half);
                        *p |= Refined << (3 * row);
                    }
                }
            }
        }
    }

    /// <summary>
    /// The <see cref="SignContexts"/> index of row <paramref name="row"/> of the column word at <paramref name="p"/>: the cardinal
    /// neighbours' significance from the word, the west / east signs from the neighbouring columns' words.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint SignContextIndex(uint* p, int row, bool causalRow)
    {
        int shift = 3 * row;
        uint word = *p;
        uint neighbourhood = word >> shift;
        uint northSign = (word >> (row == 0 ? RowZeroNorthSignBit : 16 + shift)) & 1;
        uint westSign = (p[-1] >> (SignBit + shift)) & 1;
        uint eastSign = (p[1] >> (SignBit + shift)) & 1;
        uint index = northSign | (westSign << 2) | (eastSign << 4);
        if (causalRow)
        {
            return index | (neighbourhood & CausalCardinalSignificance);
        }

        return index | (neighbourhood & CardinalSignificance) | (((neighbourhood >> SouthSignBit) & 1) << 6);
    }

    /// <summary>Records a newly significant sample (row <paramref name="row"/> of the column at <paramref name="p"/>) in the words that see it.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MarkSignificant(uint* p, int row, int negative, int stride)
    {
        int shift = 3 * row;
        p[-1] |= 1u << (5 + shift);
        p[0] |= (1u << (4 + shift)) | ((uint)negative << (SignBit + shift));
        p[1] |= 1u << (3 + shift);
        if (row == 0)
        {
            uint* up = p - stride;
            up[-1] |= 1u << 17;
            up[0] |= (1u << 16) | ((uint)negative << 31);
            up[1] |= 1u << 15;
        }
        else if (row == StripeHeight - 1)
        {
            uint* down = p + stride;
            down[-1] |= 1u << 2;
            down[0] |= (1u << 1) | ((uint)negative << RowZeroNorthSignBit);
            down[1] |= 1u;
        }
    }

    /// <summary>
    /// The sign coding context and XOR bit (T.800 Table D.3) per <see cref="SignContextIndex"/>; entries are <c>context &lt;&lt; 1 | flip</c>.
    /// </summary>
    private static byte* BuildSignContexts()
    {
        var table = (byte*)NativeMemory.Alloc(256);
        for (int index = 0; index < 256; index++)
        {
            int horizontal = Math.Clamp(Contribution(index, 3, 2) + Contribution(index, 5, 4), -1, 1);
            int vertical = Math.Clamp(Contribution(index, 1, 0) + Contribution(index, 7, 6), -1, 1);
            int flip = horizontal < 0 || (horizontal == 0 && vertical < 0) ? 1 : 0;
            int h = Math.Abs(horizontal);
            int v = flip != 0 ? -vertical : vertical;
            int offset = h == 0 ? (v == 0 ? 0 : 1) : 3 + v;
            table[index] = (byte)(((SignContextBase + offset) << 1) | flip);
        }

        return table;
    }

    /// <summary>+1 / -1 for a significant positive / negative neighbour (significance and sign bit numbers given), 0 otherwise.</summary>
    private static int Contribution(int index, int significanceBit, int signBit)
    {
        if (((index >> significanceBit) & 1) == 0)
        {
            return 0;
        }

        return ((index >> signBit) & 1) != 0 ? -1 : 1;
    }

    /// <summary>
    /// Builds the zero coding context tables (T.800 Table D.1), 512 entries per orientation indexed by the 3 x 3 neighbourhood bits of a
    /// column word (the sample's own bit 4 is ignored).
    /// </summary>
    private static byte* BuildZeroCodingContexts()
    {
        // Neighbourhood bit -> 8-bit neighbour mask.
        ReadOnlySpan<int> map = [NorthWest, North, NorthEast, West, 0, East, SouthWest, South, SouthEast];
        var tables = (byte*)NativeMemory.Alloc(4 * ContextTableSize);
        for (int orientation = 0; orientation < 4; orientation++)
        {
            for (int neighbourhood = 0; neighbourhood < ContextTableSize; neighbourhood++)
            {
                int mask = 0;
                for (int bit = 0; bit < map.Length; bit++)
                {
                    if (((neighbourhood >> bit) & 1) != 0)
                    {
                        mask |= map[bit];
                    }
                }

                int h = ((mask & West) != 0 ? 1 : 0) + ((mask & East) != 0 ? 1 : 0);
                int v = ((mask & North) != 0 ? 1 : 0) + ((mask & South) != 0 ? 1 : 0);
                int d = System.Numerics.BitOperations.PopCount((uint)mask & (NorthWest | NorthEast | SouthWest | SouthEast));
                tables[(orientation * ContextTableSize) + neighbourhood] = orientation switch
                {
                    1 => LowPassContext(v, h, d),
                    3 => HighHighContext(h + v, d),
                    _ => LowPassContext(h, v, d),
                };
            }
        }

        return tables;
    }

    /// <summary>Table D.1 for the LL and LH sub-bands (HL uses it with H and V swapped).</summary>
    private static byte LowPassContext(int h, int v, int d)
    {
        if (h == 2)
        {
            return 8;
        }

        if (h == 1)
        {
            return v >= 1 ? (byte)7 : d >= 1 ? (byte)6 : (byte)5;
        }

        if (v >= 1)
        {
            return v == 2 ? (byte)4 : (byte)3;
        }

        return d >= 2 ? (byte)2 : (byte)d;
    }

    /// <summary>Table D.1 for the HH sub-band.</summary>
    private static byte HighHighContext(int horizontalPlusVertical, int d)
    {
        if (d >= 3)
        {
            return 8;
        }

        if (d == 2)
        {
            return horizontalPlusVertical >= 1 ? (byte)7 : (byte)6;
        }

        if (d == 1)
        {
            return horizontalPlusVertical >= 2 ? (byte)5 : horizontalPlusVertical == 1 ? (byte)4 : (byte)3;
        }

        return horizontalPlusVertical >= 2 ? (byte)2 : (byte)horizontalPlusVertical;
    }
}
