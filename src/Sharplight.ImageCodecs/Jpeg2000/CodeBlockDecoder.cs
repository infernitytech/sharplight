namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// EBCOT tier-1 decoding of one code-block (T.800 Annex D): significance propagation, magnitude refinement and cleanup passes,
/// with the bypass, reset, terminate-each-pass, vertically causal and segmentation-symbol options. Coefficients come out
/// scaled by two with OpenJPEG's half-step reconstruction bit, i.e. value = 2 * magnitude + 1 below the last decoded
/// bit-plane. Not thread-safe; reuse one instance per thread.
/// </summary>
internal sealed class CodeBlockDecoder
{
    private const int SignContextBase = 9;
    private const int FirstRefinementContext = 14;
    private const int RefinementWithNeighboursContext = 15;
    private const int LaterRefinementContext = 16;
    private const int StripeHeight = 4;
    private const int RawStartPlaneDistance = 4;
    private const int MaxBitPlanes = 31;

    // Per-sample state word (bordered raster, see FlagIndex): significance of the 8 neighbours and sign of the 4 cardinal ones, kept
    // up to date as samples become significant, so a context is one load and a table lookup.
    private const int West = 1;
    private const int East = 2;
    private const int North = 4;
    private const int South = 8;
    private const int NorthWest = 16;
    private const int NorthEast = 32;
    private const int SouthWest = 64;
    private const int SouthEast = 128;
    private const int WestNegative = 256;
    private const int EastNegative = 512;
    private const int NorthNegative = 1024;
    private const int SouthNegative = 2048;
    private const int SignificanceBits = 0xFF;
    private const int BelowBits = South | SouthWest | SouthEast | SouthNegative;

    // The sample's own state, in the same word as its neighbour bits.
    private const int Significant = 1 << 12;
    private const int Visited = 1 << 13;
    private const int Refined = 1 << 14;

    private static readonly byte[][] ZeroCodingContexts = BuildZeroCodingContexts();
    private static readonly byte[] SignContexts = BuildSignContexts();

    private readonly MqDecoder mq = new();
    private readonly RawBitDecoder raw = new();
    private int[] coefficients = [];
    private int[] flags = [];
    private int width;
    private int height;
    private int stride;
    private byte[] zeroContexts = [];
    private bool verticallyCausal;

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

        byte[] segmentData = block.Data.ToArray();
        bool bypass = (style & CodeBlockStyles.Bypass) != 0;
        bool reset = (style & CodeBlockStyles.ResetContexts) != 0;
        bool segmentationSymbols = (style & CodeBlockStyles.SegmentationSymbols) != 0;
        int passType = 2;
        int offset = 0;
        mq.ResetContexts();
        foreach (var segment in block.Segments)
        {
            bool isRaw = bypass && planePlusOne <= bitPlanes - RawStartPlaneDistance && passType < 2;
            if (isRaw)
            {
                raw.Start(segmentData, offset, segment.Length);
            }
            else
            {
                mq.Start(segmentData, offset, segment.Length);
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
                SignificancePropagation(planePlusOne, isRaw);
                break;
            case 1:
                MagnitudeRefinement(planePlusOne, isRaw);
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
    private void Prepare(int blockWidth, int blockHeight, int orientation, CodeBlockStyles style)
    {
        width = blockWidth;
        height = blockHeight;
        stride = blockWidth + 2;
        int sampleCount = blockWidth * blockHeight;
        int flagCount = stride * (blockHeight + 2);
        if (coefficients.Length < sampleCount)
        {
            coefficients = new int[sampleCount];
        }

        if (flags.Length < flagCount)
        {
            flags = new int[flagCount];
        }

        Array.Clear(coefficients, 0, sampleCount);
        Array.Clear(flags, 0, flagCount);
        zeroContexts = ZeroCodingContexts[orientation];
        verticallyCausal = (style & CodeBlockStyles.VerticallyCausal) != 0;
    }

    /// <summary>Significance propagation pass: insignificant samples with a significant neighbour.</summary>
    private void SignificancePropagation(int planePlusOne, bool isRaw)
    {
        int one = 1 << planePlusOne;
        int oneAndHalf = one | (one >> 1);
        for (int stripe = 0; stripe < height; stripe += StripeHeight)
        {
            int stripeEnd = Math.Min(stripe + StripeHeight, height);
            for (int x = 0; x < width; x++)
            {
                for (int y = stripe; y < stripeEnd; y++)
                {
                    int f = FlagIndex(x, y);
                    int word = flags[f];
                    if ((word & (Significant | Visited)) != 0 || (word & SignificanceBits) == 0)
                    {
                        continue;
                    }

                    int context = ZeroCodingContext(f, y);
                    if (context == 0)
                    {
                        continue;
                    }

                    int bit = isRaw ? raw.Decode() : mq.Decode(context);
                    if (bit != 0)
                    {
                        DecodeSign(f, (y * width) + x, y, oneAndHalf, isRaw);
                    }

                    flags[f] |= Visited;
                }
            }
        }
    }

    /// <summary>Magnitude refinement pass: samples that were significant before this bit-plane.</summary>
    private void MagnitudeRefinement(int planePlusOne, bool isRaw)
    {
        int half = (1 << planePlusOne) >> 1;
        for (int stripe = 0; stripe < height; stripe += StripeHeight)
        {
            int stripeEnd = Math.Min(stripe + StripeHeight, height);
            for (int x = 0; x < width; x++)
            {
                for (int y = stripe; y < stripeEnd; y++)
                {
                    int f = FlagIndex(x, y);
                    if ((flags[f] & (Significant | Visited)) != Significant)
                    {
                        continue;
                    }

                    int bit;
                    if (isRaw)
                    {
                        bit = raw.Decode();
                    }
                    else
                    {
                        int context = (flags[f] & Refined) != 0 ? LaterRefinementContext
                            : ZeroCodingContext(f, y) != 0 ? RefinementWithNeighboursContext : FirstRefinementContext;
                        bit = mq.Decode(context);
                    }

                    int index = (y * width) + x;
                    int negative = coefficients[index] < 0 ? 1 : 0;
                    coefficients[index] += (bit ^ negative) != 0 ? half : -half;
                    flags[f] |= Refined;
                }
            }
        }
    }

    /// <summary>Cleanup pass: all samples not yet coded in this bit-plane, with run-length coding of empty stripe columns.</summary>
    private void Cleanup(int planePlusOne)
    {
        int one = 1 << planePlusOne;
        int oneAndHalf = one | (one >> 1);
        for (int stripe = 0; stripe < height; stripe += StripeHeight)
        {
            int stripeEnd = Math.Min(stripe + StripeHeight, height);
            for (int x = 0; x < width; x++)
            {
                int y = stripe;
                if (stripeEnd - stripe == StripeHeight && IsRunLengthColumn(x, stripe))
                {
                    if (mq.Decode(MqDecoder.RunLengthContext) == 0)
                    {
                        continue;
                    }

                    int run = mq.Decode(MqDecoder.UniformContext) << 1;
                    run |= mq.Decode(MqDecoder.UniformContext);
                    y = stripe + run;
                    DecodeSign(FlagIndex(x, y), (y * width) + x, y, oneAndHalf, false);
                    y++;
                }

                for (; y < stripeEnd; y++)
                {
                    int f = FlagIndex(x, y);
                    if ((flags[f] & (Significant | Visited)) != 0)
                    {
                        continue;
                    }

                    if (mq.Decode(ZeroCodingContext(f, y)) != 0)
                    {
                        DecodeSign(f, (y * width) + x, y, oneAndHalf, false);
                    }
                }

                for (int row = stripe; row < stripeEnd; row++)
                {
                    flags[FlagIndex(x, row)] &= ~Visited;
                }
            }
        }
    }

    /// <summary>Whether the four samples of a stripe column are uncoded, insignificant and have no significant neighbour.</summary>
    private bool IsRunLengthColumn(int x, int stripe)
    {
        for (int y = stripe; y < stripe + StripeHeight; y++)
        {
            int f = FlagIndex(x, y);
            if ((flags[f] & (Significant | Visited)) != 0 || ZeroCodingContext(f, y) != 0)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Decodes the sign of a newly significant sample and sets its value to 1.5 times the current bit-plane.</summary>
    private void DecodeSign(int f, int index, int y, int oneAndHalf, bool isRaw)
    {
        int negative;
        if (isRaw)
        {
            negative = raw.Decode();
        }
        else
        {
            int mask = NeighbourMask(f, y);
            int entry = SignContexts[(mask & (West | East | North | South)) | ((mask >> 4) & 0xF0)];
            negative = mq.Decode(entry >> 1) ^ (entry & 1);
        }

        coefficients[index] = negative != 0 ? -oneAndHalf : oneAndHalf;
        MarkSignificant(f, negative != 0);
    }

    /// <summary>Records a newly significant sample in its eight neighbours' masks.</summary>
    private void MarkSignificant(int f, bool negative)
    {
        var n = flags;
        int up = f - stride;
        int down = f + stride;
        n[f] |= Significant;
        n[f + 1] |= negative ? West | WestNegative : West;
        n[f - 1] |= negative ? East | EastNegative : East;
        n[down] |= negative ? North | NorthNegative : North;
        n[up] |= negative ? South | SouthNegative : South;
        n[down + 1] |= NorthWest;
        n[down - 1] |= NorthEast;
        n[up + 1] |= SouthWest;
        n[up - 1] |= SouthEast;
    }

    /// <summary>The neighbour mask of the sample at flag index <paramref name="f"/>, without the next stripe in a causal row.</summary>
    private int NeighbourMask(int f, int y)
    {
        int mask = flags[f];
        return IsCausalRow(y) ? mask & ~BelowBits : mask;
    }

    /// <summary>
    /// The sign coding context and XOR bit (T.800 Table D.3) per cardinal neighbour state, indexed by the significance bits W E N S
    /// (bits 0-3) and their sign bits (bits 4-7); entries are <c>context &lt;&lt; 1 | flip</c>.
    /// </summary>
    private static byte[] BuildSignContexts()
    {
        var table = new byte[256];
        for (int index = 0; index < 256; index++)
        {
            int horizontal = Math.Clamp(Contribution(index, West, WestNegative >> 4) + Contribution(index, East, EastNegative >> 4), -1, 1);
            int vertical = Math.Clamp(Contribution(index, North, NorthNegative >> 4) + Contribution(index, South, SouthNegative >> 4), -1, 1);
            int flip = horizontal < 0 || (horizontal == 0 && vertical < 0) ? 1 : 0;
            int h = Math.Abs(horizontal);
            int v = flip != 0 ? -vertical : vertical;
            int offset = h == 0 ? (v == 0 ? 0 : 1) : 3 + v;
            table[index] = (byte)(((SignContextBase + offset) << 1) | flip);
        }

        return table;
    }

    /// <summary>+1 / -1 for a significant positive / negative neighbour, 0 otherwise.</summary>
    private static int Contribution(int index, int significance, int negative)
    {
        if ((index & significance) == 0)
        {
            return 0;
        }

        return (index & negative) != 0 ? -1 : 1;
    }

    /// <summary>The zero coding context (T.800 Table D.1) of the sample at flag index <paramref name="f"/> in row <paramref name="y"/>.</summary>
    private int ZeroCodingContext(int f, int y)
    {
        return zeroContexts[NeighbourMask(f, y) & SignificanceBits];
    }

    /// <summary>Whether row <paramref name="y"/> ignores the next stripe (vertically causal mode, last row of a stripe).</summary>
    private bool IsCausalRow(int y)
    {
        return verticallyCausal && (y & (StripeHeight - 1)) == StripeHeight - 1;
    }

    /// <summary>Index of sample (x, y) in the bordered flag array.</summary>
    private int FlagIndex(int x, int y)
    {
        return ((y + 1) * stride) + x + 1;
    }

    /// <summary>Builds the zero coding context tables per orientation, indexed by the eight neighbour significance bits.</summary>
    private static byte[][] BuildZeroCodingContexts()
    {
        var tables = new byte[4][];
        for (int orientation = 0; orientation < 4; orientation++)
        {
            var table = new byte[256];
            for (int mask = 0; mask < 256; mask++)
            {
                int h = ((mask & West) != 0 ? 1 : 0) + ((mask & East) != 0 ? 1 : 0);
                int v = ((mask & North) != 0 ? 1 : 0) + ((mask & South) != 0 ? 1 : 0);
                int d = System.Numerics.BitOperations.PopCount((uint)mask & (NorthWest | NorthEast | SouthWest | SouthEast));
                table[mask] = orientation switch
                {
                    1 => LowPassContext(v, h, d),
                    3 => HighHighContext(h + v, d),
                    _ => LowPassContext(h, v, d),
                };
            }

            tables[orientation] = table;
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
