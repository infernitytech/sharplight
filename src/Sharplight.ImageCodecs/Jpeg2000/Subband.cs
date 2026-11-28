namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>A sub-band of one resolution level: its area, quantization and precinct partition.</summary>
internal sealed class Subband
{
    /// <summary>Creates the sub-band and partitions it into precincts and code-blocks.</summary>
    /// <param name="orientation">0 = LL, 1 = HL, 2 = LH, 3 = HH.</param>
    /// <param name="x0">Left edge in sub-band coordinates.</param>
    /// <param name="y0">Top edge in sub-band coordinates.</param>
    /// <param name="x1">Right edge (exclusive).</param>
    /// <param name="y1">Bottom edge (exclusive).</param>
    /// <param name="resolution">The resolution level's precinct grid.</param>
    /// <param name="precinctStartX">Left edge of the first precinct, in sub-band coordinates.</param>
    /// <param name="precinctStartY">Top edge of the first precinct, in sub-band coordinates.</param>
    /// <param name="precinctWidthExponent">log2 of the precinct width in this sub-band.</param>
    /// <param name="precinctHeightExponent">log2 of the precinct height in this sub-band.</param>
    /// <param name="codeBlockWidthExponent">log2 of the code-block width.</param>
    /// <param name="codeBlockHeightExponent">log2 of the code-block height.</param>
    public Subband(
        int orientation,
        long x0,
        long y0,
        long x1,
        long y1,
        ResolutionLevel resolution,
        long precinctStartX,
        long precinctStartY,
        int precinctWidthExponent,
        int precinctHeightExponent,
        int codeBlockWidthExponent,
        int codeBlockHeightExponent)
    {
        Orientation = orientation;
        X0 = (int)x0;
        Y0 = (int)y0;
        X1 = (int)x1;
        Y1 = (int)y1;
        int count = IsEmpty ? 0 : resolution.PrecinctsWide * resolution.PrecinctsHigh;
        Precincts = new Precinct[count];
        for (int p = 0; p < count; p++)
        {
            long startX = precinctStartX + ((long)(p % resolution.PrecinctsWide) << precinctWidthExponent);
            long startY = precinctStartY + ((long)(p / resolution.PrecinctsWide) << precinctHeightExponent);
            Precincts[p] = new Precinct(
                Math.Max(startX, x0),
                Math.Max(startY, y0),
                Math.Min(startX + (1L << precinctWidthExponent), x1),
                Math.Min(startY + (1L << precinctHeightExponent), y1),
                codeBlockWidthExponent,
                codeBlockHeightExponent);
        }
    }

    /// <summary>0 = LL, 1 = HL, 2 = LH, 3 = HH.</summary>
    public int Orientation { get; }

    /// <summary>Left edge in sub-band coordinates.</summary>
    public int X0 { get; }

    /// <summary>Top edge in sub-band coordinates.</summary>
    public int Y0 { get; }

    /// <summary>Right edge (exclusive).</summary>
    public int X1 { get; }

    /// <summary>Bottom edge (exclusive).</summary>
    public int Y1 { get; }

    /// <summary>Whether the sub-band has no samples (it then contributes nothing to packets).</summary>
    public bool IsEmpty => X0 >= X1 || Y0 >= Y1;

    /// <summary>The precincts in raster order (empty for an empty sub-band).</summary>
    public Precinct[] Precincts { get; }

    /// <summary>M_b: the maximum number of magnitude bit-planes (T.800 E-2).</summary>
    public int MagnitudeBitPlanes { get; init; }

    /// <summary>The 9/7 dequantization step size as OpenJPEG computes it (no sub-band gain; see <see cref="IrreversibleWavelet"/>).</summary>
    public float StepSize { get; init; }
}
