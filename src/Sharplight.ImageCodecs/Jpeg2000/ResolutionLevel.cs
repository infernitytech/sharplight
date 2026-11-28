namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>One resolution level of a tile-component (T.800 B.5): its area, precinct grid and sub-bands.</summary>
internal sealed class ResolutionLevel
{
    /// <summary>Creates resolution level <paramref name="level"/> of a tile-component.</summary>
    /// <param name="component">The tile-component (its area and coding style must be set).</param>
    /// <param name="level">Resolution index r (0 = lowest).</param>
    /// <param name="precision">The component precision (for the 9/7 step sizes).</param>
    /// <param name="quantization">The component's quantization parameters.</param>
    public ResolutionLevel(TileComponent component, int level, int precision, QuantizationStyle quantization)
    {
        var style = component.Style;
        int levelNumber = style.DecompositionLevels - level;
        X0 = (int)CeilDivPow2(component.X0, levelNumber);
        Y0 = (int)CeilDivPow2(component.Y0, levelNumber);
        X1 = (int)CeilDivPow2(component.X1, levelNumber);
        Y1 = (int)CeilDivPow2(component.Y1, levelNumber);
        PrecinctWidthExponent = style.PrecinctWidthExponents[level];
        PrecinctHeightExponent = style.PrecinctHeightExponents[level];
        long precinctX0 = ((long)X0 >> PrecinctWidthExponent) << PrecinctWidthExponent;
        long precinctY0 = ((long)Y0 >> PrecinctHeightExponent) << PrecinctHeightExponent;
        long precinctX1 = CeilDivPow2(X1, PrecinctWidthExponent) << PrecinctWidthExponent;
        long precinctY1 = CeilDivPow2(Y1, PrecinctHeightExponent) << PrecinctHeightExponent;
        PrecinctsWide = X0 == X1 ? 0 : (int)((precinctX1 - precinctX0) >> PrecinctWidthExponent);
        PrecinctsHigh = Y0 == Y1 ? 0 : (int)((precinctY1 - precinctY0) >> PrecinctHeightExponent);

        int bandPrecinctWidth = level == 0 ? PrecinctWidthExponent : PrecinctWidthExponent - 1;
        int bandPrecinctHeight = level == 0 ? PrecinctHeightExponent : PrecinctHeightExponent - 1;
        long bandPrecinctX0 = level == 0 ? precinctX0 : CeilDivPow2(precinctX0, 1);
        long bandPrecinctY0 = level == 0 ? precinctY0 : CeilDivPow2(precinctY0, 1);
        int blockWidth = Math.Min(style.CodeBlockWidthExponent, bandPrecinctWidth);
        int blockHeight = Math.Min(style.CodeBlockHeightExponent, bandPrecinctHeight);
        int firstOrientation = level == 0 ? 0 : 1;
        int lastOrientation = level == 0 ? 0 : 3;
        Subbands = new Subband[lastOrientation - firstOrientation + 1];
        for (int orientation = firstOrientation; orientation <= lastOrientation; orientation++)
        {
            // T.800 B-15: sub-band n_b = level number + 1 above the lowest resolution; x_ob / y_ob select the high-pass halves.
            int bandLevel = level == 0 ? levelNumber : levelNumber + 1;
            long offsetX = level == 0 ? 0 : (long)(orientation & 1) << levelNumber;
            long offsetY = level == 0 ? 0 : (long)(orientation >> 1) << levelNumber;
            int bandIndex = level == 0 ? 0 : (3 * (level - 1)) + orientation;
            var step = quantization.ForBand(bandIndex);
            Subbands[orientation - firstOrientation] = new Subband(
                orientation,
                CeilDivPow2(component.X0 - offsetX, bandLevel),
                CeilDivPow2(component.Y0 - offsetY, bandLevel),
                CeilDivPow2(component.X1 - offsetX, bandLevel),
                CeilDivPow2(component.Y1 - offsetY, bandLevel),
                this,
                bandPrecinctX0,
                bandPrecinctY0,
                bandPrecinctWidth,
                bandPrecinctHeight,
                blockWidth,
                blockHeight)
            {
                MagnitudeBitPlanes = step.Exponent + quantization.GuardBits - 1,

                // OpenJPEG decodes the 9/7 path without the sub-band gain (R_b = precision) and compensates in the wavelet.
                StepSize = (float)((1.0 + (step.Mantissa / 2048.0)) * Math.Pow(2.0, precision - step.Exponent)),
            };
        }
    }

    /// <summary>Left edge in resolution coordinates.</summary>
    public int X0 { get; }

    /// <summary>Top edge in resolution coordinates.</summary>
    public int Y0 { get; }

    /// <summary>Right edge (exclusive).</summary>
    public int X1 { get; }

    /// <summary>Bottom edge (exclusive).</summary>
    public int Y1 { get; }

    /// <summary>Width in samples.</summary>
    public int Width => X1 - X0;

    /// <summary>Height in samples.</summary>
    public int Height => Y1 - Y0;

    /// <summary>PPx.</summary>
    public int PrecinctWidthExponent { get; }

    /// <summary>PPy.</summary>
    public int PrecinctHeightExponent { get; }

    /// <summary>Number of precinct columns.</summary>
    public int PrecinctsWide { get; }

    /// <summary>Number of precinct rows.</summary>
    public int PrecinctsHigh { get; }

    /// <summary>Number of precincts.</summary>
    public int PrecinctCount => PrecinctsWide * PrecinctsHigh;

    /// <summary>The sub-bands: LL for level 0, otherwise HL, LH, HH.</summary>
    public Subband[] Subbands { get; }

    /// <summary>Ceiling of <paramref name="value"/> / 2^<paramref name="exponent"/> (also for negative values).</summary>
    public static long CeilDivPow2(long value, int exponent)
    {
        return (value + (1L << exponent) - 1) >> exponent;
    }
}
