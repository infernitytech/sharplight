namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Quantization parameters of a QCD / QCC marker segment (T.800 A.6.4).</summary>
/// <param name="Kind">The quantization style.</param>
/// <param name="GuardBits">Number of guard bits G.</param>
/// <param name="StepSizes">The signalled step sizes (one for <see cref="QuantizationKind.ScalarDerived"/>).</param>
internal sealed record QuantizationStyle(QuantizationKind Kind, int GuardBits, IReadOnlyList<StepSize> StepSizes)
{
    /// <summary>The step size of sub-band <paramref name="bandIndex"/> (0 = LL, then 3 per resolution level: HL, LH, HH).</summary>
    /// <exception cref="InvalidDataException">The marker segment signals fewer step sizes than the component has sub-bands.</exception>
    public StepSize ForBand(int bandIndex)
    {
        if (Kind == QuantizationKind.ScalarDerived)
        {
            // T.800 E-5: epsilon_b = epsilon_0 - N_L + n_b, i.e. one less per resolution level above the first.
            var root = StepSizes[0];
            int exponent = bandIndex == 0 ? root.Exponent : Math.Max(root.Exponent - ((bandIndex - 1) / 3), 0);
            return new StepSize(exponent, root.Mantissa);
        }

        if (bandIndex >= StepSizes.Count)
        {
            throw new InvalidDataException("JPEG 2000 quantization marker has too few step sizes");
        }

        return StepSizes[bandIndex];
    }
}
