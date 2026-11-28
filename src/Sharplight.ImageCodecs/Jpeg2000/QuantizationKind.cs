namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Quantization styles (T.800 Table A.28).</summary>
internal enum QuantizationKind
{
    /// <summary>No quantization (reversible path); only exponents are signalled.</summary>
    None = 0,

    /// <summary>Scalar derived: one step size for the LL band, the others derived from it.</summary>
    ScalarDerived = 1,

    /// <summary>Scalar expounded: one step size per sub-band.</summary>
    ScalarExpounded = 2,
}
