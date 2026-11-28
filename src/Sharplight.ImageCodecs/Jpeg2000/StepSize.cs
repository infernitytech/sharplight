namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>A quantization step size as signalled in QCD / QCC.</summary>
/// <param name="Exponent">The 5-bit exponent (epsilon_b).</param>
/// <param name="Mantissa">The 11-bit mantissa (mu_b); 0 for the reversible path.</param>
internal readonly record struct StepSize(int Exponent, int Mantissa);
