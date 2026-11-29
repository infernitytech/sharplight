namespace Sharplight.Package;

/// <summary>The llama.cpp file types (<c>llama_ftype</c>) a <see cref="QuantizationMix"/> reproduces.</summary>
internal enum QuantizationMixKind
{
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q2_K_S,
    Q3_K_S,
    Q3_K_M,
    Q3_K_L,
    Q4_K_S,
    Q4_K_M,
    Q5_K_S,
    Q5_K_M,
    Q6_K,
    IQ4_NL,
    IQ4_XS,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ2_M,
    IQ1_S,
    IQ1_M,
    IQ3_XXS,
    IQ3_XS,
    IQ3_S,
    IQ3_M,
}
