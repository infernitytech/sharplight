namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The per-component coding parameters of a COD / COC marker segment (SPcod / SPcoc).</summary>
/// <param name="DecompositionLevels">Number of wavelet decomposition levels N_L.</param>
/// <param name="CodeBlockWidthExponent">log2 of the nominal code-block width.</param>
/// <param name="CodeBlockHeightExponent">log2 of the nominal code-block height.</param>
/// <param name="Style">Code-block coding style flags.</param>
/// <param name="IsReversible">True for the 5/3 integer wavelet, false for the 9/7 irreversible wavelet.</param>
/// <param name="PrecinctWidthExponents">PPx per resolution level (15 when precincts are not signalled).</param>
/// <param name="PrecinctHeightExponents">PPy per resolution level (15 when precincts are not signalled).</param>
internal sealed record ComponentCodingStyle(
    int DecompositionLevels,
    int CodeBlockWidthExponent,
    int CodeBlockHeightExponent,
    CodeBlockStyles Style,
    bool IsReversible,
    IReadOnlyList<int> PrecinctWidthExponents,
    IReadOnlyList<int> PrecinctHeightExponents);
