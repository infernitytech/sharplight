using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// A dense weight that a package stores only as its additive codebook form (<see cref="Models.CodebookWeight"/>); it has no entry in the
/// weight index, the three named tensors do.
/// </summary>
/// <param name="Name">Canonical weight name.</param>
/// <param name="Type">Type of the dense weight (the codebook type).</param>
/// <param name="Shape">Shape of the dense weight.</param>
/// <param name="Codes">Name of the codes in the weight index.</param>
/// <param name="Codebooks">Name of the codebooks in the weight index.</param>
/// <param name="Scales">Name of the scales in the weight index.</param>
public sealed record PackageCodebookWeightInfo(string Name, DataType Type, Shape Shape, string Codes, string Codebooks, string Scales);
