namespace Sharplight.Import.Gguf;

/// <summary>The result of <see cref="ImportanceMatrixFile"/>'s <c>ToCanonical</c>: the entries under canonical weight names and the names that could not be mapped.</summary>
/// <param name="Canonical">The entries by canonical weight name.</param>
/// <param name="Unmapped">The llama.cpp block tensor names with no canonical name.</param>
public sealed record ImportanceMatrixMapping(IReadOnlyDictionary<string, float[]> Canonical, IReadOnlyList<string> Unmapped);
