namespace Sharplight.Metal;

/// <summary>
/// Apple GPU families the Metal provider can build profiles for without having them (<see cref="MetalProvider.CreateKnownProfile"/>).
/// Metal code generation depends only on the SIMD width (32 on every Apple GPU), the threadgroup memory the kernels are specialized
/// for (32 KB on every Apple GPU) and the enabled features (<c>fp16</c>, <c>subgroup_ops</c>, <c>int_dot</c>, and
/// <c>matrix_f16_8x8</c> from Apple7 on, <c>matrix_tensor_ops</c> on Apple10 from macOS 26 on: <see cref="MetalTensorOps"/>), so every family
/// listed here produces the same MSL below macOS 26 (Apple10 a tier of its own from there), except the single-row matvecs, whose layout
/// follows the family (<see cref="MetalMatvecTuning"/>, #1051: a stored set of another family lacks those few kernels, which then compile at
/// load), and the profile of a family equals the
/// code-relevant part of what a live Mac of that family exports (<c>sharplight-convert profile --device metal:0</c>; checked on an
/// M6 / Apple10). The device stage (<c>MTLBinaryArchive</c>) is GPU machine code and still needs the Mac.
/// </summary>
internal static class MetalKnownFamilies
{
    /// <summary>The families, oldest first (the provider needs Metal 3, which starts at Apple7 on Apple silicon).</summary>
    public static IReadOnlyList<MetalKnownFamily> All { get; } =
    [
        new("apple7", 7, "M1, M1 Pro, M1 Max, M1 Ultra"),
        new("apple8", 8, "M2, M2 Pro, M2 Max, M2 Ultra"),
        new("apple9", 9, "M3 and M4 series"),
        new("apple10", 10, "M5 and M6 series"),
    ];

    /// <summary>The family <paramref name="id"/> (case-insensitive), or <see langword="null"/>.</summary>
    public static MetalKnownFamily? Find(string id) => All.FirstOrDefault(f => string.Equals(f.Id, id, StringComparison.OrdinalIgnoreCase));
}
