namespace Sharplight.Studio.Services.Inspection;

/// <summary>One entry of a package's section table (<see cref="PackageLayout"/>).</summary>
/// <param name="Kind">Four-character kind (<c>DEFN</c>, <c>WIDX</c>, ...), or the number of a kind this version does not define.</param>
/// <param name="Name">Section name: the artifact-set id for ARTS, the attachment name for ATCH, the definition layout for DEFN.</param>
/// <param name="Offset">Absolute file offset.</param>
/// <param name="Length">Length in bytes.</param>
internal sealed record PackageLayoutSection(string Kind, string Name, long Offset, long Length);
