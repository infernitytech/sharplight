namespace Sharplight.Convert;

/// <summary>One entry of a package's section table (<see cref="SectionTable"/>).</summary>
/// <param name="Kind">Four-character kind (<c>DEFN</c>, <c>ARTS</c>, ...), or the number of a kind this version does not define.</param>
/// <param name="Name">Section name (the artifact-set id for ARTS, the attachment name for ATCH).</param>
/// <param name="Offset">Absolute file offset.</param>
/// <param name="Length">Length in bytes.</param>
internal sealed record SectionEntry(string Kind, string Name, long Offset, long Length);
