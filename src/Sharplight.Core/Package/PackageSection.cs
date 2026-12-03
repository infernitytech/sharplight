namespace Sharplight.Package;

/// <summary>One entry of the section table: kind, name (the artifact-set id for ARTS), absolute offset and length.</summary>
internal readonly record struct PackageSection(PackageSectionKind Kind, string Name, long Offset, long Length)
{
    /// <summary>Whether the section holds an artifact set (ARTS).</summary>
    public bool IsArtifactSet => Kind == PackageSectionKind.ArtifactSet;

    /// <summary>Whether the section is of a retired kind (version 1 kernel sets): skipped by readers, dropped by every rewrite.</summary>
    public bool IsRetired => Kind == PackageSectionKind.RetiredKernelSet;

    /// <summary>Four-character tag of the kind (<c>DEFN</c>, <c>WIDX</c>, <c>WDAT</c>, <c>ARTS</c>, <c>DESC</c>, <c>ATCH</c>, <c>WLAY</c>, <c>WACT</c>, <c>WCBK</c>, <c>BILD</c>), or the number of an unknown kind.</summary>
    public string Tag => Kind switch
    {
        PackageSectionKind.Definition => "DEFN",
        PackageSectionKind.WeightIndex => "WIDX",
        PackageSectionKind.WeightData => "WDAT",
        PackageSectionKind.ArtifactSet => "ARTS",
        PackageSectionKind.Description => "DESC",
        PackageSectionKind.Attachment => "ATCH",
        PackageSectionKind.WeightLayout => "WLAY",
        PackageSectionKind.WeightActivations => "WACT",
        PackageSectionKind.WeightCodebooks => "WCBK",
        PackageSectionKind.BuildRecord => "BILD",
        _ => ((uint)Kind).ToString(System.Globalization.CultureInfo.InvariantCulture),
    };
}
