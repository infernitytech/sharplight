namespace Sharplight.Package;

/// <summary>
/// What a package file holds, short of its weight bytes and artifact entry bytes: produced by <see cref="ModelPackage.Inspect"/>. It describes
/// the model (definition, weights, attachments, artifact sets), not the file layout: the header and section table format is documented in
/// docs/model-format.md for tools that show it. A snapshot: the file is closed when it is returned. Thread-safe.
/// </summary>
public sealed class PackageInfo
{
    private readonly Lazy<DefinitionInfo> _definition;

    internal PackageInfo(string path, long fileSize, int version, IReadOnlyList<PackageSectionInfo> sections, IReadOnlyList<PackageWeightInfo> weights,
        IReadOnlyList<PackageCodebookWeightInfo> codebookWeights, IReadOnlyList<PackageAttachmentInfo> attachments, IReadOnlyList<ArtifactSetInfo> artifactSets, IReadOnlyList<UnreadableArtifactSetInfo> unreadableArtifactSets, long compactedSize, long sectionTableOffset, long sectionTableLength, Func<DefinitionInfo> definition)
    {
        Path = path;
        FileSize = fileSize;
        Version = version;
        Sections = sections;
        Weights = weights;
        WeightBytes = weights.Sum(w => w.ByteSize);
        CodebookWeights = codebookWeights;
        var companions = codebookWeights.SelectMany(w => new[] { w.Codes, w.Codebooks, w.Scales }).ToHashSet(StringComparer.Ordinal);
        ParameterCount = weights.Where(w => !companions.Contains(w.Name)).Sum(w => w.Shape.Elements()) + codebookWeights.Sum(w => w.Shape.Elements());
        Attachments = attachments;
        ArtifactSets = artifactSets;
        UnreadableArtifactSets = unreadableArtifactSets;
        ReclaimableBytes = Math.Max(0, fileSize - compactedSize);
        SectionTableOffset = sectionTableOffset;
        SectionTableLength = sectionTableLength;
        _definition = new(definition);
    }

    /// <summary>The attachments (ATCH sections: tokenizer files, scheduler configurations, filter banks, ...), in file order.</summary>
    public IReadOnlyList<PackageAttachmentInfo> Attachments { get; }

    /// <summary>The file that was read.</summary>
    public string Path { get; }

    /// <summary>File size in bytes.</summary>
    public long FileSize { get; }

    /// <summary>Format version of the file (1 to <see cref="ModelPackage.Version"/>).</summary>
    public int Version { get; }

    /// <summary>Bytes of the file header at offset 0 (magic, format version, section table location).</summary>
    internal int HeaderLength => ModelPackage.HeaderSize;

    /// <summary>Absolute file offset of the section table (written last, after the sections).</summary>
    internal long SectionTableOffset { get; }

    /// <summary>Length of the section table in bytes.</summary>
    internal long SectionTableLength { get; }

    /// <summary>The section table in file-table order.</summary>
    internal IReadOnlyList<PackageSectionInfo> Sections { get; }

    /// <summary>The stored model: graphs, states, properties, metadata. Decoded on first access (the bytes are already in memory).</summary>
    /// <exception cref="InvalidDataException">The definition does not decode with this version of Sharplight (e.g. an unknown op).</exception>
    public DefinitionInfo Definition => _definition.Value;

    /// <summary>The weight index in name order.</summary>
    public IReadOnlyList<PackageWeightInfo> Weights { get; }

    /// <summary>Sum of the stored weight sizes.</summary>
    public long WeightBytes { get; }

    /// <summary>The dense weights stored only as their codebook form (WCBK section), in name order.</summary>
    public IReadOnlyList<PackageCodebookWeightInfo> CodebookWeights { get; }

    /// <summary>Elements of all weights; <see cref="CodebookWeights"/> count with their dense shape instead of their codebook tensors.</summary>
    public long ParameterCount { get; }

    /// <summary>Stored artifact sets in section-table order (oldest first).</summary>
    public IReadOnlyList<ArtifactSetInfo> ArtifactSets { get; }

    /// <summary>
    /// Artifact sections this version cannot decode (a newer ARTS format, a damaged directory), in section-table order. They are not in
    /// <see cref="ArtifactSets"/>; loads skip them, so the package stays usable.
    /// </summary>
    public IReadOnlyList<UnreadableArtifactSetInfo> UnreadableArtifactSets { get; }

    /// <summary>Bytes <see cref="PackageTools.Compact"/> would remove (superseded or stripped sets, retired sections, old section tables).</summary>
    public long ReclaimableBytes { get; }
}
