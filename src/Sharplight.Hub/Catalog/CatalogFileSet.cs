namespace Sharplight.Hub.Catalog;

/// <summary>
/// Files of one Hub repository pinned to a commit: what a variant or a companion downloads. <see cref="Include"/> and
/// <see cref="Tag"/> are how the set was chosen (the catalog tool resolves them again with <c>resolve --refresh</c>);
/// <see cref="Files"/> is the exact list that is installed.
/// </summary>
public abstract record CatalogFileSet
{
    /// <summary>The repository id, <c>owner/name</c>.</summary>
    public required string Repository { get; init; }

    /// <summary>The commit (40 hex digits) the files were verified at; downloads are pinned to it.</summary>
    public string Revision { get; init; } = "";

    /// <summary>
    /// The variant tag the files were chosen with (<see cref="ModelFileSelector"/>, e.g. <c>Q4_K_M</c>), or <see langword="null"/>
    /// when <see cref="Include"/> names them or the repository has a single variant.
    /// </summary>
    public string? Tag { get; init; }

    /// <summary>Glob patterns (<c>*</c>, <c>**</c>, <c>?</c>) of the repository paths to take; empty to let the selector choose.</summary>
    public IReadOnlyList<string> Include { get; init; } = [];

    /// <summary>The repository path a converter opens: a file, a directory, or empty for the repository root.</summary>
    public string Primary { get; init; } = "";

    /// <summary>Every file to download.</summary>
    public IReadOnlyList<CatalogFile> Files { get; init; } = [];

    /// <summary>
    /// Files published in parts that are joined after the download (the parts are deleted then), or <see langword="null"/> for none
    /// (not written then). The catalog tool keeps it on <c>resolve --refresh</c> like <see cref="Include"/>.
    /// </summary>
    public IReadOnlyList<CatalogFileJoin>? Join { get; init; }

    /// <summary>
    /// <see langword="true"/> when the repository is gated (its terms must be accepted on the Hub and downloads need a token), else
    /// <see langword="null"/> (not written). The catalog tool records it on resolve; <see cref="CatalogEntry.Gated"/> is set when any
    /// set of the entry is gated, this names which repository the user has to accept (#1907: a gated tokenizer companion of an open model).
    /// </summary>
    public bool? Gated { get; init; }

    /// <summary>Total size of <see cref="Files"/> in bytes.</summary>
    public long TotalBytes => Files.Sum(file => file.Size);
}
