namespace Sharplight.Hub.Catalog;

/// <summary>
/// One file a release publishes as consecutive byte ranges (<c>evo2_40b.pt.part0</c> + <c>.part1</c>): after the checksummed
/// download, the installer appends the later parts to the first and renames it to <see cref="Into"/>, so the converter sees the
/// original file.
/// </summary>
public sealed record CatalogFileJoin
{
    /// <summary>The joined file's path inside the repository folder (not one of the set's files).</summary>
    public required string Into { get; init; }

    /// <summary>The set's files that are joined, in byte order (at least two).</summary>
    public IReadOnlyList<string> Parts { get; init; } = [];
}
