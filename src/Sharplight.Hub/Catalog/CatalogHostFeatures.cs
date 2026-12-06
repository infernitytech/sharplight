namespace Sharplight.Hub.Catalog;

/// <summary>
/// Catalog features a host must implement to install a variant that lists them in <see cref="CatalogVariant.Requires"/>
/// (docs/verified-catalog.md, "Host features"). A host hides nothing it does not know about silently: a variant that requires an unknown
/// feature stays in the catalog but is not installable there (Studio shows it as needing a newer version).
/// </summary>
public static class CatalogHostFeatures
{
    /// <summary>The file set or one of its companions joins split files after the download (<see cref="CatalogFileSet.Join"/>, #1891).</summary>
    public const string Join = "join";

    /// <summary>The features this host implements.</summary>
    public static IReadOnlyList<string> Supported { get; } = [Join];

    /// <summary>The features of <paramref name="required"/> this host does not implement, in their order.</summary>
    /// <param name="required">Feature names, e.g. <see cref="CatalogVariant.Requires"/>.</param>
    public static IReadOnlyList<string> Missing(IEnumerable<string>? required)
        => [.. (required ?? []).Where(feature => !Supported.Contains(feature, StringComparer.Ordinal))];

    /// <summary>The features <paramref name="variant"/> of <paramref name="entry"/> uses (its own file set and its companions'), which its <see cref="CatalogVariant.Requires"/> must list.</summary>
    /// <param name="entry">The entry.</param>
    /// <param name="variant">One of its variants.</param>
    public static IReadOnlyList<string> UsedBy(CatalogEntry entry, CatalogVariant variant)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentNullException.ThrowIfNull(variant);
        var sets = new List<CatalogFileSet> { variant };
        sets.AddRange(entry.Companions.Where(companion => variant.Companions.Contains(companion.Id, StringComparer.Ordinal)));
        return sets.Any(set => set.Join is { Count: > 0 }) ? [Join] : [];
    }
}
