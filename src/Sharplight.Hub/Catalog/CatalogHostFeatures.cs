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

    /// <summary>
    /// A companion in <see cref="CatalogCompanion.TokenizerRole"/> (#1907): hosts before it reject that role, so the variants using one
    /// require this feature and those hosts list them as needing a newer version instead of rejecting the catalog.
    /// </summary>
    public const string Tokenizer = "tokenizer";

    /// <summary>
    /// A companion in <see cref="CatalogCompanion.FilesRole"/> (#1930): hosts before it reject that role, so the variants using one require
    /// this feature and those hosts list them as needing a newer version instead of rejecting the catalog.
    /// </summary>
    public const string Files = "files";

    /// <summary>
    /// Entries of kind <c>spoken-language-identification</c> (#2872, SpeechBrain's ECAPA VoxLingua107): hosts before it have no converter for
    /// them, so their variants require this feature and those hosts list them as needing a newer version instead of failing the conversion (#2882).
    /// </summary>
    public const string SpokenLanguageIdentification = "spoken-language-identification";

    /// <summary>The features this host implements.</summary>
    public static IReadOnlyList<string> Supported { get; } = [Join, Tokenizer, Files, SpokenLanguageIdentification];

    /// <summary>
    /// Entry kinds hosts could not install before a given engine version, each with the feature its variants require (#2882): a model kind new
    /// to the engine ships with a feature named like the kind, so hosts on an older engine (a server's package pin, an older Studio) show
    /// its variants as needing a newer version instead of downloading them and failing the conversion.
    /// </summary>
    public static IReadOnlyDictionary<string, string> KindFeatures { get; } = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["spoken-language-identification"] = SpokenLanguageIdentification,
    };

    /// <summary>The features of <paramref name="required"/> this host does not implement, in their order.</summary>
    /// <param name="required">Feature names, e.g. <see cref="CatalogVariant.Requires"/>.</param>
    public static IReadOnlyList<string> Missing(IEnumerable<string>? required)
        => [.. (required ?? []).Where(feature => !Supported.Contains(feature, StringComparer.Ordinal))];

    /// <summary>
    /// The features <paramref name="variant"/> of <paramref name="entry"/> uses (its own file set and its companions', and the entry's kind when it is one of
    /// <see cref="KindFeatures"/>), which its <see cref="CatalogVariant.Requires"/> must list.
    /// </summary>
    /// <param name="entry">The entry.</param>
    /// <param name="variant">One of its variants.</param>
    public static IReadOnlyList<string> UsedBy(CatalogEntry entry, CatalogVariant variant)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentNullException.ThrowIfNull(variant);
        var sets = new List<CatalogFileSet> { variant };
        sets.AddRange(entry.Companions.Where(companion => variant.Companions.Contains(companion.Id, StringComparer.Ordinal)));
        var used = new List<string>();
        if (sets.Any(set => set.Join is { Count: > 0 }))
        {
            used.Add(Join);
        }

        if (sets.OfType<CatalogCompanion>().Any(companion => companion.AllRoles.Contains(CatalogCompanion.TokenizerRole, StringComparer.Ordinal)))
        {
            used.Add(Tokenizer);
        }

        if (sets.OfType<CatalogCompanion>().Any(companion => companion.AllRoles.Contains(CatalogCompanion.FilesRole, StringComparer.Ordinal)))
        {
            used.Add(Files);
        }

        if (entry.Kind is { } kind && KindFeatures.TryGetValue(kind, out var kindFeature))
        {
            used.Add(kindFeature);
        }

        return used;
    }
}
