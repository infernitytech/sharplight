using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Sharplight.Hub.Catalog;

/// <summary>
/// The verified-model catalog (<c>catalog/verified-models.json</c>, docs/verified-catalog.md): models checked from download to
/// execution, each with pinned revisions and exact file lists, so they can be installed knowing that they work.
/// </summary>
public sealed record VerifiedCatalog
{
    /// <summary>The schema version this library reads and writes.</summary>
    public const int CurrentSchemaVersion = 1;

    /// <summary>The JSON schema the file names for editors (<c>$schema</c>), or <see langword="null"/>.</summary>
    [JsonPropertyName("$schema")]
    public string? Schema { get; init; }

    /// <summary>The schema version of the file.</summary>
    public int SchemaVersion { get; init; } = CurrentSchemaVersion;

    /// <summary>When the catalog was last changed, <c>yyyy-MM-dd</c>; a newer copy replaces an older one.</summary>
    public string Updated { get; init; } = "";

    /// <summary>
    /// The generated tables of docs/compatible-models.md, kept as written: only the catalog tool reads them (Studio ignores them), and
    /// they survive a read and write of the file unchanged.
    /// </summary>
    public JsonArray? DocSections { get; init; }

    /// <summary>The models.</summary>
    public IReadOnlyList<CatalogEntry> Entries { get; init; } = [];

    /// <summary>
    /// The copy published for hosts older than <see cref="CatalogVariant.Requires"/> (#1902), which ignore that property and would offer
    /// variants they cannot install: without the variants that require a host feature, and without the companions only those variants
    /// used (those hosts' validator rejects a catalog with an unused companion). An entry left without variants is listed by no such host.
    /// </summary>
    public VerifiedCatalog ForLegacyHosts() => this with
    {
        Entries = [.. Entries.Select(entry =>
        {
            if (entry.Variants.All(variant => variant.Requires is not { Count: > 0 }))
            {
                return entry;
            }

            var variants = entry.Variants.Where(variant => variant.Requires is not { Count: > 0 }).ToList();
            var companions = entry.Companions.Where(companion => variants.Any(variant => variant.Companions.Contains(companion.Id, StringComparer.Ordinal))).ToList();
            return entry with { Variants = variants, Companions = companions };
        })],
    };

    /// <summary>The entry with <paramref name="id"/>, or <see langword="null"/>.</summary>
    /// <param name="id">The entry id (case-insensitive).</param>
    public CatalogEntry? Find(string id) => Entries.FirstOrDefault(entry => string.Equals(entry.Id, id, StringComparison.OrdinalIgnoreCase));
}
