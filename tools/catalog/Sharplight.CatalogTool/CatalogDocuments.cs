using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization.Metadata;
using Sharplight.Hub.Catalog;

namespace Sharplight.CatalogTool;

/// <summary>Reads the documentation tables the catalog file carries (<c>docSections</c> and each entry's <c>doc</c>).</summary>
internal static class CatalogDocuments
{
    /// <summary>The generated tables of the document.</summary>
    /// <param name="catalog">The catalog.</param>
    public static IReadOnlyList<CatalogDocSection> Sections(VerifiedCatalog catalog) => Read(catalog.DocSections, CatalogDocJsonContext.Default.ListCatalogDocSection);

    /// <summary>The rows <paramref name="entry"/> has in the generated tables.</summary>
    /// <param name="entry">The entry.</param>
    public static IReadOnlyList<CatalogDocRow> Rows(CatalogEntry entry) => Read(entry.Doc, CatalogDocJsonContext.Default.ListCatalogDocRow);

    /// <summary>What is wrong with the documentation tables: duplicate sections, columns that are not distinct, rows of unknown sections.</summary>
    /// <param name="catalog">The catalog.</param>
    public static IReadOnlyList<string> Validate(VerifiedCatalog catalog)
    {
        var problems = new List<string>();
        var sections = new HashSet<string>(StringComparer.Ordinal);
        foreach (var section in Sections(catalog))
        {
            if (!sections.Add(section.Id))
            {
                problems.Add($"doc section {section.Id} is defined twice");
            }

            if (section.Columns.Count == 0 || section.Columns.Select(column => column.Key).Distinct().Count() != section.Columns.Count)
            {
                problems.Add($"doc section {section.Id} needs distinct columns");
            }
        }

        foreach (var entry in catalog.Entries)
        {
            foreach (var row in Rows(entry).Where(row => !sections.Contains(row.Section)))
            {
                problems.Add($"{entry.Id}: doc row names the unknown section {row.Section}");
            }
        }

        return problems;
    }

    private static List<T> Read<T>(JsonArray? array, JsonTypeInfo<List<T>> type) => array?.Deserialize(type) ?? [];
}
