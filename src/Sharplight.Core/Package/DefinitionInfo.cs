using System.Collections;
using System.Globalization;
using Sharplight.Models;

namespace Sharplight.Package;

/// <summary>Summary of a package's stored model definition (Sharplight IR).</summary>
public sealed class DefinitionInfo
{
    internal DefinitionInfo(ModelDefinition definition)
    {
        Architecture = definition.Architecture;
        Name = definition.Name;
        Graphs = [.. definition.Graphs.OrderBy(g => g.Key, StringComparer.Ordinal).Select(g => new GraphInfo(g.Key, g.Value))];
        States = definition.States;
        Properties = definition.Properties;
        Metadata = definition.SourceMetadata;
        Description = ModelDescription.Resolve(definition);
        HasDescription = definition.Description is not null;
        BuildRecord = definition.BuildRecord;
    }

    /// <summary>
    /// What the stored definition was built from and with (BILD section): sources, adapter options, engine version and builder revision; whether
    /// a newer engine can rebuild its graphs (<see cref="ModelBuildRecord.IsRebuildable"/>). <see langword="null"/> for packages without one.
    /// </summary>
    public ModelBuildRecord? BuildRecord { get; }

    /// <summary>
    /// The model description: kind and components (<see cref="ModelDescription"/>). For packages without a DESC section the resolved
    /// default (text generation, one <c>decoder</c> component running every graph); see <see cref="HasDescription"/>.
    /// </summary>
    public ModelDescription Description { get; }

    /// <summary>True when the package stores its own description; false when <see cref="Description"/> is the resolved default.</summary>
    public bool HasDescription { get; }

    /// <summary>Canonical architecture id.</summary>
    public string Architecture { get; }

    /// <summary>Model name.</summary>
    public string Name { get; }

    /// <summary>Stored graphs, by name.</summary>
    public IReadOnlyList<GraphInfo> Graphs { get; }

    /// <summary>Persistent states (KV caches, recurrent state).</summary>
    public IReadOnlyList<StateDefinition> States { get; }

    /// <summary>Model properties the runtime reads (vocabulary size, context length, ...), raw values.</summary>
    public IReadOnlyDictionary<string, object> Properties { get; }

    /// <summary>Source metadata (tokenizer, chat template, ...), raw values; arrays can be large (vocabularies).</summary>
    public IReadOnlyDictionary<string, object> Metadata { get; }

    /// <summary>Formats a property or metadata value for display: arrays as their length and first items, long strings shortened.</summary>
    /// <param name="value">A raw value from <see cref="Properties"/> or <see cref="Metadata"/>.</param>
    /// <param name="maxItems">Array items shown before the rest is elided.</param>
    /// <param name="maxLength">Characters shown of a string before the rest is elided.</param>
    public static string FormatValue(object value, int maxItems = 8, int maxLength = 120)
    {
        if (value is string text)
        {
            var oneLine = text.ReplaceLineEndings("\\n");
            return oneLine.Length <= maxLength ? oneLine : $"{oneLine[..maxLength]}... ({text.Length} chars)";
        }

        if (value is IList list)
        {
            var items = list.Cast<object>().Take(maxItems).Select(v => FormatValue(v, maxItems, maxLength));
            var more = list.Count > maxItems ? ", ..." : "";
            return $"[{list.Count}: {string.Join(", ", items)}{more}]";
        }

        return Convert.ToString(value, CultureInfo.InvariantCulture) ?? "";
    }
}
