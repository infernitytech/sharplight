using System.Globalization;
using System.Text.Json;

namespace Sharplight.Import.HuggingFace;

/// <summary>Reads the <c>id2label</c> map of a Hugging Face config.</summary>
internal static class HfIdLabels
{
    /// <summary>The <c>id2label</c> names in index order; empty when the config has none.</summary>
    public static string[] Read(HfConfig c)
    {
        if (c.Get("id2label") is not { ValueKind: JsonValueKind.Object } map)
        {
            return [];
        }

        return [.. map.EnumerateObject().Select(p => (Index: int.Parse(p.Name, CultureInfo.InvariantCulture), Label: p.Value.GetString() ?? "")).OrderBy(p => p.Index).Select(p => p.Label)];
    }
}
