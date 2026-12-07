using System.Globalization;
using System.Text.Json;

namespace Sharplight.Import.HuggingFace;

/// <summary>Reads the <c>id2label</c> map of a Hugging Face config.</summary>
internal static class HfIdLabels
{
    /// <summary>The <c>id2label</c> names in index order; empty when the config has none.</summary>
    /// <param name="c">The config.</param>
    public static string[] Read(HfConfig c) => ReadOrNull(c) ?? [];

    /// <summary>The <c>id2label</c> names in index order; <see langword="null"/> when the config has no <c>id2label</c> object.</summary>
    /// <param name="c">The config.</param>
    /// <param name="trim">Whether to trim white space around each name (some segmentation configs pad theirs).</param>
    public static string[]? ReadOrNull(HfConfig c, bool trim = false)
    {
        if (c.Get("id2label") is not { ValueKind: JsonValueKind.Object } map)
        {
            return null;
        }

        return
        [
            .. map.EnumerateObject()
                .Select(p => (Index: int.Parse(p.Name, CultureInfo.InvariantCulture), Label: p.Value.GetString() ?? ""))
                .OrderBy(p => p.Index).Select(p => trim ? p.Label.Trim() : p.Label),
        ];
    }
}
