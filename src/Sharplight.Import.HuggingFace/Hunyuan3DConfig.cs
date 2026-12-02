using System.Globalization;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The scalars of a Hunyuan3D <c>config.yaml</c> by top-level section (<c>model</c>, <c>vae</c>, <c>conditioner</c>, <c>scheduler</c>, <c>image_processor</c>)
/// and key. The nesting below a section is dropped: of several values of one key the least indented counts (the conditioner's own <c>image_size</c>, not the
/// one of the DINOv2 configuration nested in it), and among equals the first. YAML anchors (<c>&amp;name value</c>) are dropped from values and aliases
/// (<c>*name</c>) resolve to the anchored value (2.1's <c>num_latents: *num_latents</c>).
/// </summary>
internal sealed class Hunyuan3DConfig
{
    private readonly Dictionary<(string Section, string Key), (string Value, int Indent)> _values = [];

    /// <param name="lines">The file's lines.</param>
    public Hunyuan3DConfig(IEnumerable<string> lines)
    {
        string section = "";
        var anchors = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string line in lines)
        {
            string text = line.Split('#')[0].TrimEnd();
            int colon = text.IndexOf(':', StringComparison.Ordinal);
            if (colon <= 0)
            {
                continue;
            }

            string key = text[..colon].Trim();
            if (!char.IsWhiteSpace(text[0]))
            {
                section = key;
                continue;
            }

            string value = text[(colon + 1)..].Trim();
            if (value.StartsWith('&'))
            {
                int space = value.IndexOf(' ', StringComparison.Ordinal);
                string anchor = space < 0 ? value[1..] : value[1..space];
                value = space < 0 ? "" : value[(space + 1)..].TrimStart();
                anchors[anchor] = value;
            }
            else if (value.StartsWith('*'))
            {
                value = anchors.GetValueOrDefault(value[1..], "");
            }

            value = value.Trim('"', '\'');
            if (value.Length > 0)
            {
                int indent = text.Length - text.TrimStart().Length;
                if (!_values.TryGetValue((section, key), out var known) || indent < known.Indent)
                {
                    _values[(section, key)] = (value, indent);
                }
            }
        }
    }

    /// <summary>A value as text, or <see langword="null"/>.</summary>
    /// <param name="section">The top-level section.</param>
    /// <param name="key">The key.</param>
    public string? Text(string section, string key) => _values.TryGetValue((section, key), out var found) ? found.Value : null;

    /// <summary>An integer, or <paramref name="fallback"/> when absent or not one.</summary>
    public int Int(string section, string key, int fallback)
        => int.TryParse(Text(section, key), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : fallback;

    /// <summary>A number (YAML's <c>1.e-6</c> included), or <paramref name="fallback"/> when absent or not one.</summary>
    public float Float(string section, string key, float fallback)
        => float.TryParse(Text(section, key), NumberStyles.Float, CultureInfo.InvariantCulture, out float v) ? v : fallback;

    /// <summary>A boolean, or <paramref name="fallback"/> when absent.</summary>
    public bool Flag(string section, string key, bool fallback)
        => Text(section, key) is { } v ? v.Equals("true", StringComparison.OrdinalIgnoreCase) : fallback;
}
