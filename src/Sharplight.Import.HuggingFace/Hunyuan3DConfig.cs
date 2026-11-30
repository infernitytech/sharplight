using System.Globalization;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The scalars of a Hunyuan3D <c>config.yaml</c> by top-level section (<c>model</c>, <c>vae</c>, <c>conditioner</c>, <c>scheduler</c>, <c>image_processor</c>)
/// and key. Keys are unique within a section, so nesting below the section is ignored (the first occurrence of a key counts).
/// </summary>
internal sealed class Hunyuan3DConfig
{
    private readonly Dictionary<(string Section, string Key), string> _values = [];

    /// <param name="lines">The file's lines.</param>
    public Hunyuan3DConfig(IEnumerable<string> lines)
    {
        string section = "";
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

            string value = text[(colon + 1)..].Trim().Trim('"', '\'');
            if (value.Length > 0)
            {
                _values.TryAdd((section, key), value);
            }
        }
    }

    /// <summary>A value as text, or <see langword="null"/>.</summary>
    /// <param name="section">The top-level section.</param>
    /// <param name="key">The key.</param>
    public string? Text(string section, string key) => _values.GetValueOrDefault((section, key));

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
