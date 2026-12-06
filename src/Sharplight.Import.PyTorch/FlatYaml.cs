namespace Sharplight.Import.PyTorch;

/// <summary>
/// Reads the <c>key: value</c> lines of a YAML config that ships beside a torch checkpoint (TripoSR's config.yaml, the evo2 package's model
/// configs): every line with a colon, comments after <c>#</c> dropped, values trimmed and unquoted, nesting ignored (an indented key is read
/// by its own name), empty values and OmegaConf interpolations (<c>${...}</c>) skipped. Lists stay their text (<c>[1, 2]</c>).
/// </summary>
internal static class FlatYaml
{
    /// <summary>The key → value text of <paramref name="path"/>; empty when the file does not exist.</summary>
    /// <param name="path">The YAML file.</param>
    internal static Dictionary<string, string> Read(string path)
    {
        var values = new Dictionary<string, string>(StringComparer.Ordinal);
        if (!File.Exists(path))
        {
            return values;
        }

        foreach (string line in File.ReadLines(path))
        {
            string text = line.Split('#')[0];
            int colon = text.IndexOf(':', StringComparison.Ordinal);
            if (colon <= 0)
            {
                continue;
            }

            string key = text[..colon].Trim();
            string value = text[(colon + 1)..].Trim().Trim('"');
            if (value.Length > 0 && !value.StartsWith("${", StringComparison.Ordinal))
            {
                values[key] = value;
            }
        }

        return values;
    }
}
