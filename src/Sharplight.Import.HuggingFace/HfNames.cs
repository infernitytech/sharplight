namespace Sharplight.Import.HuggingFace;

/// <summary>Prefix edits of checkpoint tensor names shared by the mappings (dropping transformers' <c>model.</c> wrapper, moving a sub-module to another root).</summary>
internal static class HfNames
{
    /// <summary>transformers' wrapper prefix of the base model inside a task head (<c>model.encoder...</c>).</summary>
    public const string Model = "model.";

    /// <summary><paramref name="name"/> without <paramref name="prefix"/> (ordinal), or unchanged when it does not start with it.</summary>
    public static string StripPrefix(string name, string prefix = Model)
        => name.StartsWith(prefix, StringComparison.Ordinal) ? name[prefix.Length..] : name;

    /// <summary>Whether <paramref name="name"/> starts with <paramref name="prefix"/> (ordinal); <paramref name="rest"/> is the remainder then.</summary>
    public static bool TryStripPrefix(string name, string prefix, out string rest)
    {
        bool match = name.StartsWith(prefix, StringComparison.Ordinal);
        rest = match ? name[prefix.Length..] : name;
        return match;
    }

    /// <summary><paramref name="name"/> with the prefix <paramref name="from"/> replaced by <paramref name="to"/>, or unchanged when it does not start with <paramref name="from"/>.</summary>
    public static string Reroot(string name, string from, string to)
        => name.StartsWith(from, StringComparison.Ordinal) ? to + name[from.Length..] : name;
}
