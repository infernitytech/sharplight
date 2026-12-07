namespace Sharplight.Import.HuggingFace;

/// <summary>Tensor-name prefixes of the language model inside a vision-language checkpoint.</summary>
internal static class HfLanguageModelNames
{
    private static readonly (string Prefix, string Replacement)[] s_prefixes =
    [
        ("language_model.model.", "model."),
        ("language_model.lm_head.", "lm_head."),
        ("model.language_model.", "model."),
        ("lm_head.", "lm_head."),
    ];

    /// <summary>The language model's tensor under the plain decoder name (<c>model.*</c> / <c>lm_head.*</c>); null for the vision tower and the projector.</summary>
    public static string? TextName(string name)
    {
        foreach (var (prefix, replacement) in s_prefixes)
        {
            if (name.StartsWith(prefix, StringComparison.Ordinal))
            {
                return replacement + name[prefix.Length..];
            }
        }

        return null;
    }
}
