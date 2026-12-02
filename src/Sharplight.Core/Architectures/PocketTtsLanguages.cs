namespace Sharplight.Architectures;

/// <summary>
/// The reference package's per-language text settings of Pocket TTS (character replacements, semicolons), shared by the importers of its safetensors language
/// folders and of llama.cpp's GGUF pair. A language folder or GGUF variant name may carry a suffix (<c>english_2026-01</c>, <c>french_24l</c>): the part before
/// the first underscore picks the settings.
/// </summary>
internal static class PocketTtsLanguages
{
    private static readonly Dictionary<string, (string Replacements, bool RemoveSemicolons)> s_languages = new(StringComparer.Ordinal)
    {
        ["english"] = ("’='\u001f‘='\u001f", false),
        ["french"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f:=,\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f", true),
        ["german"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f—=,\u001f", true),
        ["spanish"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f¡=\u001f¿=\u001f–=,\u001f", false),
        ["italian"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f", false),
        ["portuguese"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f", false),
        ["dutch"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f", false),
    };

    /// <summary>
    /// Writes <c>pockettts.language</c>, <c>pockettts.text.replace</c> and <c>pockettts.text.remove_semicolons</c> for a language (no replacements for an unknown one).
    /// </summary>
    /// <param name="metadata">The canonical metadata.</param>
    /// <param name="language">The language folder or variant name (<c>english</c>, <c>french_24l</c>, ...).</param>
    public static void AddTo(IDictionary<string, object> metadata, string language)
    {
        string a = PocketTtsParameters.Architecture + ".";
        var (replacements, removeSemicolons) = s_languages.GetValueOrDefault(language.Split('_')[0], ("", false));
        metadata[a + "text.replace"] = replacements;
        metadata[a + "text.remove_semicolons"] = removeSemicolons;
        metadata[a + "language"] = language;
    }
}
