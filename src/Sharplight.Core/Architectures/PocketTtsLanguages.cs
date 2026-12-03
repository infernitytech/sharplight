namespace Sharplight.Architectures;

/// <summary>
/// The reference package's per-language text settings of Pocket TTS (character replacements, semicolons) and the per-variant settings of its configs
/// (<c>pocket_tts/config/*.yaml</c> of <c>pocket-tts</c> 4.0.1: short-input padding, end-of-speech threshold, temperature), shared by the importers of its safetensors
/// language folders and of llama.cpp's GGUF pair. A language folder or GGUF variant name may carry a suffix (<c>english_2026-01</c>, <c>french_24l</c>): a variant listed
/// by its full name overrides the settings of its language, the part before the first underscore.
/// </summary>
internal static class PocketTtsLanguages
{
    private const string EnglishReplacements = "’='\u001f‘='\u001f";

    // The small English models' configs also replace dashes.
    private const string SmallEnglishReplacements = "–=,\u001f—=,\u001f’='\u001f‘='\u001f";

    private static readonly Dictionary<string, (string Replacements, bool RemoveSemicolons)> s_languages = new(StringComparer.Ordinal)
    {
        ["english"] = (EnglishReplacements, false),
        ["french"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f:=,\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f", true),
        ["german"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f—=,\u001f", true),
        ["spanish"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f¡=\u001f¿=\u001f–=,\u001f", false),
        ["italian"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f", false),
        ["portuguese"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f", false),
        ["dutch"] = ("\"=\u001f“=\u001f”=\u001f„=\u001f«=\u001f»=\u001f’='\u001f‘='\u001f(=\u001f)=\u001f[=\u001f]=\u001f–=,\u001f", false),
    };

    /// <summary>A variant's settings that differ from its language's (null: the language's or the package default).</summary>
    private sealed record Variant(string? Replacements = null, bool PadShort = false, float? EosThreshold = null);

    private static readonly Variant s_smallEnglish = new(SmallEnglishReplacements, EosThreshold: -1f);

    // Every config of pocket-tts 4.0.1 whose text or sampling settings differ from its language's; the others (english_2026-04 ... english_2026-10, english,
    // english_drifting_26-09, the *_24l folders) use the language settings, temperature 0.3 and end-of-speech threshold -4 (default_temperature /
    // default_eos_threshold / pad_with_spaces_for_short_inputs / append_terminal_punctuation / capitalize_first_letter / model_recommended_frames_after_eos
    // otherwise at the package defaults).
    private static readonly Dictionary<string, Variant> s_variants = new(StringComparer.Ordinal)
    {
        ["english_2026-01"] = new(PadShort: true),
        ["english_18m_2026-10"] = s_smallEnglish,
        ["english_18m_refl_2026-10"] = s_smallEnglish,
        ["english_7m_2026-10"] = s_smallEnglish,
        ["english_7m_refl_2026-10"] = s_smallEnglish,
        ["english_2m_2026-10"] = s_smallEnglish,
        ["english_2m_refl_2026-10"] = s_smallEnglish,
    };

    /// <summary>The reference package's default temperature (<c>default_temperature</c>).</summary>
    public const float DefaultTemperature = 0.3f;

    /// <summary>The reference package's default end-of-speech threshold (<c>DEFAULT_EOS_THRESHOLD</c>).</summary>
    public const float DefaultEosThreshold = -4f;

    /// <summary>
    /// Writes <c>pockettts.language</c>, <c>pockettts.text.replace</c>, <c>pockettts.text.remove_semicolons</c>, <c>pockettts.text.pad_short</c>,
    /// <c>pockettts.sampling.temperature</c> and <c>pockettts.eos_threshold</c> for a language folder or variant (no replacements for an unknown language).
    /// </summary>
    /// <param name="metadata">The canonical metadata.</param>
    /// <param name="language">The language folder or variant name (<c>english</c>, <c>english_2026-01</c>, <c>french_24l</c>, ...).</param>
    public static void AddTo(IDictionary<string, object> metadata, string language)
    {
        string a = PocketTtsParameters.Architecture + ".";
        var (replacements, removeSemicolons) = s_languages.GetValueOrDefault(language.Split('_')[0], ("", false));
        var variant = s_variants.GetValueOrDefault(language) ?? new Variant();
        metadata[a + "text.replace"] = variant.Replacements ?? replacements;
        metadata[a + "text.remove_semicolons"] = removeSemicolons;
        metadata[a + "text.pad_short"] = variant.PadShort;
        metadata[a + "sampling.temperature"] = DefaultTemperature;
        metadata[a + "eos_threshold"] = variant.EosThreshold ?? DefaultEosThreshold;
        metadata[a + "language"] = language;
    }
}
