using System.Diagnostics.CodeAnalysis;

namespace Sharplight.Speech;

/// <summary>
/// Spoken-language tags of speech requests: English names by ISO 639 code (the 99 languages of Whisper plus Filipino), for models that
/// name languages in their prompts or outputs ("language English") instead of using codes, and the one normalization every recognizer
/// applies to <see cref="SpeechRecognitionOptions.Language"/> (<see cref="Normalize"/>, <see cref="TryMatch"/>, <see cref="Resolve"/>):
/// BCP-47 locales ("de-DE", "de_DE", "DE"), bare codes and English names ("German") all name the same language. Independent of the
/// globalization data of the runtime.
/// </summary>
public static class SpeechLanguages
{
    private static readonly Dictionary<string, string> s_names = new(StringComparer.OrdinalIgnoreCase)
    {
        ["af"] = "Afrikaans", ["am"] = "Amharic", ["ar"] = "Arabic", ["as"] = "Assamese", ["az"] = "Azerbaijani", ["ba"] = "Bashkir",
        ["be"] = "Belarusian", ["bg"] = "Bulgarian", ["bn"] = "Bengali", ["bo"] = "Tibetan", ["br"] = "Breton", ["bs"] = "Bosnian",
        ["ca"] = "Catalan", ["cs"] = "Czech", ["cy"] = "Welsh", ["da"] = "Danish", ["de"] = "German", ["el"] = "Greek", ["en"] = "English",
        ["es"] = "Spanish", ["et"] = "Estonian", ["eu"] = "Basque", ["fa"] = "Persian", ["fi"] = "Finnish", ["fil"] = "Filipino",
        ["fo"] = "Faroese", ["fr"] = "French", ["gl"] = "Galician", ["gu"] = "Gujarati", ["ha"] = "Hausa", ["haw"] = "Hawaiian",
        ["he"] = "Hebrew", ["hi"] = "Hindi", ["hr"] = "Croatian", ["ht"] = "Haitian Creole", ["hu"] = "Hungarian", ["hy"] = "Armenian",
        ["id"] = "Indonesian", ["is"] = "Icelandic", ["it"] = "Italian", ["ja"] = "Japanese", ["jw"] = "Javanese", ["ka"] = "Georgian",
        ["kk"] = "Kazakh", ["km"] = "Khmer", ["kn"] = "Kannada", ["ko"] = "Korean", ["la"] = "Latin", ["lb"] = "Luxembourgish",
        ["ln"] = "Lingala", ["lo"] = "Lao", ["lt"] = "Lithuanian", ["lv"] = "Latvian", ["mg"] = "Malagasy", ["mi"] = "Maori",
        ["mk"] = "Macedonian", ["ml"] = "Malayalam", ["mn"] = "Mongolian", ["mr"] = "Marathi", ["ms"] = "Malay", ["mt"] = "Maltese",
        ["my"] = "Burmese", ["ne"] = "Nepali", ["nl"] = "Dutch", ["nn"] = "Nynorsk", ["no"] = "Norwegian", ["oc"] = "Occitan",
        ["pa"] = "Punjabi", ["pl"] = "Polish", ["ps"] = "Pashto", ["pt"] = "Portuguese", ["ro"] = "Romanian", ["ru"] = "Russian",
        ["sa"] = "Sanskrit", ["sd"] = "Sindhi", ["si"] = "Sinhala", ["sk"] = "Slovak", ["sl"] = "Slovenian", ["sn"] = "Shona",
        ["so"] = "Somali", ["sq"] = "Albanian", ["sr"] = "Serbian", ["su"] = "Sundanese", ["sv"] = "Swedish", ["sw"] = "Swahili",
        ["ta"] = "Tamil", ["te"] = "Telugu", ["tg"] = "Tajik", ["th"] = "Thai", ["tk"] = "Turkmen", ["tl"] = "Tagalog", ["tr"] = "Turkish",
        ["tt"] = "Tatar", ["uk"] = "Ukrainian", ["ur"] = "Urdu", ["uz"] = "Uzbek", ["vi"] = "Vietnamese", ["yi"] = "Yiddish",
        ["yo"] = "Yoruba", ["yue"] = "Cantonese", ["zh"] = "Chinese",
    };

    /// <summary>Codes that name the same language (deprecated ISO 639 codes, model-specific ones such as Whisper's "jw").</summary>
    private static readonly string[][] s_aliases =
    [
        ["he", "iw"], ["yi", "ji"], ["id", "in"], ["jv", "jw"], ["no", "nb"], ["fil", "tl"], ["kk", "kz"],
    ];

    /// <summary>
    /// The language code of a tag: the primary subtag of a BCP-47 locale ("de-DE", "de_DE", "DE" → "de"), or the code of an English
    /// language name ("German" → "de"); <see langword="null"/> for <see langword="null"/>, blank and "auto" (no language: detect it).
    /// </summary>
    /// <param name="language">A language tag, code or English name, or <see langword="null"/>.</param>
    public static string? Normalize(string? language)
    {
        if (string.IsNullOrWhiteSpace(language))
        {
            return null;
        }

        string tag = language.Trim().Replace('_', '-');
        if (string.Equals(tag, "auto", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        tag = Code(tag);
        int dash = tag.IndexOf('-', StringComparison.Ordinal);
        return (dash > 0 ? tag[..dash] : tag).ToLowerInvariant();
    }

    /// <summary>
    /// Finds the model's own code for a requested language among <paramref name="supported"/>: the same tag (ignoring case and '_' vs '-'),
    /// else the bare code of its language ("de-AT" → "de"), else a locale of its language (the one whose region repeats the code, "de" →
    /// "de-DE", else the first in ordinal order), also through equivalent codes ("he" / "iw", "jv" / "jw", "nb" / "no", ...).
    /// </summary>
    /// <param name="language">The requested language (a BCP-47 tag, code or English name).</param>
    /// <param name="supported">The model's language codes.</param>
    /// <param name="code">The matching entry of <paramref name="supported"/>.</param>
    /// <returns>Whether the model supports the language.</returns>
    public static bool TryMatch(string language, IEnumerable<string> supported, [NotNullWhen(true)] out string? code)
    {
        ArgumentNullException.ThrowIfNull(language);
        ArgumentNullException.ThrowIfNull(supported);
        var entries = supported as IReadOnlyCollection<string> ?? [.. supported];
        string tag = language.Trim().Replace('_', '-');
        foreach (string entry in entries)
        {
            if (string.Equals(entry.Replace('_', '-'), tag, StringComparison.OrdinalIgnoreCase))
            {
                code = entry;
                return true;
            }
        }

        if (Normalize(tag) is not { } primary)
        {
            code = null;
            return false;
        }

        string[] candidates = [primary, .. s_aliases.Where(group => group.Contains(primary)).SelectMany(group => group).Where(c => c != primary)];
        foreach (string candidate in candidates)
        {
            if (entries.FirstOrDefault(e => string.Equals(e, candidate, StringComparison.OrdinalIgnoreCase)) is { } bare)
            {
                code = bare;
                return true;
            }
        }

        foreach (string candidate in candidates)
        {
            var locales = entries.Where(e => e.Replace('_', '-').IndexOf('-', StringComparison.Ordinal) > 0 && Normalize(e) == candidate)
                .OrderBy(e => e, StringComparer.Ordinal).ToList();
            if (locales.Count > 0)
            {
                code = locales.FirstOrDefault(e => string.Equals(e.Replace('_', '-'), $"{candidate}-{candidate}", StringComparison.OrdinalIgnoreCase)) ?? locales[0];
                return true;
            }
        }

        code = null;
        return false;
    }

    /// <summary>
    /// The language a recognizer prompts its model with for a request: the model's own code of <paramref name="language"/>
    /// (<see cref="TryMatch"/>), its normalized code when the model takes no language (<paramref name="supported"/> empty; it is only
    /// reported), or <see langword="null"/> without one when the model detects the language or takes none. A model that can neither detect
    /// the language nor be told it only from context gets its only language, or English when translating; otherwise the request fails
    /// instead of silently assuming a language.
    /// </summary>
    /// <param name="language">The requested language (<see cref="SpeechRecognitionOptions.Language"/>), or <see langword="null"/>.</param>
    /// <param name="supported">The languages a request can name (<see cref="ISpeechRecognizer.SupportedLanguages"/>).</param>
    /// <param name="canDetectLanguage">Whether the model detects the spoken language (<see cref="ISpeechRecognizer.CanDetectLanguage"/>).</param>
    /// <param name="translate">Whether the request translates into English (<see cref="SpeechRecognitionOptions.Translate"/>).</param>
    /// <exception cref="ArgumentException">The model does not support the language, or it needs one and the request names none.</exception>
    public static string? Resolve(string? language, IReadOnlyCollection<string> supported, bool canDetectLanguage, bool translate = false)
    {
        ArgumentNullException.ThrowIfNull(supported);
        if (Normalize(language) is not { } normalized)
        {
            if (canDetectLanguage || supported.Count == 0)
            {
                return null;
            }

            if (supported.Count == 1)
            {
                return supported.First();
            }

            if (translate && TryMatch("en", supported, out string? english))
            {
                return english;
            }

            throw new ArgumentException($"This model cannot detect the spoken language and needs one (SpeechRecognitionOptions.Language); supported: "
                + $"{string.Join(", ", supported)}.", nameof(language));
        }

        if (supported.Count == 0)
        {
            return normalized;
        }

        return TryMatch(language!, supported, out string? code)
            ? code
            : throw new ArgumentException($"The model does not support the language '{language}' (supported: {string.Join(", ", supported)}).", nameof(language));
    }

    /// <summary>
    /// <paramref name="options"/> with <see cref="SpeechRecognitionOptions.Language"/> resolved for <paramref name="recognizer"/>
    /// (<see cref="Resolve"/>; the same instance when nothing changes).
    /// </summary>
    /// <param name="recognizer">The recognizer the request goes to.</param>
    /// <param name="options">The request's settings.</param>
    /// <exception cref="ArgumentException">The model does not support the language, or it needs one and the request names none.</exception>
    /// <exception cref="NotSupportedException">The request translates and the model cannot (<see cref="ISpeechRecognizer.CanTranslate"/>).</exception>
    internal static SpeechRecognitionOptions ResolveFor(ISpeechRecognizer recognizer, SpeechRecognitionOptions options)
    {
        if (options.Translate && !recognizer.CanTranslate)
        {
            throw new NotSupportedException("This model transcribes only; it does not translate.");
        }

        string? language = Resolve(options.Language, recognizer.SupportedLanguages, recognizer.CanDetectLanguage, options.Translate);
        return language == options.Language ? options : options with { Language = language };
    }

    /// <summary>The English name of a language code, or the text itself when it is not a known code (e.g. already a name).</summary>
    /// <param name="language">An ISO 639 code such as <c>en</c>, or a name.</param>
    public static string EnglishName(string language)
    {
        ArgumentNullException.ThrowIfNull(language);
        return s_names.TryGetValue(language, out var name) ? name : language;
    }

    /// <summary>The ISO 639 code of an English language name, or the name itself when it is not known.</summary>
    /// <param name="name">A language name such as <c>English</c>.</param>
    public static string Code(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        foreach (var (code, english) in s_names)
        {
            if (string.Equals(english, name, StringComparison.OrdinalIgnoreCase))
            {
                return code;
            }
        }

        return name;
    }
}
