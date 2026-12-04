using Sharplight.Models;

namespace Sharplight.Speech;

/// <summary>
/// The language prompt of a speech encoder (Nemotron ASR streaming, GigaAM-Multilingual-v2): a dictionary of tags (codes and locales such as
/// "de" and "de-DE") to slots of the encoder's <c>prompt</c> one-hot input, the slot used without a language, and whether a tag may mix
/// languages ("ru-en"). Read from the encoder component's configuration (<c>promptDictionary</c>, <c>promptDefault</c>, <c>promptMix</c>). Immutable.
/// </summary>
internal sealed class SpeechLanguagePrompt
{
    /// <summary>The tag of the slot that lets the model detect the language.</summary>
    private const string Auto = "auto";

    private readonly Dictionary<string, int> _slots = new(StringComparer.OrdinalIgnoreCase);
    private readonly int _default;
    private readonly bool _mix;

    private SpeechLanguagePrompt(ModelComponent component)
    {
        _default = component.ConfigValue("promptDefault", 0);
        _mix = component.ConfigValue("promptMix", false);
        var languages = new List<string>();
        foreach (string pair in component.ConfigValue("promptDictionary", "").Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            int at = pair.IndexOf('=', StringComparison.Ordinal);
            if (at > 0 && int.TryParse(pair[(at + 1)..], System.Globalization.CultureInfo.InvariantCulture, out int slot))
            {
                string tag = pair[..at];
                _slots[tag] = slot;
                if (!string.Equals(tag, Auto, StringComparison.OrdinalIgnoreCase))
                {
                    languages.Add(tag);
                }
            }
        }

        Languages = languages;
        CanDetectLanguage = _slots.TryGetValue(Auto, out int auto) && auto == _default;
    }

    /// <summary>The tags a request can name (the dictionary without "auto"), in the model's order; empty without a language prompt.</summary>
    public IReadOnlyList<string> Languages { get; }

    /// <summary>Whether the slot used without a language is the model's automatic detection ("auto").</summary>
    public bool CanDetectLanguage { get; }

    /// <summary>The language prompt of an encoder component (empty when it has none).</summary>
    /// <param name="encoder">The encoder component.</param>
    public static SpeechLanguagePrompt From(ModelComponent encoder) => new(encoder);

    /// <summary>
    /// Whether <paramref name="language"/> is a mixture this prompt takes as one: no tag of its own, but parts separated by '-', '+' or ','
    /// that all are tags, of more than one language ("ru-en" on GigaAM-Multilingual-v2, but not "ru-RU").
    /// </summary>
    /// <param name="language">The requested language, or <see langword="null"/>.</param>
    public bool IsMixture(string? language) => MixtureParts(language) is not null;

    /// <summary>
    /// The slots of a request's language: the default slot without one, the slots of a mixture (<see cref="IsMixture"/>), else the slot of the
    /// matching tag (<see cref="SpeechLanguages.TryMatch"/>: "de_DE" → "de-DE", "af" → "af-ZA", "German" → "de").
    /// </summary>
    /// <param name="language">The requested language, or <see langword="null"/>.</param>
    /// <exception cref="ArgumentException">The model has no prompt for the language.</exception>
    public int[] Slots(string? language)
    {
        if (SpeechLanguages.Normalize(language) is null)
        {
            return [_default];
        }

        if (MixtureParts(language) is { } parts)
        {
            return [.. parts.Select(part => _slots[part]).Distinct()];
        }

        return _slots.TryGetValue(language!, out int slot) || (SpeechLanguages.TryMatch(language!, Languages, out string? tag) && _slots.TryGetValue(tag, out slot))
            ? [slot]
            : throw new ArgumentException($"The model does not support the language '{language}' (supported: {string.Join(", ", Languages)}).", nameof(language));
    }

    private string[]? MixtureParts(string? language)
        => _mix && language is not null && !_slots.ContainsKey(language)
            && language.Split(['-', '+', ','], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) is { Length: > 1 } parts
            && parts.All(_slots.ContainsKey) && parts.Distinct(StringComparer.OrdinalIgnoreCase).Count() > 1
                ? parts
                : null;
}
