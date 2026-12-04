using Sharplight.Models;
using Sharplight.Speech;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>
/// The shared language handling of speech requests (#1462): BCP-47 tags normalized to the model's own codes, and models that cannot detect
/// the language failing requests without one instead of assuming English.
/// </summary>
public sealed class SpeechLanguagesTests
{
    // Part of Nemotron ASR streaming's prompt dictionary: bare codes, locales, a region-only entry ("af-ZA") and two Chinese locales.
    private static readonly string[] s_nemotron = ["af-ZA", "de", "de-DE", "en", "en-GB", "en-US", "enGB", "es", "es-ES", "es-US", "zh-CN", "zh-TW", "zh-ZH", "nb", "no"];

    /// <summary>Locales, underscores, case and English names all normalize to the ISO 639 code; blank and "auto" to none.</summary>
    [Theory]
    [InlineData("de-DE", "de")]
    [InlineData("de_DE", "de")]
    [InlineData("DE", "de")]
    [InlineData(" de ", "de")]
    [InlineData("German", "de")]
    [InlineData("zh-Hant-TW", "zh")]
    [InlineData("yue", "yue")]
    [InlineData("auto", null)]
    [InlineData("", null)]
    [InlineData(null, null)]
    public void Normalizes_tags(string? tag, string? expected) => Assert.Equal(expected, SpeechLanguages.Normalize(tag));

    /// <summary>A request finds the model's own code: the same tag, the bare code, else a locale of the language, also through equivalent codes.</summary>
    [Theory]
    [InlineData("de", "de")]
    [InlineData("de-DE", "de-DE")]
    [InlineData("de_de", "de-DE")]
    [InlineData("de-AT", "de")]
    [InlineData("German", "de")]
    [InlineData("af", "af-ZA")]
    [InlineData("zh", "zh-ZH")]
    [InlineData("zh_TW", "zh-TW")]
    [InlineData("en-AU", "en")]
    [InlineData("es-MX", "es")]
    [InlineData("no", "no")]
    [InlineData("nb-NO", "nb")]
    public void Matches_the_models_codes(string requested, string expected)
    {
        Assert.True(SpeechLanguages.TryMatch(requested, s_nemotron, out string? code));
        Assert.Equal(expected, code);
    }

    /// <summary>Bare model codes take locales and equivalent codes (Canary's "de" for "de-DE", Whisper's "jw" for "jv").</summary>
    [Theory]
    [InlineData("de-DE", "de")]
    [InlineData("DE", "de")]
    [InlineData("fr_FR", "fr")]
    [InlineData("jv", "jw")]
    [InlineData("iw-IL", "he")]
    public void Matches_bare_codes(string requested, string expected)
    {
        Assert.True(SpeechLanguages.TryMatch(requested, ["en", "de", "es", "fr", "jw", "he"], out string? code));
        Assert.Equal(expected, code);
    }

    /// <summary>Languages the model lacks do not match.</summary>
    [Fact]
    public void Unknown_languages_do_not_match() => Assert.False(SpeechLanguages.TryMatch("ja-JP", ["en", "de"], out _));

    /// <summary>A model that cannot detect the language and supports several fails a request without one, naming the supported languages.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("auto")]
    public void Missing_language_fails_when_the_model_cannot_detect_it(string? language)
    {
        var error = Assert.Throws<ArgumentException>(() => SpeechLanguages.Resolve(language, ["en", "de", "es", "fr"], canDetectLanguage: false));
        Assert.Contains("needs one", error.Message, StringComparison.Ordinal);
        Assert.Contains("en, de, es, fr", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Without a language: detection, a model without languages and a single-language model need none; translating defaults to English.</summary>
    [Fact]
    public void Missing_language_is_fine_where_nothing_is_assumed()
    {
        Assert.Null(SpeechLanguages.Resolve(null, ["en", "de"], canDetectLanguage: true));
        Assert.Null(SpeechLanguages.Resolve(null, [], canDetectLanguage: false));
        Assert.Equal("en", SpeechLanguages.Resolve(null, ["en"], canDetectLanguage: false));
        Assert.Equal("en", SpeechLanguages.Resolve(null, ["en", "de", "es", "fr"], canDetectLanguage: false, translate: true));
    }

    /// <summary>A named language resolves to the model's code, or is normalized when the model takes none; unsupported ones fail.</summary>
    [Fact]
    public void Named_language_resolves_to_the_models_code()
    {
        Assert.Equal("de", SpeechLanguages.Resolve("de-DE", ["en", "de"], canDetectLanguage: false));
        Assert.Equal("de", SpeechLanguages.Resolve("de_DE", [], canDetectLanguage: false));
        Assert.Equal("af-ZA", SpeechLanguages.Resolve("af", s_nemotron, canDetectLanguage: true));
        var error = Assert.Throws<ArgumentException>(() => SpeechLanguages.Resolve("ja", ["en", "de"], canDetectLanguage: false));
        Assert.Contains("'ja'", error.Message, StringComparison.Ordinal);
    }

    /// <summary>The prompt protocol takes locales and names for its language tokens (canary-1b: en 4, es 5, de 6).</summary>
    [Fact]
    public void Protocol_language_tokens_take_locales()
    {
        var protocol = SpeechTokenProtocol.From(new Dictionary<string, object>
        {
            [SpeechKeys.StartId] = 3,
            [SpeechKeys.EndId] = 2,
            [SpeechKeys.Languages] = (string[])["en", "es", "de"],
            [SpeechKeys.LanguageIds] = (int[])[4, 5, 6],
        });
        Assert.Equal(6, protocol.LanguageToken("de-DE"));
        Assert.Equal(6, protocol.LanguageToken("de_DE"));
        Assert.Equal(5, protocol.LanguageToken("Spanish"));
        Assert.Throws<ArgumentException>(() => protocol.LanguageToken("fr"));
    }
}
