using System.Text.Json;
using Sharplight.Models;
using Sharplight.Speech;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>The language prompt of speech encoders (Nemotron ASR streaming, GigaAM-Multilingual-v2) takes locales, names and mixtures (#1462).</summary>
public sealed class SpeechLanguagePromptTests
{
    private static SpeechLanguagePrompt Prompt(string dictionary, int defaultSlot, bool mix = false) => SpeechLanguagePrompt.From(new ModelComponent
    {
        Role = ModelComponentRoles.Encoder,
        Config = new Dictionary<string, JsonElement>
        {
            ["promptDictionary"] = JsonSerializer.SerializeToElement(dictionary),
            ["promptDefault"] = JsonSerializer.SerializeToElement(defaultSlot),
            ["promptMix"] = JsonSerializer.SerializeToElement(mix),
        },
    });

    /// <summary>Nemotron's dictionary: "de" and "de-DE" share a slot, "af" finds "af-ZA", no language is the "auto" slot.</summary>
    [Fact]
    public void Nemotron_tags_select_their_slots()
    {
        var prompt = Prompt("af-ZA=54,auto=101,de=9,de-DE=9,en=0,en-US=0,en-GB=1", 101);
        Assert.True(prompt.CanDetectLanguage);
        Assert.Equal(["af-ZA", "de", "de-DE", "en", "en-US", "en-GB"], prompt.Languages);
        Assert.Equal([101], prompt.Slots(null));
        Assert.Equal([101], prompt.Slots("auto"));
        Assert.Equal([9], prompt.Slots("de"));
        Assert.Equal([9], prompt.Slots("de_DE"));
        Assert.Equal([9], prompt.Slots("German"));
        Assert.Equal([54], prompt.Slots("af"));
        Assert.Equal([1], prompt.Slots("en-gb"));
        Assert.Equal([0], prompt.Slots("en-AU"));
        Assert.Throws<ArgumentException>(() => prompt.Slots("ja"));
    }

    /// <summary>A mixing prompt keeps its mixtures ("ru-en") instead of reading them as a locale of Russian.</summary>
    [Fact]
    public void Mixtures_stay_mixtures()
    {
        var prompt = Prompt("auto=0,ru=1,en=2,kk=3", 0, mix: true);
        Assert.True(prompt.IsMixture("ru-en"));
        Assert.False(prompt.IsMixture("ru-RU"));
        Assert.Equal([1, 2], prompt.Slots("ru-en"));
        Assert.Equal([1], prompt.Slots("ru-RU"));
    }

    /// <summary>A prompt whose default is not "auto" cannot detect the language; no prompt at all has no languages.</summary>
    [Fact]
    public void Detection_needs_the_auto_slot()
    {
        Assert.False(Prompt("en=0,de=1", 0).CanDetectLanguage);
        var none = SpeechLanguagePrompt.From(new ModelComponent { Role = ModelComponentRoles.Encoder });
        Assert.False(none.CanDetectLanguage);
        Assert.Empty(none.Languages);
    }
}
