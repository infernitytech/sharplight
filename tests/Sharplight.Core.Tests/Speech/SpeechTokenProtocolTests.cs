using Sharplight.Models;
using Sharplight.Speech;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>The fixed prompt templates of <see cref="SpeechKeys.PromptTemplateIds"/>: language and task placeholders.</summary>
public sealed class SpeechTokenProtocolTests
{
    // canary-1b's ids (transcribe.cpp's GGUF): <|startoftranscript|> 3, en 4, es 5, de 6, transcribe 8, translate 9, pnc 11.
    private static SpeechTokenProtocol Canary1(bool withTranslate = true)
    {
        var metadata = new Dictionary<string, object>
        {
            [SpeechKeys.StartId] = 3,
            [SpeechKeys.EndId] = 2,
            [SpeechKeys.TranscribeId] = 8,
            [SpeechKeys.Languages] = (string[])["en", "es", "de"],
            [SpeechKeys.LanguageIds] = (int[])[4, 5, 6],
            [SpeechKeys.PromptTemplateIds] = (int[])[3, -1, -3, -2, 11],
        };
        if (withTranslate)
        {
            metadata[SpeechKeys.TranslateId] = 9;
        }

        return SpeechTokenProtocol.From(metadata);
    }

    /// <summary>The task slot is the transcribe token, the target language the source language.</summary>
    [Fact]
    public void Task_slot_transcribes()
        => Assert.Equal([3, 6, 8, 6, 11], Canary1().StartSequence(6, translate: false, timestamps: false));

    /// <summary>Translating puts the translate token in the task slot and English as the target.</summary>
    [Fact]
    public void Task_slot_translates_into_english()
        => Assert.Equal([3, 6, 9, 4, 11], Canary1().StartSequence(6, translate: true, timestamps: false));

    /// <summary>A template with a task slot but no translate token cannot translate.</summary>
    [Fact]
    public void Task_slot_without_translate_token_refuses_translation()
        => Assert.Throws<NotSupportedException>(() => Canary1(withTranslate: false).StartSequence(6, translate: true, timestamps: false));

    /// <summary>A template whose task slot has a translate token translates; without the token it does not.</summary>
    [Fact]
    public void Task_slot_translates_only_with_a_translate_token()
    {
        Assert.True(Canary1().CanTranslate);
        Assert.False(Canary1(withTranslate: false).CanTranslate);
    }

    /// <summary>
    /// A template without a task slot translates through its target-language slot (canary-1b-v2); one whose language slots are both the
    /// source (Cohere Transcribe) does not, and asking it to fails.
    /// </summary>
    [Fact]
    public void Target_slot_translates_and_a_source_only_template_refuses()
    {
        var canary2 = Template([3, -1, -2, 11]);
        Assert.True(canary2.CanTranslate);
        Assert.Equal([3, 6, 4, 11], canary2.StartSequence(6, translate: true, timestamps: false));

        var cohere = Template([3, -1, -1, 11]);
        Assert.False(cohere.CanTranslate);
        Assert.Equal([3, 6, 6, 11], cohere.StartSequence(6, translate: false, timestamps: false));
        Assert.Throws<NotSupportedException>(() => cohere.StartSequence(6, translate: true, timestamps: false));
    }

    /// <summary>Start / language / task prompts (Whisper) translate when the model has a translate token.</summary>
    [Fact]
    public void Whisper_prompt_translates_with_a_translate_token()
    {
        Assert.True(Whisper(translateId: 9).CanTranslate);
        Assert.False(Whisper(translateId: null).CanTranslate);
        Assert.Throws<NotSupportedException>(() => Whisper(translateId: null).StartSequence(null, translate: true, timestamps: false));
    }

    private static SpeechTokenProtocol Template(int[] template) => SpeechTokenProtocol.From(new Dictionary<string, object>
    {
        [SpeechKeys.StartId] = 3,
        [SpeechKeys.EndId] = 2,
        [SpeechKeys.Languages] = (string[])["en", "es", "de"],
        [SpeechKeys.LanguageIds] = (int[])[4, 5, 6],
        [SpeechKeys.PromptTemplateIds] = template,
    });

    private static SpeechTokenProtocol Whisper(int? translateId)
    {
        var metadata = new Dictionary<string, object>
        {
            [SpeechKeys.StartId] = 3,
            [SpeechKeys.EndId] = 2,
            [SpeechKeys.TranscribeId] = 8,
        };
        if (translateId is int id)
        {
            metadata[SpeechKeys.TranslateId] = id;
        }

        return SpeechTokenProtocol.From(metadata);
    }
}
