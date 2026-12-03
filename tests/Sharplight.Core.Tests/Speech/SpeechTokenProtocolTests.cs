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
}
