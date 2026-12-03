using Sharplight.Speech;
using Sharplight.Speech.Normalization;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>The one voice value of <see cref="SpeechSynthesisOptions.Voice"/> and the text normalizer sentinels (#1084).</summary>
public sealed class SpeechVoiceTests
{
    [Fact]
    public void A_voice_is_a_name_a_recording_or_a_profile()
    {
        SpeechSynthesisOptions named = new() { Voice = "af_heart" };
        Assert.Equal(SpeechVoice.Named("af_heart"), named.Voice);
        Assert.Equal("af_heart", named.Voice!.Name);
        Assert.Null(named.Voice.Recording);
        Assert.Null(named.Voice.Profile);

        var recording = new Sharplight.Audio.AudioBuffer(new float[160], 16000);
        var cloned = SpeechVoice.FromRecording(recording, "  ");
        Assert.Same(recording, cloned.Recording);
        Assert.Null(cloned.RecordingText);
        Assert.Null(cloned.Name);
        Assert.Equal("reference", cloned.ToString());
        Assert.Equal("words", SpeechVoice.FromRecording(recording, "words").RecordingText);

        var profile = new VoiceProfile { Name = "anna", Architecture = "test", Tensors = new Dictionary<string, VoiceTensor>() };
        SpeechSynthesisOptions saved = new() { Voice = profile, SpeakerVoices = new Dictionary<string, SpeechVoice> { ["2"] = SpeechVoice.Named("bob") } };
        Assert.Same(profile, saved.Voice!.Profile);
        Assert.Equal("anna", saved.Voice.ToString());
        Assert.Equal("bob", saved.SpeakerVoices!["2"].Name);

        Assert.Null(new SpeechSynthesisOptions { Voice = (string?)null }.Voice);
        Assert.Throws<ArgumentException>(() => SpeechVoice.Named(" "));
        Assert.Throws<ArgumentNullException>(() => SpeechVoice.FromRecording(null!));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void The_normalizer_member_has_none_and_default_sentinels(bool byDefault)
    {
        const string Written = "I have 3 cats.";
        const string Spoken = "I have three cats.";
        Assert.Equal(Spoken, TextNormalizers.For("en").Normalize(Written));

        Assert.Equal(byDefault ? Spoken : Written, new SpeechSynthesisOptions().NormalizedText(Written, byDefault: byDefault));
        Assert.Equal(byDefault ? Spoken : Written, ((SpeechSynthesisOptions?)null).NormalizedText(Written, byDefault: byDefault));
        Assert.Equal(Written, new SpeechSynthesisOptions { TextNormalizer = TextNormalizers.None }.NormalizedText(Written, byDefault: byDefault));
        Assert.Equal(Spoken, new SpeechSynthesisOptions { TextNormalizer = TextNormalizers.Default }.NormalizedText(Written, byDefault: byDefault));
        Assert.Equal("Ich habe drei Katzen.",
            new SpeechSynthesisOptions { TextNormalizer = TextNormalizers.Default, Language = "de" }.NormalizedText("Ich habe 3 Katzen.", byDefault: byDefault));
        Assert.Equal("ICH HABE 3 KATZEN.", new SpeechSynthesisOptions { TextNormalizer = new Upper() }.NormalizedText("Ich habe 3 Katzen.", byDefault: byDefault));
        Assert.Equal(Written, TextNormalizers.None.Normalize(Written));
        Assert.Equal(Spoken, TextNormalizers.Default.Normalize(Written));
    }

    private sealed class Upper : ITextNormalizer
    {
        public string Language => "de";

        public string Normalize(string text) => text.ToUpperInvariant();
    }
}
