using Sharplight.Llm;

namespace Sharplight.Speech;

/// <summary>Per-request settings of <see cref="ISpeechSynthesizer"/>; implementations ignore what their model cannot do.</summary>
public sealed record SpeechSynthesisOptions
{
    /// <summary>
    /// The voice to speak with: one of the model's voices by name (<see cref="ISpeechSynthesizer.Voices"/>; a string converts), a recording to clone with
    /// its words (<see cref="SpeechVoice.FromRecording"/>) or a saved voice (<see cref="SpeechVoice.FromProfile"/>), or <see langword="null"/> for the
    /// model's default voice. For a multi-speaker script it is the voice of the first speaker unless <see cref="SpeakerVoices"/> names one.
    /// </summary>
    public SpeechVoice? Voice { get; init; }

    /// <summary>Language of the text (ISO 639-1, e.g. <c>en</c>), or <see langword="null"/> to let the model decide.</summary>
    public string? Language { get; init; }

    /// <summary>Speaking rate relative to the model's natural rate (1 = unchanged).</summary>
    public float Speed { get; init; } = 1f;

    /// <summary>
    /// Token selection of models that generate codec or acoustic tokens autoregressively. Left at its defaults (only <see cref="SamplingOptions.Seed"/>
    /// set, or nothing), the model's own sampling settings apply with that seed.
    /// </summary>
    public SamplingOptions Sampling { get; init; } = new();

    /// <summary>
    /// A natural-language instruction on how to speak (dialect, emotion, speed), for models that take one (CosyVoice 3); <see langword="null"/> for none.
    /// </summary>
    public string? Instructions { get; init; }

    /// <summary>
    /// How the text is rewritten before it reaches the model: <see langword="null"/> (the default) for the model's own choice (the built-in normalizer of
    /// <see cref="Language"/> or of the text's script for the models that benefit from it: numbers, dates, times, currency amounts, percentages and
    /// abbreviations spelled as words in EN, DE, FR, ES, IT, PT, ZH and JA), <see cref="Normalization.TextNormalizers.None"/> to pass the text as written,
    /// <see cref="Normalization.TextNormalizers.Default"/> for the built-in normalizer on every model, or a normalizer of your own.
    /// </summary>
    public Normalization.ITextNormalizer? TextNormalizer { get; init; }

    /// <summary>
    /// The voices of the speakers of a multi-speaker script (speaker label as written in the script, for example <c>1</c> for <c>Speaker 1:</c>, to its voice), for models that
    /// speak several voices in one request (VibeVoice); a speaker without an entry gets the model's own voice, except the first, who gets <see cref="Voice"/>.
    /// </summary>
    public IReadOnlyDictionary<string, SpeechVoice>? SpeakerVoices { get; init; }

    /// <summary>Denoising steps per frame of models whose acoustic features come from a diffusion head (VibeVoice), or <see langword="null"/> for the model's default; more steps cost more time.</summary>
    public int? DiffusionSteps { get; init; }

    /// <summary>
    /// Classifier-free guidance scale of models with a diffusion head (VibeVoice) and of Kyutai TTS (tts-1.6b-en_fr's distilled <c>cfg</c> condition: 1 to 4 in steps of 0.5;
    /// tts-0.75b-en-public's real guidance: any value), or <see langword="null"/> for the model's default; 1 turns guidance off.
    /// </summary>
    public float? GuidanceScale { get; init; }
}
