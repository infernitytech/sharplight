namespace Sharplight.Speech;

/// <summary>Settings of one <see cref="ISpokenLanguageIdentifier.IdentifyAsync"/> request.</summary>
public sealed record SpokenLanguageIdentificationOptions
{
    /// <summary>
    /// The languages the answer may be, or <see langword="null"/> for every language of the model. Each is matched to the model's languages
    /// like a recognizer's language (<see cref="SpeechLanguages.TryMatch"/>: codes, BCP-47 locales such as <c>en-US</c>, English names) and reported in
    /// the spelling given here, so a recognizer's <see cref="ISpeechRecognizer.SupportedLanguages"/> can be passed as they are and the answer fed back into
    /// <see cref="SpeechRecognitionOptions.Language"/>. The probabilities are renormalized over the matched candidates; candidates the model does not know
    /// are left out of the answer. Default <see langword="null"/>.
    /// </summary>
    public IReadOnlyCollection<string>? Candidates { get; init; }

    /// <summary>The number of languages returned, most probable first (0 for all of them). Default 5.</summary>
    public int TopK { get; init; } = 5;
}
