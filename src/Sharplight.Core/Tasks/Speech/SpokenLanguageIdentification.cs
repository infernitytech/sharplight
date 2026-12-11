using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>The result of <see cref="ISpokenLanguageIdentifier.IdentifyAsync"/>.</summary>
/// <param name="Languages">
/// The languages, most probable first: <see cref="LabelScore.Label"/> is the language (the model's code, or the candidate's spelling when the request
/// named <see cref="SpokenLanguageIdentificationOptions.Candidates"/>), <see cref="LabelScore.Score"/> its probability (softmax over the model's languages or
/// the candidates), <see cref="LabelScore.Index"/> its position in <see cref="ISpokenLanguageIdentifier.Languages"/> and <see cref="LabelScore.Logit"/> the model's raw output.
/// </param>
public sealed record SpokenLanguageIdentification(IReadOnlyList<LabelScore> Languages)
{
    /// <summary>The most probable language, or <see langword="null"/> when the result is empty.</summary>
    public string? Language => Languages.Count > 0 ? Languages[0].Label : null;

    /// <summary>The probability of <see cref="Language"/> (0 when the result is empty).</summary>
    public float Probability => Languages.Count > 0 ? Languages[0].Score : 0f;
}
