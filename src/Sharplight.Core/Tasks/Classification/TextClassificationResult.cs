namespace Sharplight.Classification;

/// <summary>The result of <see cref="ITextClassifier.ClassifyAsync"/> or <see cref="IZeroShotTextClassifier.ClassifyAsync"/> for one text.</summary>
/// <param name="Predictions">The labels, highest score first (at most the requested top-k).</param>
/// <param name="TokenCount">Tokens the model read for the text (zero-shot: summed over the candidate pairs).</param>
public sealed record TextClassificationResult(IReadOnlyList<TextLabelScore> Predictions, int TokenCount)
{
    /// <summary>The best label, or <see langword="null"/> when no label was returned.</summary>
    public TextLabelScore? Top => Predictions.Count > 0 ? Predictions[0] : null;
}
