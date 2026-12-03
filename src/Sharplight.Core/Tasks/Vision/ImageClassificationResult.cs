using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>The result of <see cref="IImageClassifier.ClassifyAsync"/>.</summary>
/// <param name="Predictions">The best classes, highest score first.</param>
public sealed record ImageClassificationResult(IReadOnlyList<LabelScore> Predictions)
{
    /// <summary>The best class, or <see langword="null"/> when no class was requested.</summary>
    public LabelScore? Top => Predictions.Count > 0 ? Predictions[0] : null;
}
