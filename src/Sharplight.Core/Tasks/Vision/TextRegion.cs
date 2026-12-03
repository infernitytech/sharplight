namespace Sharplight.Vision;

/// <summary>One piece of recognized text of a <see cref="TextRecognitionResult"/>.</summary>
/// <param name="Text">The text.</param>
/// <param name="Box">Where the text is in pixels of the image, or <see langword="null"/> when the model does not locate it (line recognizers read the whole image).</param>
public sealed record TextRegion(string Text, BoundingBox? Box)
{
    /// <summary>
    /// How sure the recognizer is of the text, 0 to 1 (PaddleOCR: the mean probability of the decoded characters), or <see langword="null"/> when the model
    /// gives no score.
    /// </summary>
    public float? Confidence { get; init; }
}
