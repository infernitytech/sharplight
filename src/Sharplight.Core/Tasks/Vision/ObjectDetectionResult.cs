namespace Sharplight.Vision;

/// <summary>
/// The result of <see cref="IObjectDetector.DetectAsync"/>. It owns the objects' masks (docs/api/buffers.md, #1514): disposing it disposes every
/// <see cref="DetectedObject.Mask"/>, which returns their pooled pixels.
/// </summary>
/// <param name="Objects">The detected objects, best score first; in reading order (<see cref="DetectedObject.ReadingOrder"/>) for models that predict one.</param>
public sealed record ObjectDetectionResult(IReadOnlyList<DetectedObject> Objects) : IDisposable
{
    /// <summary>Disposes every object's mask. Idempotent.</summary>
    public void Dispose()
    {
        foreach (var detected in Objects)
        {
            detected.Mask?.Dispose();
        }
    }
}
