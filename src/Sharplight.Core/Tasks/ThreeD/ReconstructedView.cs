namespace Sharplight.ThreeD;

/// <summary>
/// One view of a <see cref="SceneReconstructionResult"/>, at the size the model ran at (<see cref="Width"/> x <see cref="Height"/>, after fitting and padding); every
/// map is row-major with one entry (or x, y, z) per pixel.
/// </summary>
/// <param name="Width">The width in pixels.</param>
/// <param name="Height">The height in pixels.</param>
/// <param name="Rgb">The prepared view, r, g, b per pixel.</param>
/// <param name="Depth">The depth along the camera's z axis per pixel (the scene's scale is the model's: VGGT normalizes it to the first view).</param>
/// <param name="DepthConfidence">The depth head's confidence per pixel (≥ 1, higher is surer).</param>
/// <param name="WorldPoints">The point head's world position x, y, z per pixel (OpenCV axes, first camera frame).</param>
/// <param name="PointConfidence">The point head's confidence per pixel (≥ 1).</param>
/// <param name="Camera">The predicted camera.</param>
public sealed record ReconstructedView(int Width, int Height, ReadOnlyMemory<byte> Rgb, ReadOnlyMemory<float> Depth, ReadOnlyMemory<float> DepthConfidence, ReadOnlyMemory<float> WorldPoints, ReadOnlyMemory<float> PointConfidence,
    CameraParameters Camera);
