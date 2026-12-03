using System.Numerics;

namespace Sharplight.ThreeD;

/// <summary>
/// The query points of <see cref="MeshGenerationRequest.TrackQueries"/> followed into one view of a <see cref="SceneReconstructionResult"/> (VGGT's tracking head):
/// one entry per query point, in request order. Positions are pixel positions with the first pixel's centre at (0, 0), x right, y down.
/// </summary>
/// <param name="Positions">Where each point is in the view as the model saw it (<see cref="ReconstructedView.Width"/> x <see cref="ReconstructedView.Height"/>,
/// the frame of its depth and point maps). In the first view these are the queries themselves.</param>
/// <param name="ImagePositions">The same positions in the view's input image (before fitting and padding); they may fall outside the image.</param>
/// <param name="Visibility">The probability (0 to 1) that the point is visible in this view (not occluded, not out of frame).</param>
/// <param name="Confidence">The model's confidence (0 to 1) in the position.</param>
public sealed record TrackedPoints(ReadOnlyMemory<Vector2> Positions, ReadOnlyMemory<Vector2> ImagePositions, ReadOnlyMemory<float> Visibility,
    ReadOnlyMemory<float> Confidence);
