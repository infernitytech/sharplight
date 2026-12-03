namespace Sharplight.ThreeD;

/// <summary>Which prediction of a multi-view reconstruction model the point cloud is built from (<see cref="SceneReconstructionOptions.PointSource"/>).</summary>
public enum ReconstructionPointSource
{
    /// <summary>Each view's depth map unprojected with its predicted camera, weighted by the depth confidence (VGGT's more accurate branch).</summary>
    DepthAndCameras,

    /// <summary>The world point map the model predicts per pixel directly, weighted by its own confidence.</summary>
    PointMap,
}
