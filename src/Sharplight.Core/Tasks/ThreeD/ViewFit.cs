namespace Sharplight.ThreeD;

/// <summary>How a reconstruction model fits each view to its input size (<see cref="SceneReconstructionOptions.ViewFit"/>).</summary>
public enum ViewFit
{
    /// <summary>The width becomes the model's side (518 for VGGT), the height follows the aspect ratio (a multiple of the patch size) and is centre-cropped to
    /// the side when longer (VGGT's <c>load_and_preprocess_images</c> default, "crop").</summary>
    Crop,

    /// <summary>The longer side becomes the model's side and the view is padded with white to a square, so no pixel is lost ("pad").</summary>
    Pad,
}
