using Sharplight.Vision;

namespace Sharplight.ImageGeneration;

/// <summary>
/// One control condition of a request (<see cref="ImageGenerationRequest.Controls"/>): a control image for one ControlNet pass, with its own
/// scale and, for union ControlNets, control mode.
/// </summary>
/// <param name="Image">The control image (a canny edge map, depth map, pose skeleton, ... as the ControlNet was trained on), resized to the output size.</param>
public sealed record ControlCondition(ImageInput Image)
{
    /// <summary>The scale of this condition's residuals (diffusers' <c>controlnet_conditioning_scale</c> entry), or <see langword="null"/> for
    /// <see cref="ImageGenerationOptions.ControlScale"/>.</summary>
    public float? Scale { get; init; }

    /// <summary>
    /// For union ControlNets (<see cref="ImageGenerationDefaults.ControlModes"/>): the control mode of the image (its row of the ControlNet's mode
    /// embedding, as the ControlNet's model card numbers them: canny, tile, depth, ...), or <see langword="null"/> for
    /// <see cref="ImageGenerationOptions.ControlMode"/>. Ignored by single-mode ControlNets.
    /// </summary>
    public int? Mode { get; init; }

    /// <summary>
    /// The fraction of the steps after which this condition starts to apply, in [0, 1) (diffusers' per-ControlNet <c>control_guidance_start</c>
    /// entry), or <see langword="null"/> for <see cref="ImageGenerationOptions.ControlStart"/>.
    /// </summary>
    public float? Start { get; init; }

    /// <summary>
    /// The fraction of the steps after which this condition stops applying, in (0, 1] (diffusers' per-ControlNet <c>control_guidance_end</c>
    /// entry), or <see langword="null"/> for <see cref="ImageGenerationOptions.ControlEnd"/>.
    /// </summary>
    public float? End { get; init; }
}
