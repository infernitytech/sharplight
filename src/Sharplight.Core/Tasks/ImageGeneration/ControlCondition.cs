using Sharplight.Vision;

namespace Sharplight.ImageGeneration;

/// <summary>
/// One control condition of a request (<see cref="ImageGenerationRequest.Controls"/>): a control image for one ControlNet pass, with its own
/// scale, step range and, for union ControlNets, control mode.
/// </summary>
/// <param name="Image">The control image (a canny edge map, depth map, pose skeleton, ... as the ControlNet was trained on), resized to the output size.</param>
public sealed record ControlCondition(RgbImage Image)
{
    /// <summary>
    /// How strongly this condition steers the denoiser (the scale of its residuals, diffusers' <c>controlnet_conditioning_scale</c> entry), or
    /// <see langword="null"/> for 1.
    /// </summary>
    public float? Scale { get; init; }

    /// <summary>
    /// For union ControlNets (<see cref="ImageGenerationCapabilities.ControlModes"/>: InstantX / Shakker-Labs FLUX.1 Union): the control mode of the
    /// image (its row of the ControlNet's mode embedding, as the ControlNet's model card numbers them: canny, tile, depth, ...; diffusers'
    /// <c>control_mode</c>); required by union ControlNets, ignored by single-mode ControlNets.
    /// </summary>
    public int? Mode { get; init; }

    /// <summary>
    /// The fraction of the steps after which this condition starts to apply, in [0, 1) (diffusers' per-ControlNet <c>control_guidance_start</c>
    /// entry), or <see langword="null"/> for 0.
    /// </summary>
    public float? Start { get; init; }

    /// <summary>
    /// The fraction of the steps after which this condition stops applying, in (0, 1] (diffusers' per-ControlNet <c>control_guidance_end</c>
    /// entry), or <see langword="null"/> for 1.
    /// </summary>
    public float? End { get; init; }

    /// <summary>
    /// How the control image goes into the VAE encoder of a ControlNet that takes VAE latents, or <see langword="null"/> for
    /// <see cref="ControlImageEncoding.Signed"/> (diffusers' plain ControlNet pipelines). stabilityai/stable-diffusion-3.5-large-controlnet-canny
    /// was trained on <see cref="ControlImageEncoding.HalfByteRange"/> (its model card and Stability AI's reference inference); its diffusers
    /// files do not tell, so set it here. ControlNets that take pixels and inpainting ControlNets accept only <see cref="ControlImageEncoding.Signed"/>.
    /// </summary>
    public ControlImageEncoding? Encoding { get; init; }
}
