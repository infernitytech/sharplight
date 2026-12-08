namespace Sharplight.ImageGeneration;

/// <summary>
/// How a control image goes into the VAE encoder of a ControlNet that takes VAE latents (SD3 / SD3.5 and FLUX ControlNets;
/// <see cref="ControlCondition.Encoding"/>), that is the value range the ControlNet was trained on. Its pixels are <c>x</c> in [0, 1].
/// </summary>
public enum ControlImageEncoding
{
    /// <summary>
    /// <c>2x − 1</c>, values in [−1, 1]: the VAE's usual input, as every diffusers ControlNet pipeline encodes control images (its default
    /// <c>VaeImageProcessor</c>) and Stability AI's reference inference encodes its blur and depth ControlNets.
    /// </summary>
    Signed,

    /// <summary>
    /// <c>x · 255 · 0.5 + 0.5</c>, values in [0.5, 128]: what Stability AI's reference inference (<c>sd3_infer.py</c> of Stability-AI/sd3.5)
    /// feeds the VAE encoder for its 8B canny ControlNet (<c>control_type</c> 1), and the model card of
    /// stabilityai/stable-diffusion-3.5-large-controlnet-canny through its <c>SD3CannyImageProcessor</c>, so the encoding that ControlNet was
    /// trained with. Not for ControlNets that take pixels (UNet, XLabs) or inpainting ControlNets.
    /// </summary>
    HalfByteRange,
}
