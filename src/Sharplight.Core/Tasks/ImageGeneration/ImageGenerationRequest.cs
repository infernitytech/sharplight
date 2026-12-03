using Sharplight.Vision;

namespace Sharplight.ImageGeneration;

/// <summary>What to generate (<see cref="IImageGenerator"/>).</summary>
public sealed record ImageGenerationRequest
{
    /// <summary>The text prompt.</summary>
    public required string Prompt { get; init; }

    /// <summary>What the image should not show (classifier-free guidance's negative conditioning), or <see langword="null"/>.</summary>
    public string? NegativePrompt { get; init; }

    /// <summary>An input image for image-to-image generation, or <see langword="null"/> for text-to-image.</summary>
    public ImageInput? Image { get; init; }

    /// <summary>
    /// For image-to-image: how much of <see cref="Image"/> is replaced, in [0, 1] (1 = ignore the input entirely), or <see langword="null"/> for
    /// <see cref="DefaultStrength"/>.
    /// </summary>
    public float? Strength { get; init; }

    /// <summary>The <see cref="Strength"/> of a request that gives none (diffusers' default).</summary>
    public const float DefaultStrength = 0.75f;

    /// <summary>
    /// For inpainting: which parts of <see cref="Image"/> to regenerate (bright pixels; the mask is resized to the output and
    /// thresholded at half intensity per latent pixel), or <see langword="null"/> to regenerate the whole image. Requires
    /// <see cref="Image"/>.
    /// </summary>
    public ImageInput? Mask { get; init; }

    /// <summary>
    /// For editing models (<see cref="ImageGenerationCapabilities.MaxReferenceImages"/>; FLUX.1 Kontext, FLUX.2): the images the prompt
    /// describes changes to (the instruction), resized to the output size; the output size defaults to the first one's. <see langword="null"/>
    /// or empty for text-to-image.
    /// </summary>
    public IReadOnlyList<ImageInput>? ReferenceImages { get; init; }

    /// <summary>
    /// For models with ControlNets (<see cref="ImageGenerationCapabilities.SupportsControl"/>): the control conditions, each a control image (a
    /// canny edge map, depth map, pose skeleton, ... as the ControlNet was trained on) with its own scale, mode and step range. One condition
    /// for a single ControlNet; several at once for multi-ControlNet (diffusers' <c>MultiControlNetModel</c> / <c>FluxMultiControlNetModel</c> /
    /// <c>SD3MultiControlNetModel</c>; the SD 1.x / 2.x / XL UNets, FLUX.1, SD3). With several ControlNets loaded (roles <c>controlnet</c>,
    /// <c>controlnet:2</c>, ...) condition k runs ControlNet k (ControlNets without a condition do not apply); with one (FLUX.1, SD3), every
    /// condition runs it (a union ControlNet with one image per control mode). The residuals are summed. <see langword="null"/> or empty to
    /// generate without control (the ControlNet is not run). The output size defaults to the first image's size. An inpainting ControlNet (SD3)
    /// takes <see cref="Image"/> and <see cref="Mask"/> as its condition: leave this empty, or give one condition with that same
    /// <see cref="Image"/> instance to set its scale and step range.
    /// </summary>
    public IReadOnlyList<ControlCondition>? Controls { get; init; }
}
