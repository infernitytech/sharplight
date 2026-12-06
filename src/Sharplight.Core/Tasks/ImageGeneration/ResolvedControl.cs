namespace Sharplight.ImageGeneration;

/// <summary>
/// A control condition of a run: its image (null for an idle ControlNet of a set), residual scale, control mode (0 for single-mode ControlNets),
/// the fractions of the steps it applies between (diffusers' per-net <c>control_guidance_start</c> / <c>_end</c>) and how its image goes into
/// the VAE encoder.
/// </summary>
internal sealed record ResolvedControl(Sharplight.Vision.RgbImage? Image, float Scale, int Mode, float Start = 0f, float End = 1f,
    ControlImageEncoding Encoding = ControlImageEncoding.Signed);
