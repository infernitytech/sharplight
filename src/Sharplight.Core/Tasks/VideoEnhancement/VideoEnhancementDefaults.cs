namespace Sharplight.VideoEnhancement;

/// <summary>
/// What a video enhancer does without options (<see cref="IVideoEnhancer.Defaults"/>), for front ends that offer the choices; the sizes and
/// frame counts it takes are in <see cref="VideoEnhancementCapabilities"/>.
/// </summary>
/// <param name="Scale">The enlargement when the request gives no size.</param>
/// <param name="ColorCorrection">The default colour correction.</param>
/// <param name="FramesPerBatch">The default frames per batch, or 0 for the whole clip at once.</param>
public sealed record VideoEnhancementDefaults(float Scale, VideoColorCorrection ColorCorrection, int FramesPerBatch);
