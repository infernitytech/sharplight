namespace Sharplight.VideoGeneration;

/// <summary>
/// The values a video generator uses for the options a request leaves unset (<see cref="VideoGenerationOptions"/>); a front end that shows these
/// options reads them with <see cref="IVideoGenerator.Defaults"/>. What the model accepts is in <see cref="VideoGenerationCapabilities"/>.
/// </summary>
/// <param name="Width">Default width in pixels.</param>
/// <param name="Height">Default height in pixels.</param>
/// <param name="Frames">Default frame count.</param>
/// <param name="FramesPerSecond">Native playback rate.</param>
/// <param name="Steps">Default number of denoising steps.</param>
/// <param name="GuidanceScale">Default classifier-free guidance scale.</param>
/// <param name="Sampler">Default sampler (<see cref="ImageGeneration.Samplers"/> names).</param>
/// <param name="NegativePrompt">The negative prompt used when a request gives none (the model's published default), or <see langword="null"/>.</param>
/// <param name="DynamicGuidance">Whether the model runs dynamic guidance by default (<see cref="VideoGenerationOptions.DynamicGuidance"/>).</param>
public sealed record VideoGenerationDefaults(int Width, int Height, int Frames, double FramesPerSecond, int Steps, float GuidanceScale, string Sampler,
    string? NegativePrompt, bool DynamicGuidance = false);
