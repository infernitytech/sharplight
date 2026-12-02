namespace Sharplight.VideoGeneration;

/// <summary>
/// The values a video generator uses for the options a request leaves unset (<see cref="VideoGenerationOptions"/>) and what it accepts;
/// a front end that shows these options reads them with <see cref="IVideoGenerator.Defaults"/>.
/// </summary>
/// <param name="Width">Default width in pixels.</param>
/// <param name="Height">Default height in pixels.</param>
/// <param name="Frames">Default frame count.</param>
/// <param name="FramesPerSecond">Native playback rate.</param>
/// <param name="Steps">Default number of denoising steps.</param>
/// <param name="GuidanceScale">Default classifier-free guidance scale.</param>
/// <param name="Sampler">Default sampler (<see cref="ImageGeneration.Samplers"/> names).</param>
/// <param name="SizeMultiple">Width and height are multiples of this many pixels.</param>
/// <param name="FrameStep">Frame counts are 1 + k · this (the VAE's temporal compression).</param>
/// <param name="SupportsImage">Whether the model generates from a start image (<see cref="VideoGenerationRequest.Image"/>).</param>
/// <param name="NegativePrompt">The negative prompt used when a request gives none (the model's published default), or <see langword="null"/>.</param>
/// <param name="RequiresImage">Whether the model generates only from a start image (no text-to-video).</param>
/// <param name="SupportsLastImage">Whether the model takes a last frame (<see cref="VideoGenerationRequest.LastImage"/>).</param>
/// <param name="DynamicGuidance">Whether the model runs dynamic guidance by default (<see cref="VideoGenerationOptions.DynamicGuidance"/>).</param>
public sealed record VideoGenerationDefaults(int Width, int Height, int Frames, double FramesPerSecond, int Steps, float GuidanceScale, string Sampler,
    int SizeMultiple, int FrameStep, bool SupportsImage, string? NegativePrompt, bool RequiresImage = false, bool SupportsLastImage = false,
    bool DynamicGuidance = false)
{
    /// <summary>Creates the defaults without dynamic guidance (the 0.3 constructor).</summary>
    /// <param name="Width">Default width in pixels.</param>
    /// <param name="Height">Default height in pixels.</param>
    /// <param name="Frames">Default frame count.</param>
    /// <param name="FramesPerSecond">Native playback rate.</param>
    /// <param name="Steps">Default number of denoising steps.</param>
    /// <param name="GuidanceScale">Default classifier-free guidance scale.</param>
    /// <param name="Sampler">Default sampler (<see cref="ImageGeneration.Samplers"/> names).</param>
    /// <param name="SizeMultiple">Width and height are multiples of this many pixels.</param>
    /// <param name="FrameStep">Frame counts are 1 + k · this (the VAE's temporal compression).</param>
    /// <param name="SupportsImage">Whether the model generates from a start image.</param>
    /// <param name="NegativePrompt">The negative prompt used when a request gives none, or <see langword="null"/>.</param>
    /// <param name="RequiresImage">Whether the model generates only from a start image (no text-to-video).</param>
    /// <param name="SupportsLastImage">Whether the model takes a last frame.</param>
    public VideoGenerationDefaults(int Width, int Height, int Frames, double FramesPerSecond, int Steps, float GuidanceScale, string Sampler,
        int SizeMultiple, int FrameStep, bool SupportsImage, string? NegativePrompt, bool RequiresImage, bool SupportsLastImage)
        : this(Width, Height, Frames, FramesPerSecond, Steps, GuidanceScale, Sampler, SizeMultiple, FrameStep, SupportsImage, NegativePrompt,
            RequiresImage, SupportsLastImage, DynamicGuidance: false)
    {
    }

    /// <summary>Deconstructs the defaults without <see cref="DynamicGuidance"/> (the 0.3 shape).</summary>
    public void Deconstruct(out int Width, out int Height, out int Frames, out double FramesPerSecond, out int Steps, out float GuidanceScale,
        out string Sampler, out int SizeMultiple, out int FrameStep, out bool SupportsImage, out string? NegativePrompt, out bool RequiresImage,
        out bool SupportsLastImage)
    {
        Width = this.Width;
        Height = this.Height;
        Frames = this.Frames;
        FramesPerSecond = this.FramesPerSecond;
        Steps = this.Steps;
        GuidanceScale = this.GuidanceScale;
        Sampler = this.Sampler;
        SizeMultiple = this.SizeMultiple;
        FrameStep = this.FrameStep;
        SupportsImage = this.SupportsImage;
        NegativePrompt = this.NegativePrompt;
        RequiresImage = this.RequiresImage;
        SupportsLastImage = this.SupportsLastImage;
    }
}
