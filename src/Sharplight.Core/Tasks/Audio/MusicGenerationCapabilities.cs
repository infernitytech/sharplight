namespace Sharplight.Audio;

/// <summary>
/// What a music generator accepts beyond a prompt and a duration (<see cref="IMusicGenerator.Capabilities"/>); the default values of the options
/// are in <see cref="MusicGenerationDefaults"/>.
/// </summary>
public sealed record MusicGenerationCapabilities
{
    /// <summary>The model is conditioned on a reference melody too (<see cref="MusicGenerationRequest.Melody"/>; MusicGen melody); other models reject one.</summary>
    public bool SupportsMelody { get; init; }
}
