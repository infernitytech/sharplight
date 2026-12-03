namespace Sharplight.Audio;

/// <summary>
/// What an audio generator accepts beyond a prompt and a duration (<see cref="IAudioGenerator.Capabilities"/>); the default values of the options
/// are in <see cref="AudioGenerationDefaults"/>.
/// </summary>
public sealed record AudioGenerationCapabilities
{
    /// <summary>The model sings lyrics (<see cref="AudioGenerationRequest.Lyrics"/> and <see cref="AudioGenerationRequest.Language"/>); other models ignore them.</summary>
    public bool SupportsLyrics { get; init; }

    /// <summary>The model takes a negative prompt (<see cref="AudioGenerationRequest.NegativePrompt"/>); other models ignore it.</summary>
    public bool SupportsNegativePrompt { get; init; }

    /// <summary>The model's sampler shifts its timestep schedule (<see cref="AudioGenerationOptions.Shift"/>); other models ignore the shift.</summary>
    public bool SupportsShift { get; init; }
}
