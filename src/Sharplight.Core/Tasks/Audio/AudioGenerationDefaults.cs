namespace Sharplight.Audio;

/// <summary>
/// The values an audio generator uses for the options a request leaves unset (<see cref="AudioGenerationOptions"/>); get it with
/// <see cref="IAudioGenerator.Defaults"/>. What the model accepts is in <see cref="AudioGenerationCapabilities"/>.
/// </summary>
/// <param name="Steps">Default number of denoising steps.</param>
/// <param name="GuidanceScale">Default classifier-free guidance scale, or <see langword="null"/> when the model runs without guidance (a distilled model).</param>
public sealed record AudioGenerationDefaults(int Steps, float? GuidanceScale);
