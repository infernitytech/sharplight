namespace Sharplight;

/// <summary>
/// What <c>services.AddSharplight(options =&gt; ...)</c> registers besides the core (storage layout, importers, architectures, the CPU
/// provider and the task layer, which it always adds). Every switch defaults to on; turn one off to leave that package's services out of
/// the container (its assembly still ships with the Sharplight package). The CUDA provider is a package of its own: reference
/// Sharplight.Cuda and call <c>services.AddCudaProvider()</c>.
/// </summary>
public sealed class SharplightOptions
{
    /// <summary>Registers the Metal provider (<c>services.AddMetalProvider()</c>; unavailable outside macOS). Default true.</summary>
    public bool Metal { get; set; } = true;

    /// <summary>Registers the Vulkan provider (<c>services.AddVulkanProvider()</c>). Default true.</summary>
    public bool Vulkan { get; set; } = true;

    /// <summary>
    /// Registers the native audio codecs and devices (<c>services.AddSharplightAudio()</c>: FLAC, MP3, Ogg, playback and capture). Off
    /// leaves the WAV-only codecs of the task layer. Default true.
    /// </summary>
    public bool Audio { get; set; } = true;

    /// <summary>
    /// Registers the bundled FFmpeg video encoders and decoder (<c>services.AddSharplightVideo()</c>). Off leaves the managed APNG and GIF
    /// encoders of the task layer. Default true.
    /// </summary>
    public bool Video { get; set; } = true;

    /// <summary>Registers the video-enhancement architectures (<c>services.AddVideoEnhancementArchitectures()</c>: SeedVR2). Default true.</summary>
    public bool VideoEnhancement { get; set; } = true;
}
