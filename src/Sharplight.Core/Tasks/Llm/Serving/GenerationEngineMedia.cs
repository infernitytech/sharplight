namespace Sharplight.Llm.Serving;

/// <summary>
/// The image and audio prompt builders of a model served with media input (its vision / audio towers): the chat layer turns image, video and
/// audio parts into prompt rows with them, and the engine encodes those rows. Owned by the <see cref="IGenerationEngine"/> that holds it.
/// </summary>
public sealed class GenerationEngineMedia : IDisposable
{
    internal GenerationEngineMedia(ImagePrompts? images, AudioPrompts? audio)
    {
        Images = images;
        Audio = audio;
    }

    /// <summary>Image prompts (vision tower), or null.</summary>
    internal ImagePrompts? Images { get; }

    /// <summary>Audio prompts (audio tower), or null.</summary>
    internal AudioPrompts? Audio { get; }

    /// <summary>Whether image parts are served.</summary>
    public bool TakesImages => Images is not null;

    /// <summary>Whether audio parts are served.</summary>
    public bool TakesAudio => Audio is not null;

    /// <summary>Device memory of the towers.</summary>
    public long DeviceMemoryBytes => (Images?.DeviceMemoryBytes ?? 0) + (Audio?.DeviceMemoryBytes ?? 0);

    /// <summary>Releases the towers.</summary>
    public void Dispose()
    {
        Images?.Dispose();
        Audio?.Dispose();
    }
}
