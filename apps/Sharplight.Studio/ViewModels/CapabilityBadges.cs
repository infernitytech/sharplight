using Sharplight.Studio.Models;

namespace Sharplight.Studio.ViewModels;

/// <summary>Which capability badges to show for a model.</summary>
internal sealed record CapabilityBadges(ModelCapabilities Capabilities)
{
    /// <summary>Vision badge.</summary>
    public bool Vision => Capabilities.HasFlag(ModelCapabilities.Vision);

    /// <summary>Reasoning badge.</summary>
    public bool Reasoning => Capabilities.HasFlag(ModelCapabilities.Reasoning);

    /// <summary>Tools badge.</summary>
    public bool Tools => Capabilities.HasFlag(ModelCapabilities.Tools);

    /// <summary>Embedding badge.</summary>
    public bool Embedding => Capabilities.HasFlag(ModelCapabilities.Embedding);

    /// <summary>Audio badge: the model listens to recordings (a chat audio tower).</summary>
    public bool Audio => Capabilities.HasFlag(ModelCapabilities.AudioInput);

    /// <summary>Video badge: the model takes video files (the engine samples them into frames).</summary>
    public bool Video => Capabilities.HasFlag(ModelCapabilities.VideoInput);

    /// <summary>"Text only" badge: a chat model without a vision or audio tower the engine runs.</summary>
    public bool TextOnly => Capabilities.HasFlag(ModelCapabilities.Chat) && !Vision && !Audio && !Video;

    /// <summary>Nothing is known (e.g. a GGUF file before it was loaded or converted).</summary>
    public bool Unknown => Capabilities == ModelCapabilities.None;

    /// <summary>Multi-token-prediction (draft head) badge.</summary>
    public bool DraftHead => Capabilities.HasFlag(ModelCapabilities.DraftHead);
}
