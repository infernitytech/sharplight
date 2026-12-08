namespace Sharplight.VideoGeneration;

/// <summary>What a <see cref="VideoReference"/> holds.</summary>
public enum VideoReferenceKind
{
    /// <summary>A picture.</summary>
    Image,

    /// <summary>A video, with or without a sound track.</summary>
    Video,

    /// <summary>An audio clip.</summary>
    Audio,
}
