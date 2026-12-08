namespace Sharplight.Architectures;

/// <summary>What a MiniMax H3 reference block holds.</summary>
internal enum MiniMaxH3ReferenceKind
{
    /// <summary>A picture: one latent frame.</summary>
    Image,

    /// <summary>A video, with or without its soundtrack.</summary>
    Video,

    /// <summary>An audio clip.</summary>
    Audio,
}
