namespace Sharplight.Vision;

/// <summary>
/// Architecture-specific prompt assembly for models with media input. Located by canonical architecture id through
/// the <see cref="Models.ArchitectureCatalog"/> (registered with <c>services.AddMultimodalArchitecture&lt;T&gt;()</c>), so it works for models loaded from saved packages (where no adapter runs).
/// </summary>
internal interface IMultimodalArchitecture
{
    /// <summary>Canonical architecture ids handled.</summary>
    public IReadOnlyList<string> Architectures { get; }

    /// <summary>
    /// Expands the image placeholders of an already tokenized prompt: <paramref name="tokens"/> holds one placeholder token
    /// per image (in order, as produced by the chat template); each becomes one row per output embedding of that image,
    /// with the positions the architecture defines. The first token gets rope position <paramref name="startPosition"/>.
    /// </summary>
    /// <param name="context">The loaded model and its special tokens.</param>
    /// <param name="tokens">Tokenized prompt with one placeholder token per image.</param>
    /// <param name="images">The images in order of their placeholders.</param>
    /// <param name="startPosition">Rope position of the first token.</param>
    /// <exception cref="ArgumentException">The number of placeholders differs from the number of images.</exception>
    public MultimodalPrompt Assemble(MultimodalContext context, ReadOnlySpan<int> tokens, IReadOnlyList<PreprocessedImage> images, int startPosition);

    /// <summary>
    /// Expands the image and video placeholders of a tokenized prompt (<see cref="VisionParameters.VideoToken"/> once per video). The result's
    /// <see cref="MultimodalPrompt.ImageIndex"/> counts <paramref name="images"/> first, then every video's slices in order (video 0's slices, video 1's, ...).
    /// The rows of a video's audio track (<see cref="PreprocessedVideo.AudioRows"/>) carry the <see cref="VisionParameters.VideoAudioRowToken"/> and no image index;
    /// the caller fills them with the track's embedding rows in order. Architectures without video support take no videos (the default).
    /// </summary>
    /// <param name="context">The loaded model and its special tokens.</param>
    /// <param name="tokens">Tokenized prompt with one placeholder token per image and per video.</param>
    /// <param name="images">The images in order of their placeholders.</param>
    /// <param name="videos">The videos in order of their placeholders.</param>
    /// <param name="startPosition">Rope position of the first token.</param>
    /// <exception cref="ArgumentException">The number of placeholders differs from the number of images or videos.</exception>
    /// <exception cref="NotSupportedException">Videos were given and the architecture takes none.</exception>
    public MultimodalPrompt Assemble(MultimodalContext context, ReadOnlySpan<int> tokens, IReadOnlyList<PreprocessedImage> images,
        IReadOnlyList<PreprocessedVideo> videos, int startPosition)
    {
        ArgumentNullException.ThrowIfNull(videos);
        return videos.Count == 0 ? Assemble(context, tokens, images, startPosition)
            : throw new NotSupportedException("This architecture takes no video input.");
    }
}
