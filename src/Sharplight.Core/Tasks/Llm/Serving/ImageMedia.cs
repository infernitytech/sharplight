using Sharplight.Vision;

namespace Sharplight.Llm.Serving;

/// <summary>
/// An image (or a video slice) of an <see cref="ImagePrompts"/> prompt: the preprocessed pixels its vision encoder turns into rows, or the rows
/// <paramref name="firstRow"/> … of them where the prompt splits the image (a video slice cut by the audio chunks of Qwen2.5-Omni's audio in video).
/// </summary>
internal sealed class ImageMedia(ImagePrompts owner, PreprocessedImage image, int firstRow, int rows, UInt128 hash) : MediaContent(hash, rows)
{
    /// <summary>The prompt builder (and encoder) the image belongs to.</summary>
    public ImagePrompts Owner { get; } = owner;

    /// <summary>The preprocessed image.</summary>
    public PreprocessedImage Image { get; } = image;

    /// <summary>The first of the image's embedding rows this content holds (0 for a whole image).</summary>
    public int FirstRow { get; } = firstRow;

    /// <summary>Whether the content holds all of the image's rows.</summary>
    public bool Whole => FirstRow == 0 && Rows == Image.TokenCount;

    /// <inheritdoc/>
    public override IMediaEncoder Encoder => Owner;
}
