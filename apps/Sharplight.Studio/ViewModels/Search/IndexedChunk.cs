using Sharplight.Llm.Embeddings;
using Sharplight.Studio.Services.Imaging;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>
/// A passage of an indexed document, an image file as a whole (<see cref="IsImage"/>: the text is its file name) or a rendered page of a PDF
/// (<see cref="IsPageImage"/>: the text is the page's text, or the file name when it has none), with its encoding: a dense embedding (normalized to length 1, so a dot product is the cosine
/// similarity), or for the indexes of sparse and late-interaction models its <see cref="Sparse"/> weights or <see cref="Tokens"/> vectors.
/// </summary>
/// <param name="File">The document's path.</param>
/// <param name="Start">Where the passage starts in the section's text.</param>
/// <param name="Text">The passage.</param>
/// <param name="Vector">Its embedding (empty in sparse and late-interaction indexes).</param>
/// <param name="Page">The page, slide or sheet number (1-based), or 0.</param>
/// <param name="Line">The line of the file the passage starts at (1-based), or 0.</param>
/// <param name="Heading">The heading it stands under, or empty.</param>
internal sealed record IndexedChunk(string File, int Start, string Text, float[] Vector, int Page = 0, int Line = 0, string Heading = "")
{
    /// <summary>The passage is an image indexed by a visual model: an image file, or a rendered page of a PDF (<see cref="IsPageImage"/>).</summary>
    public bool IsImage => IsPageImage || ImageFiles.IsImage(File);

    /// <summary>The passage is page <see cref="Page"/> of the document rendered as an image (PDFs for visual models; <c>.slsx</c> version 3).</summary>
    public bool IsPageImage { get; init; }

    /// <summary>The passage's vocabulary weights (<see cref="IndexVectors.Sparse"/>), or null.</summary>
    public SparseVector? Sparse { get; init; }

    /// <summary>The passage's token vectors as 16-bit floats, row-major (<see cref="IndexVectors.MultiVector"/>), or null.</summary>
    public Half[]? Tokens { get; init; }
}
