using Sharplight.Vision;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>Encodes passages and questions for an index: the Search page's view of a dense, sparse or late-interaction model.</summary>
internal interface ISearchEncoder
{
    /// <summary>What the encodings hold.</summary>
    public IndexVectors Vectors { get; }

    /// <summary>Floats per vector (the embedding or token vector length); 0 for sparse vectors.</summary>
    public int Dimensions { get; }

    /// <summary>Encodes passages as documents, in input order.</summary>
    /// <param name="passages">The passages.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    public Task<IReadOnlyList<SearchVector>> EncodeDocumentsAsync(IReadOnlyList<string> passages, CancellationToken cancellationToken);

    /// <summary>The model encodes page images (<see cref="EncodeImageAsync"/>), so the image files of a folder are indexed too.</summary>
    public bool EncodesImages => false;

    /// <summary>Encodes a page image as a document.</summary>
    /// <param name="image">The image.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    /// <exception cref="InvalidDataException">The model cannot take this image (its size or proportions).</exception>
    /// <exception cref="NotSupportedException">The model takes no images (<see cref="EncodesImages"/>).</exception>
    public Task<SearchVector> EncodeImageAsync(ImageInput image, CancellationToken cancellationToken) => throw new NotSupportedException("The model takes no images.");

    /// <summary>Encodes a question.</summary>
    /// <param name="query">The question.</param>
    /// <param name="cancellationToken">Cancels the request.</param>
    public Task<SearchVector> EncodeQueryAsync(string query, CancellationToken cancellationToken);
}
