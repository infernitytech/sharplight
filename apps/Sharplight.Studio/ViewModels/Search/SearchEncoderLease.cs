using Sharplight.Llm.Embeddings;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>A claim on the search model of the page (dense, sparse or late interaction) as an <see cref="ISearchEncoder"/>; dispose when the run is done.</summary>
internal sealed class SearchEncoderLease : IDisposable
{
    private readonly IDisposable _lease;

    private SearchEncoderLease(ISearchEncoder encoder, IDisposable lease)
    {
        Encoder = encoder;
        _lease = lease;
    }

    /// <summary>The encoder, valid until the lease is disposed.</summary>
    public ISearchEncoder Encoder { get; }

    /// <summary>What a model of <paramref name="kind"/> stores per passage.</summary>
    /// <param name="kind">The model's kind.</param>
    public static IndexVectors VectorsOf(string kind) => kind switch
    {
        Sharplight.Models.ModelKinds.SparseEmbedding => IndexVectors.Sparse,
        Sharplight.Models.ModelKinds.MultiVectorEmbedding => IndexVectors.MultiVector,
        _ => IndexVectors.Dense,
    };

    /// <summary>Leases the client of <paramref name="model"/> by its kind (<see cref="ModelKindCatalog.Embeddings"/>, sparse or multi-vector embedding), loading it when it sleeps.</summary>
    /// <param name="model">The model.</param>
    /// <param name="cancellationToken">Cancels waiting for the load.</param>
    public static async Task<SearchEncoderLease> AcquireAsync(ILoadedModel model, CancellationToken cancellationToken)
    {
        switch (VectorsOf(model.Kind))
        {
            case IndexVectors.Sparse:
            {
                var lease = await model.AcquireClientAsync<ISparseEmbedder>(cancellationToken).ConfigureAwait(false);
                return new SearchEncoderLease(new SparseSearchEncoder(lease.Client), lease);
            }

            case IndexVectors.MultiVector:
            {
                var lease = await model.AcquireClientAsync<IMultiVectorEmbedder>(cancellationToken).ConfigureAwait(false);
                return new SearchEncoderLease(new LateInteractionSearchEncoder(lease.Client), lease);
            }

            default:
            {
                var lease = await model.AcquireEmbedderAsync(cancellationToken).ConfigureAwait(false);
                return new SearchEncoderLease(DenseSearchEncoder.For(lease.Embedder), lease);
            }
        }
    }

    /// <inheritdoc/>
    public void Dispose() => _lease.Dispose();
}
