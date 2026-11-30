namespace Sharplight.Studio.ViewModels.Search;

/// <summary>What an index stores per passage, which follows the kind of the model that made it.</summary>
internal enum IndexVectors
{
    /// <summary>One normalized embedding (text embedding models, kind <c>embeddings</c>); ranked by cosine similarity.</summary>
    Dense = 0,

    /// <summary>Weights over the vocabulary (SPLADE, kind <c>sparse-embedding</c>); ranked through an inverted index by dot product.</summary>
    Sparse = 1,

    /// <summary>One vector per token (ColBERT; ColPali also over page images; kind <c>multi-vector-embedding</c>); ranked by late interaction (MaxSim).</summary>
    MultiVector = 2,
}
