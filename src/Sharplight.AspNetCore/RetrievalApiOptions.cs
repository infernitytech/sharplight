using Sharplight.Llm.Embeddings;

namespace Sharplight.AspNetCore;

/// <summary>Default models and limits of the embedding and rerank endpoints (the models a host serves, by the name clients pass as <c>model</c>).
/// The models are registered with <c>AddSharplightTextEmbedder</c> and its siblings and <c>AddSharplightTextReranker</c>; their <c>configure</c> callbacks and an instance registered in the container set the limits and defaults.
/// </summary>
public sealed class RetrievalApiOptions
{
    /// <summary>Embedding models by name.</summary>
    internal Dictionary<string, ITextEmbedder> Embedders { get; } = new(StringComparer.Ordinal);
    /// <summary>Sparse (SPLADE) embedding models by name, served on <c>/v1/embeddings</c> with <c>{indices, values}</c> embeddings.</summary>
    internal Dictionary<string, ISparseEmbedder> SparseEmbedders { get; } = new(StringComparer.Ordinal);
    /// <summary>Multi-vector (ColBERT) embedding models by name, served on <c>/v1/embeddings</c> and <c>/v1/multi-vector</c> with one vector per token (visual models also take page images).</summary>
    internal Dictionary<string, IMultiVectorEmbedder> MultiVectorEmbedders { get; } = new(StringComparer.Ordinal);
    /// <summary>Reranking models by name.</summary>
    internal Dictionary<string, ITextReranker> Rerankers { get; } = new(StringComparer.Ordinal);
    /// <summary>Embedder (dense, sparse or multi-vector) used when a request names none (default: the first registered).</summary>
    public string? DefaultEmbedder { get; set; }
    /// <summary>Reranker used when a request names none (default: the first registered).</summary>
    public string? DefaultReranker { get; set; }
    /// <summary>
    /// Cut over-long inputs to the model's limit when the request does not say (<c>truncate</c>). Default false: like OpenAI's API,
    /// an over-long input is a 400 error. Rerankers always truncate (the document is shortened), as Cohere's API does, and so do multi-vector
    /// embedders by default (ColBERT documents are short, 180 tokens for colbertv2.0, and cutting them is what ColBERT indexers do).
    /// </summary>
    public bool TruncateByDefault { get; set; }
    /// <summary>Most inputs (texts or documents) in one request.</summary>
    public int MaxInputs { get; set; } = 2048;
    /// <summary>Most page images in one request (visual multi-vector models).</summary>
    public int MaxImageInputs { get; set; } = 256;
    /// <summary>Most pixels (width times height) of one page image, checked before it is decoded; also what is held decoded at a time (a larger group is embedded in parts).</summary>
    public long MaxImagePixels { get; set; } = 64L * 1024 * 1024;
    /// <summary>Largest accepted request body.</summary>
    public long MaxRequestBodyBytes { get; set; } = 32 * 1024 * 1024;
}
