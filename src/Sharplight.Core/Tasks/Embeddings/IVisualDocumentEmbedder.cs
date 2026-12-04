using Sharplight.Vision;

namespace Sharplight.Embeddings;

/// <summary>
/// Late interaction over page images (ColPali, ColQwen2, ColModernVBERT): documents are images (a rendered page, a screenshot), embedded as one L2-normalized
/// vector per row of the model's input (the image's rows and the few prompt tokens around them), and text queries are embedded and scored
/// against them by MaxSim (<see cref="LateInteraction.MaxSim"/>) like ColBERT's. Queries get the model's query prompt (prefix and augmentation
/// tokens); <see cref="IMultiVectorEmbedder.EmbedAsync"/> encodes text documents the same way, as these models have no prompt for text
/// documents (ColModernVBERT: without the augmentation tokens).
/// </summary>
/// <example>
/// <code>
/// services.AddMultiVectorEmbedder(o => { o.ModelPath = "colqwen2-v1.0-hf"; o.Devices = [slot]; });
/// var colqwen = (IVisualDocumentEmbedder)provider.GetRequiredService&lt;IMultiVectorEmbedder&gt;();
/// using var pages = await colqwen.EmbedImagesAsync([page1, page2]);
/// using var queries = await colqwen.EmbedAsync(["revenue in 2024"], new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query });
/// var query = queries.Embeddings[0];
/// float best = pages.Embeddings.Max(p => LateInteraction.MaxSim(query, p));
/// </code>
/// </example>
public interface IVisualDocumentEmbedder : IMultiVectorEmbedder
{
    /// <summary>Encodes page images; results are in input order.</summary>
    /// <param name="images">The images (any size; resized as the model's processor does).</param>
    /// <param name="cancellationToken">Cancels the request before it runs and between batches.</param>
    /// <returns>One multi-vector embedding per image, owning pooled buffers (dispose the result; image rows carry the image placeholder's token id) and the row counts.</returns>
    /// <exception cref="ArgumentException">An image takes more rows than one batch holds (<see cref="Tasks.TaskLoadOptions.MaxBatchTokens"/>).</exception>
    public Task<MultiVectorEmbeddingResult> EmbedImagesAsync(IReadOnlyList<RgbImage> images, CancellationToken cancellationToken = default);
}
