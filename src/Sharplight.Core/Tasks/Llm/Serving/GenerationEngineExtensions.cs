namespace Sharplight.Llm.Serving;

/// <summary>Conveniences over every <see cref="IGenerationEngine"/>.</summary>
public static class GenerationEngineExtensions
{
    extension(IGenerationEngine engine)
    {
        /// <summary>Submits a request and streams its chunks (admission errors are thrown on the first MoveNext).</summary>
        /// <param name="request">The prompt tokens and generation settings.</param>
        /// <param name="cancellationToken">Cancels the request.</param>
        public async IAsyncEnumerable<GenerationChunk> GenerateStreamingAsync(GenerationRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            var handle = engine.Submit(request, cancellationToken);
            await foreach (var chunk in handle.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }
    }
}
