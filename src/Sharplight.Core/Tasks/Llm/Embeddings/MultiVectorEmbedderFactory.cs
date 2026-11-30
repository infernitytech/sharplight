using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Llm.Embeddings;

/// <summary>
/// Creates <see cref="MultiVectorEmbedderClient"/>s for late-interaction models (<see cref="CanonicalKeys.LateInteractionQueryMarker"/> set) and
/// <see cref="VisualDocumentEmbedderClient"/>s for visual ones (<see cref="CanonicalKeys.LateInteractionImagePrompt"/> set): as
/// <see cref="IMultiVectorEmbedder"/>, <see cref="IVisualDocumentEmbedder"/> (visual models only) or, with <paramref name="clientType"/> <see cref="ITextReranker"/>, as a MaxSim reranker. Registered for
/// <see cref="ModelKinds.MultiVectorEmbedding"/> and for language models (<see cref="ModelKinds.TextGeneration"/>), the kind encoders import as.
/// </summary>
/// <param name="kind">The model kind served.</param>
/// <param name="clientType">The client interface created.</param>
internal sealed class MultiVectorEmbedderFactory(string kind, Type clientType) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => clientType;

    public bool CanCreate(TaskModel model) => VisualDocumentEmbedderClient.IsVisual(model.Definition)
        || clientType != typeof(IVisualDocumentEmbedder) && MultiVectorEmbedderClient.IsLateInteraction(model.Definition);

    public ITaskClient Create(TaskModel model) => VisualDocumentEmbedderClient.IsVisual(model.Definition) ? new VisualDocumentEmbedderClient(model) : new MultiVectorEmbedderClient(model);
}
