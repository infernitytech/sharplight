using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Llm.Embeddings;

/// <summary>
/// Creates <see cref="SparseEmbedderClient"/>s for models with a <see cref="WellKnown.SparseEmbedGraph"/>: registered for
/// <see cref="ModelKinds.SparseEmbedding"/> and for language models (<see cref="ModelKinds.TextGeneration"/>), the kind encoders import as.
/// </summary>
/// <param name="kind">The model kind served.</param>
internal sealed class SparseEmbedderFactory(string kind) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => typeof(ISparseEmbedder);

    public bool CanCreate(TaskModel model) => model.Definition.Graphs.ContainsKey(WellKnown.SparseEmbedGraph);

    public ITaskClient Create(TaskModel model) => new SparseEmbedderClient(model);
}
