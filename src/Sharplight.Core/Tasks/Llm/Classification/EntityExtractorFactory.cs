using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Llm.Classification;

/// <summary>
/// Creates <see cref="EntityExtractorClient"/>s for models with a <see cref="WellKnown.ExtractEntitiesGraph"/>: registered for
/// <see cref="ModelKinds.EntityExtraction"/> and for language models (<see cref="ModelKinds.TextGeneration"/>), the kind encoders import as.
/// </summary>
/// <param name="kind">The model kind served.</param>
internal sealed class EntityExtractorFactory(string kind) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => typeof(IEntityExtractor);

    public bool CanCreate(TaskModel model) => model.Definition.Graphs.ContainsKey(WellKnown.ExtractEntitiesGraph);

    public ITaskClient Create(TaskModel model) => new EntityExtractorClient(model);
}
