using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Llm.Classification;

/// <summary>
/// Creates <see cref="TokenClassifierClient"/>s for models with a <see cref="WellKnown.TokenClassifyGraph"/>: registered for
/// <see cref="ModelKinds.TokenClassification"/> and for language models (<see cref="ModelKinds.TextGeneration"/>), the kind encoders import as.
/// </summary>
/// <param name="kind">The model kind served.</param>
internal sealed class TokenClassifierFactory(string kind) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => typeof(ITokenClassifier);

    public bool CanCreate(TaskModel model) => model.Definition.Graphs.ContainsKey(WellKnown.TokenClassifyGraph);

    public ITaskClient Create(TaskModel model) => new TokenClassifierClient(model);
}
