using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Llm.Classification;

/// <summary>
/// Creates <see cref="TextClassifierClient"/>s for bidirectional encoders with a sequence classification head: registered for
/// <see cref="ModelKinds.TextClassification"/>, <see cref="ModelKinds.ZeroShotClassification"/> and language models
/// (<see cref="ModelKinds.TextGeneration"/>, the kind encoders import as), once as <see cref="ITextClassifier"/> and once as
/// <see cref="IZeroShotTextClassifier"/> (only NLI heads, whose labels include "entailment").
/// </summary>
/// <param name="kind">The model kind served.</param>
/// <param name="clientType">The client interface produced.</param>
internal sealed class TextClassifierFactory(string kind, Type clientType) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => clientType;

    public bool CanCreate(TaskModel model)
        => clientType == typeof(IZeroShotTextClassifier) ? TextClassifierClient.IsNli(model.Definition) : TextClassifierClient.IsClassifier(model.Definition);

    public ITaskClient Create(TaskModel model)
        => new TextClassifierClient(model, clientType == typeof(IZeroShotTextClassifier) ? ModelKinds.ZeroShotClassification : ModelKinds.TextClassification);
}
