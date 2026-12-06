using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Bio;

/// <summary>
/// Creates <see cref="BioSequenceModelClient"/>s for models with a <see cref="WellKnown.PredictMaskedGraph"/>: registered for
/// <see cref="ModelKinds.BioSequence"/> and for language models (<see cref="ModelKinds.TextGeneration"/>), the kind encoders import as.
/// </summary>
/// <param name="kind">The model kind served.</param>
internal sealed class BioSequenceModelFactory(string kind) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => typeof(IBioSequenceModel);

    public bool CanCreate(TaskModel model) => model.Definition.Graphs.ContainsKey(WellKnown.PredictMaskedGraph);

    public ITaskClient Create(TaskModel model) => new BioSequenceModelClient(model);
}
