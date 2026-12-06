using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Bio;

/// <summary>
/// Creates <see cref="ProteinStructurePredictorClient"/>s for models with a <see cref="WellKnown.PredictStructureGraph"/>: registered for
/// <see cref="ModelKinds.ProteinStructure"/> and for language models (<see cref="ModelKinds.TextGeneration"/>), the kind encoders import as.
/// </summary>
/// <param name="kind">The model kind served.</param>
internal sealed class ProteinStructurePredictorFactory(string kind) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => typeof(IProteinStructurePredictor);

    public bool CanCreate(TaskModel model) => model.Definition.Graphs.ContainsKey(WellKnown.PredictStructureGraph);

    public ITaskClient Create(TaskModel model) => new ProteinStructurePredictorClient(model);
}
