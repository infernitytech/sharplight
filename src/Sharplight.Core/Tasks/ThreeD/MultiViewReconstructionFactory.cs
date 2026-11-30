using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.ThreeD;

/// <summary>Creates <see cref="MultiViewReconstructionClient"/>s for <see cref="ModelKinds.ThreeDGeneration"/> models with the <see cref="ReconstructionGraphs.Reconstruct"/> graph (VGGT).</summary>
internal sealed class MultiViewReconstructionFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.ThreeDGeneration;

    public Type ClientType => typeof(ISceneReconstructor);

    public bool CanCreate(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.VisionEncoder && c.Graphs.Contains(ReconstructionGraphs.Reconstruct));

    public ITaskClient Create(TaskModel model) => new MultiViewReconstructionClient(model);
}
