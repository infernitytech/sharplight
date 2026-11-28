using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.ThreeD;

/// <summary>Creates <see cref="TriplaneMeshGeneratorClient"/>s for <see cref="ModelKinds.ThreeDGeneration"/> models with the triplane graphs (TripoSR).</summary>
internal sealed class TriplaneMeshGeneratorFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.ThreeDGeneration;

    public Type ClientType => typeof(IMeshGenerator);

    public bool CanCreate(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.VisionEncoder && c.Graphs.Contains(TriplaneGraphs.Triplane))
            && model.Description.Components.Any(c => c.Role == ModelComponentRoles.Decoder && c.Graphs.Contains(TriplaneGraphs.Density));

    public ITaskClient Create(TaskModel model) => new TriplaneMeshGeneratorClient(model);
}
