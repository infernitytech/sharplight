using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.ThreeD;

/// <summary>Creates <see cref="ShapeDiffusionMeshGeneratorClient"/>s for <see cref="ModelKinds.ThreeDGeneration"/> models with the shape diffusion graphs (Hunyuan3D).</summary>
internal sealed class ShapeDiffusionMeshGeneratorFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.ThreeDGeneration;

    public Type ClientType => typeof(IMeshGenerator);

    public bool CanCreate(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.Denoiser && c.Graphs.Contains(ShapeDiffusionGraphs.Denoise))
            && model.Description.Components.Any(c => c.Role == ModelComponentRoles.Vae && c.Graphs.Contains(ShapeDiffusionGraphs.Query));

    public ITaskClient Create(TaskModel model) => new ShapeDiffusionMeshGeneratorClient(model);
}
