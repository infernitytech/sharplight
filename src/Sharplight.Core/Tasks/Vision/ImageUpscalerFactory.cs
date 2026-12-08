using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>Creates <see cref="ImageUpscalerClient"/>s for <see cref="ModelKinds.ImageUpscaling"/> models with an upscale graph.</summary>
internal sealed class ImageUpscalerFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.ImageUpscaling;

    public Type ClientType => typeof(IImageUpscaler);

    public bool CanCreate(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.VisionEncoder && c.Graphs.Contains(WellKnown.UpscaleGraph));

    public ITaskClient Create(TaskModel model) => new ImageUpscalerClient(model);

    /// <summary>
    /// The upscale graph of the default tile window (<see cref="ImageUpscalerClient.PreparedSide(TaskModel)"/>), which <see cref="ImageUpscalerClient.PrepareAsync"/>
    /// compiles and every image larger than one tile runs through (#2449). An image that fits one tile compiles its own, smaller graph beside it.
    /// </summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        int side = ImageUpscalerClient.PreparedSide(model);
        return new GraphFootprint(model).Hold(ModelComponentRoles.VisionEncoder, WellKnown.UpscaleGraph, ImageUpscalerClient.Dimensions(side, side)).Total;
    }
}
