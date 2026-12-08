using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>Creates <see cref="ImageSegmenterClient"/>s for <see cref="ModelKinds.ImageSegmentation"/> models with the segmentation graphs.</summary>
internal sealed class ImageSegmenterFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.ImageSegmentation;

    public Type ClientType => typeof(IPromptableSegmenter);

    public bool CanCreate(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.VisionEncoder && c.Graphs.Contains(WellKnown.SegmentEncodeGraph))
            && model.Description.Components.Any(c => c.Role == ModelComponentRoles.MaskDecoder && c.Graphs.Contains(WellKnown.SegmentDecodeGraph))
            && model.Description.Components.Any(c => c.Role == ModelComponentRoles.FeatureExtractor);

    public ITaskClient Create(TaskModel model) => new ImageSegmenterClient(model);

    /// <summary>The image encoder and the mask decoder at their fixed input sizes, both compiled when the client is created (#2449).</summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
        => new GraphFootprint(model)
            .Hold(ModelComponentRoles.VisionEncoder, WellKnown.SegmentEncodeGraph)
            .Hold(ModelComponentRoles.MaskDecoder, WellKnown.SegmentDecodeGraph)
            .Total;
}
