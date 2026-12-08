using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>Creates <see cref="SemanticSegmenterClient"/>s for <see cref="ModelKinds.SemanticSegmentation"/> models with the semantic segmentation graph.</summary>
internal sealed class SemanticSegmenterFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.SemanticSegmentation;

    public Type ClientType => typeof(ISemanticSegmenter);

    public bool CanCreate(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.VisionEncoder && c.Graphs.Contains(WellKnown.SemanticSegmentGraph))
            && model.Description.Components.Any(c => c.Role == ModelComponentRoles.FeatureExtractor);

    public ITaskClient Create(TaskModel model) => new SemanticSegmenterClient(model);

    /// <summary>
    /// The segmentation graph at its built input size, compiled when the client is created (#2449). Models that keep the aspect ratio compile a graph per
    /// resized size of other images on top (up to <see cref="SemanticSegmenterClient.VariantCacheSize"/>).
    /// </summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
        => new GraphFootprint(model).Hold(ModelComponentRoles.VisionEncoder, WellKnown.SemanticSegmentGraph).Total;
}
