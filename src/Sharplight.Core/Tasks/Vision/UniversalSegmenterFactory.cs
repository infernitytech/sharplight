using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>
/// Creates <see cref="UniversalSegmenterClient"/>s for <see cref="ModelKinds.SemanticSegmentation"/> models that also have <see cref="WellKnown.SegmentQueriesGraph"/>
/// (Mask2Former). Registered after <see cref="SemanticSegmenterFactory"/>, so it serves those models' <see cref="ISemanticSegmenter"/> requests too.
/// </summary>
internal sealed class UniversalSegmenterFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.SemanticSegmentation;

    public Type ClientType => typeof(IUniversalSegmenter);

    public bool CanCreate(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.VisionEncoder
                && c.Graphs.Contains(WellKnown.SemanticSegmentGraph) && c.Graphs.Contains(WellKnown.SegmentQueriesGraph))
            && model.Description.Components.Any(c => c.Role == ModelComponentRoles.FeatureExtractor);

    public ITaskClient Create(TaskModel model) => new UniversalSegmenterClient(model);
}
