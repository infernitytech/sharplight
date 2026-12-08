using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>The model definition of a sigmoid-scored object detector with one detect graph (RT-DETR, RF-DETR).</summary>
internal static class ObjectDetectorDefinition
{
    /// <summary>Wraps <paramref name="graph"/> with the labels, image processor and image size of <paramref name="src"/>.</summary>
    public static ModelDefinition Create(ModelSource src, ComputeGraph graph)
    {
        var labels = src.Get(CanonicalKeys.ClassifierLabels, Array.Empty<string>());
        var processor = JsonNode.Parse(src.Get<string>(CanonicalKeys.ImageProcessor))!;
        var description = new ModelDescription
        {
            Kind = ModelKinds.ObjectDetection,
            Config = ComponentConfig.Of(("scoring", "sigmoid")).Concat(new Dictionary<string, JsonElement> { ["labels"] = ComponentConfig.Element(labels) }).ToDictionary(),
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = new Dictionary<string, JsonElement> { [ImageProcessor.ComponentKey] = ComponentConfig.Element(processor) },
                },
                new ModelComponent { Role = ModelComponentRoles.VisionEncoder, Graphs = [WellKnown.DetectGraph], Config = ComponentConfig.Of(("imageSize", src.Arch<int>("image_size"))) },
            ],
        };
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = new Dictionary<string, ComputeGraph> { [WellKnown.DetectGraph] = graph },
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }
}
