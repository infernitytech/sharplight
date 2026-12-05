using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// PaddlePaddle's PP-LCNet image classifiers (canonical architecture <c>pp_lcnet_cls</c>, #806: the text-line orientation classifiers
/// <c>PP-LCNet_x{1_0,0_25}_textline_ori</c> and the other <c>pp_lcnet</c> checkpoints): the PP-LCNet backbone (<see cref="PpLcNetV3Backbone"/> with an activated
/// stem and plain hard-swish), global average pooling, a 1 x 1 convolution to <c>class_expand</c> features with hard-swish and the linear head.
/// Builds <see cref="WellKnown.ImageEncodeGraph"/> over the processed image as single-pixel patches (<c>patches</c> [H · W, 3], so the input may be oblong) and
/// describes the model as <see cref="ModelKinds.ImageClassification"/>; a PP-OCR page model takes such a classifier as its
/// <see cref="PpOcrAdapter.OrientationRole"/> (<see cref="Vision.AuxiliaryRoles.TextLineOrientation"/>).
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>pp_lcnet_cls.*</c>): <c>backbone.layers</c> (<see cref="PpLcNetV3Backbone.Parse"/>), <c>height</c> / <c>width</c> (the graph's input),
/// <c>labels</c> (string array) and <c>image_processor</c> (JSON, <see cref="ImageProcessorConfig"/>). Weights: <c>cls.backbone.*</c>, <c>cls.last_conv.weight</c>
/// and <c>cls.head.{weight, bias}</c>; batch norms follow the convolutions as <c>{conv}.norm.scale</c> / <c>.shift</c> (<see cref="ConvNormalization"/>; folded at import before #1552), the importer folds Paddle's inference-time dropout scale
/// (1 − <c>hidden_dropout_prob</c>) into the head's weight. The input planes are in the checkpoint's channel order (the importer reverses the stem's input
/// channels where the model was trained on BGR).
/// </remarks>
internal sealed class PpLcNetClassifierAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "pp_lcnet_cls";

    /// <summary>Metadata key of the class names.</summary>
    public const string LabelsKey = Architecture + ".labels";

    /// <summary>Metadata key of the image processor (JSON).</summary>
    public const string ProcessorKey = Architecture + ".image_processor";

    /// <inheritdoc/>
    public string Name => "PaddlePaddle PP-LCNet image classifier";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var (height, width) = InputSize(src);
        var b = new GraphBuilder(WellKnown.ImageEncodeGraph, src.Weight);
        var patches = b.Input("patches", InputRole.Media, DataType.F32, new Shape((long)height * width, 3));
        var pixels = b.Reshape(b.Contiguous(b.Permute(b.Reshape(patches, height, width, 3), 2, 0, 1)), 1, 3, height, width);
        var (pooled, logits) = Classify(b, src, pixels);
        b.Output(WellKnown.PooledOutput, pooled);
        b.Output(WellKnown.LogitsOutput, logits);

        var processor = JsonNode.Parse(src.Get<string>(ProcessorKey))!;
        var description = new ModelDescription
        {
            Kind = ModelKinds.ImageClassification,
            Config = new Dictionary<string, JsonElement>
            {
                ["labels"] = ComponentConfig.Element(src.Get(LabelsKey, Array.Empty<string>())),
                ["scoring"] = ComponentConfig.Element("softmax"),
            },
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = new Dictionary<string, JsonElement> { [ImageProcessor.ComponentKey] = ComponentConfig.Element(processor) },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = [WellKnown.ImageEncodeGraph],
                    Config = new Dictionary<string, JsonElement> { ["patchSize"] = ComponentConfig.Element(1) },
                },
            ],
        };
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = new Dictionary<string, ComputeGraph> { [WellKnown.ImageEncodeGraph] = b.Build() },
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }

    /// <summary>Whether a source carries a PP-LCNet classifier (one itself, or a PP-OCR model merged with one).</summary>
    internal static bool HasClassifier(ModelSource source) => source.Has(Architecture + ".backbone.layers");

    /// <summary>The classifier's input size (height, width).</summary>
    internal static (int Height, int Width) InputSize(ModelSource src) => (src.Get(Architecture + ".height", 80), src.Get(Architecture + ".width", 160));

    /// <summary>The classifier over <paramref name="pixels"/> [1, 3, H, W]: the pooled features [1, class_expand] and the logits [1, classes].</summary>
    internal static (Value Pooled, Value Logits) Classify(GraphBuilder b, ModelSource src, Value pixels)
    {
        var blocks = PpLcNetV3Backbone.Build(b, pixels, "cls.backbone.", PpLcNetV3Backbone.Parse(src.Get<string>(Architecture + ".backbone.layers")), activatedStem: true);
        var pooled = b.Emit1("Reduce", [blocks[^1]], Attributes.From(("mode", "mean"), ("axes", new long[] { 2, 3 }), ("keepdims", true)));
        var features = b.Unary("HardSwish", PpLcNetV3Backbone.Conv(b, pooled, "cls.last_conv", (1, 1), 1));
        features = b.Reshape(features, 1, features.Shape[1].Fixed);
        return (features, b.Linear(features, "cls.head.weight", "cls.head.bias"));
    }
}
