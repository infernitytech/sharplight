using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// DiNAT image classifiers (canonical arch <c>dinat</c>, transformers' <c>DinatForImageClassification</c>, e.g. <c>shi-labs/dinat-mini-in1k-224</c>, #971): the
/// <see cref="DinatBackbone"/>, a layer norm over the last stage, global average pooling and a linear classifier. Builds <see cref="WellKnown.ImageEncodeGraph"/>
/// over the processed image as one row of <c>3 · size²</c> channel-major values and describes the model as <see cref="ModelKinds.ImageClassification"/>.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>dinat.*</c>): <c>image_size</c>, <c>embed_dim</c>, <c>depths</c>, <c>head_counts</c> (comma separated), <c>kernel_size</c>, <c>dilations</c>
/// (per stage, stages separated by <c>;</c>, layers by <c>,</c>), <c>layer_norm_eps</c>; the canonical keys <see cref="CanonicalKeys.ClassifierLabels"/> (optional) and
/// <see cref="CanonicalKeys.ImageProcessor"/>. Weights: the backbone's under <c>backbone.</c>, <c>head.norm.*</c>, <c>classifier.{weight, bias}</c>.
/// </remarks>
internal sealed class DinatClassifierAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "dinat";

    /// <inheritdoc/>
    public string Name => "DiNAT image classifier";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <summary>Per-stage dilations in the <c>dinat.dilations</c> form (<c>1,8,1;1,4,1,4</c>).</summary>
    public static int[][] ParseDilations(string value) => [.. value.Split(';').Select(stage => stage.Split(',').Select(int.Parse).ToArray())];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int size = src.Arch<int>("image_size");
        int[] depths = [.. src.Arch<string>("depths").Split(',').Select(int.Parse)];
        int[] heads = [.. src.Arch<string>("head_counts").Split(',').Select(int.Parse)];
        float eps = src.Arch("layer_norm_eps", 1e-5f);

        var b = new GraphBuilder(WellKnown.ImageEncodeGraph, src.Weight);
        var k = new ConstantCache(b);
        var input = b.Input("patches", InputRole.Media, DataType.F32, new Shape(1, 3L * size * size));
        var backbone = new DinatBackbone(b, k, "backbone.", src.Arch<int>("embed_dim"), depths, heads, src.Arch("kernel_size", 7),
            ParseDilations(src.Arch<string>("dilations")), eps);
        var stages = backbone.Build(b.Reshape(input, 1, 3, size, size));
        var (rows, h, w) = stages[^1];
        int last = (int)rows.Shape[1].Fixed;
        var normed = b.Emit1("LayerNorm", [rows, b.Weight("head.norm.weight"), b.Weight("head.norm.bias")], Attributes.From(("eps", eps)));
        var map = b.Reshape(b.Contiguous(b.Permute(normed, 1, 0)), 1, last, h, w);
        var pooled = b.Reshape(b.Emit1("Pool", [map], Attributes.From(("mode", "avg"), ("kernel", new long[] { h, w }), ("strides", new long[] { h, w }))), 1, last);
        b.Output(WellKnown.PooledOutput, pooled);
        b.Output(WellKnown.LogitsOutput, b.Linear(pooled, "classifier.weight", "classifier.bias"));

        var labels = src.Get(CanonicalKeys.ClassifierLabels, Array.Empty<string>());
        var processor = JsonNode.Parse(src.Get<string>(CanonicalKeys.ImageProcessor))!;
        var description = new ModelDescription
        {
            Kind = ModelKinds.ImageClassification,
            Config = new Dictionary<string, JsonElement>
            {
                ["labels"] = ComponentConfig.Element(labels),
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
                    Config = new Dictionary<string, JsonElement>
                    {
                        ["patchSize"] = ComponentConfig.Element(size),
                        ["imageSize"] = ComponentConfig.Element(size),
                    },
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
}
