using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// OpenVLA-style vision-language-action models (canonical architecture <c>openvla</c>, kind <see cref="ModelKinds.RobotAction"/>): a Prismatic VLM
/// whose language model emits the action as tokens, one per action dimension, each the index of one of <c>action.bins</c> uniform bins over [-1, 1]
/// counted down from the end of the unpadded vocabulary (<c>action.vocab_size</c>); the normalized action is mapped back to the robot's range with
/// the per-dataset 1st / 99th percentiles (<c>action.statistics</c>). The language model's graphs come from <see cref="DecoderAdapter"/> (with its
/// embedding-row multimodal graph), the vision backbone and projector from <see cref="PrismaticVisionGraph"/>. <c>Sharplight.Robotics</c>'s token
/// action predictor runs them: the image rows follow the prompt's start token, greedy decoding emits the action tokens.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>openvla.*</c>): <c>vision.count</c>; per tower <c>vision.{i}.</c> <c>attention.head_size</c> (the width and the layers run
/// come from the weights: <c>vision.{i}.patch_embed.weight</c>, <c>vision.{i}.layers.{n}.</c>),
/// <c>mlp.activation</c>, <c>norm_eps</c>, <c>patch_size</c>, <c>image_size</c>, <c>register_count</c>, <c>image_processor</c> (an
/// <see cref="ImageProcessorConfig"/> as JSON); <c>action.bins</c>, <c>action.vocab_size</c>, <c>action.statistics</c> (JSON
/// <c>{dataset: {low, high, mask}}</c>), <c>prompt.template</c> (with <c>{instruction}</c>), <c>prompt.suffix_token</c> (appended to the prompt's
/// tokens unless it ends with it; -1 for none). The language model's hyper-parameters are the canonical decoder's (<c>decoder.*</c>).
/// </remarks>
internal sealed class OpenVlaAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "openvla";

    /// <summary>Feature-extractor configuration key: the image processors of the towers, in order (JSON array).</summary>
    public const string ImageProcessorsKey = "imageProcessors";

    /// <summary>Vision-encoder configuration key: the patch sizes of the towers, in order (JSON array).</summary>
    public const string PatchSizesKey = "patchSizes";

    /// <summary>Vision-encoder configuration key: the number of embedding rows per image.</summary>
    public const string ImageRowsKey = "imageRows";

    /// <summary>Decoder configuration key: the number of action bins.</summary>
    public const string ActionBinsKey = "actionBins";

    /// <summary>Decoder configuration key: the size of the unpadded vocabulary; action bin b is token <c>vocab - 1 - b</c>.</summary>
    public const string ActionVocabKey = "actionVocabSize";

    /// <summary>Decoder configuration key: the per-dataset action statistics (JSON <c>{dataset: {low, high, mask}}</c>).</summary>
    public const string ActionStatisticsKey = "actionStatistics";

    /// <summary>Decoder configuration key: the prompt template with an <c>{instruction}</c> placeholder.</summary>
    public const string PromptTemplateKey = "promptTemplate";

    /// <summary>Decoder configuration key: the token appended to the prompt unless it ends with it (-1 for none).</summary>
    public const string PromptSuffixKey = "promptSuffixToken";

    /// <inheritdoc/>
    public string Name => "OpenVLA vision-language-action model";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var metadata = new Dictionary<string, object>(src.Metadata, StringComparer.Ordinal) { ["decoder.embedding_input"] = true };
        var decoderSource = new ModelSource
        {
            Format = src.Format,
            Architecture = "decoder",
            Metadata = metadata,
            Weights = src.Weights,
            Attachments = src.Attachments,
            Path = src.Path,
        };
        var text = new DecoderAdapter().Build(new ModelSourceSet { Primary = decoderSource }, options);
        int count = src.Arch<int>("vision.count");
        var towers = new ImageTowerOptions[count];
        var processors = new JsonArray();
        var patchSizes = new JsonArray();
        for (int i = 0; i < count; i++)
        {
            string v = $"vision.{i}.";
            string prefix = PrismaticVisionGraph.TowerPrefix(i);
            var patchEmbed = src.Weight(prefix + "patch_embed.weight") ?? throw new InvalidDataException($"openvla: the weight '{prefix}patch_embed.weight' is missing.");
            int hidden = (int)patchEmbed.Shape[0].Fixed;
            int layers = 0;
            while (src.Weight($"{prefix}layers.{layers}.input_norm.weight") is not null)
            {
                layers++;
            }

            var tower = new TowerOptions(layers, hidden, hidden / src.Arch<int>(v + "attention.head_size"), src.Arch(v + "norm_eps", 1e-6f),
                src.Arch(v + "mlp.activation", "gelu"), prefix);
            int patch = src.Arch<int>(v + "patch_size");
            towers[i] = new ImageTowerOptions(tower, patch, src.Arch<int>(v + "image_size"), src.Arch(v + "register_count", 0), "cls");
            processors.Add(JsonNode.Parse(src.Arch<string>(v + "image_processor")));
            patchSizes.Add((JsonNode)JsonValue.Create(patch));
        }

        var graphs = new Dictionary<string, ComputeGraph>(text.Graphs, StringComparer.Ordinal)
        {
            [PrismaticVisionGraph.GraphName] = PrismaticVisionGraph.Build(src.Weight, towers),
        };
        int grid = towers[0].ImageSize / towers[0].Patch;
        string[] visionPrefixes = ["vision.", PrismaticVisionGraph.ProjectorPrefix];
        var decoderPrefixes = text.Weights.Keys
            .Where(k => !visionPrefixes.Any(p => k.StartsWith(p, StringComparison.Ordinal)))
            .Select(k => k.IndexOf('.', StringComparison.Ordinal) is var dot and > 0 ? k[..(dot + 1)] : k)
            .Distinct()
            .Order(StringComparer.Ordinal)
            .ToList();
        var decoderConfig = new Dictionary<string, System.Text.Json.JsonElement>(ComponentConfig.Of(
            (ActionBinsKey, src.Arch<int>("action.bins")),
            (ActionVocabKey, src.Arch<int>("action.vocab_size")),
            (PromptTemplateKey, src.Arch<string>("prompt.template")),
            (PromptSuffixKey, src.Arch("prompt.suffix_token", -1))), StringComparer.Ordinal)
        {
            [ActionStatisticsKey] = ComponentConfig.Element(JsonNode.Parse(src.Arch("action.statistics", "{}"))),
        };
        var description = new ModelDescription
        {
            Kind = ModelKinds.RobotAction,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = new Dictionary<string, System.Text.Json.JsonElement> { [ImageProcessorsKey] = ComponentConfig.Element(processors) },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = [PrismaticVisionGraph.GraphName],
                    WeightPrefixes = visionPrefixes,
                    Config = new Dictionary<string, System.Text.Json.JsonElement>
                    {
                        [PatchSizesKey] = ComponentConfig.Element(patchSizes),
                        [ImageRowsKey] = ComponentConfig.Element(grid * grid),
                    },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Decoder,
                    Graphs = [.. text.Graphs.Keys.Order(StringComparer.Ordinal)],
                    WeightPrefixes = decoderPrefixes,
                    Config = decoderConfig,
                },
                new ModelComponent { Role = ModelComponentRoles.Tokenizer, MetadataPrefix = null },
            ],
        };
        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = text.Name,
            Weights = text.Weights,
            Graphs = graphs,
            States = text.States,
            Properties = text.Properties,
            SourceMetadata = text.SourceMetadata,
            Description = description,
            Attachments = src.Attachments,
            OwnedResources = text.OwnedResources,
        };
    }
}
