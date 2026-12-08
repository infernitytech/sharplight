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

    /// <summary>Decoder configuration key (OpenVLA-OFT): the action head, <see cref="L1RegressionHead"/>; absent for token actions.</summary>
    public const string ActionHeadKey = "actionHead";

    /// <summary>The <see cref="ActionHeadKey"/> of OpenVLA-OFT's L1-regression MLP head (<see cref="OpenVlaOftGraph"/>).</summary>
    public const string L1RegressionHead = "l1_regression";

    /// <summary>Decoder configuration key (OpenVLA-OFT): the action chunk length.</summary>
    public const string HorizonKey = "horizon";

    /// <summary>Decoder configuration key (OpenVLA-OFT): the values per action.</summary>
    public const string ActionDimKey = "actionDim";

    /// <summary>Decoder configuration key (OpenVLA-OFT): the robot state's width (0 without a proprio projector).</summary>
    public const string StateDimKey = "stateDim";

    /// <summary>Decoder configuration key (OpenVLA-OFT): the start and stop tokens (JSON array).</summary>
    public const string SequenceTokensKey = "sequenceTokens";

    /// <summary>Feature-extractor configuration key: the number of camera images the model takes.</summary>
    public const string ImageCountKey = "imageCount";

    /// <summary>
    /// Feature-extractor configuration key: the 8-bit RGB fill (JSON array) with which the image is padded to a square before the towers'
    /// preprocessing (Prismatic's letterbox resize strategy, openvla-v01); absent for none.
    /// </summary>
    public const string LetterboxFillKey = "letterboxFill";

    /// <summary>
    /// Feature-extractor configuration key (Prismatic VLA runs with an image sequence, #1911): the camera names of the images in the order the model
    /// takes them (JSON array; absent: one third-person image).
    /// </summary>
    public const string CamerasKey = "cameras";

    /// <summary>Decoder configuration key (#1911): whether the prompt's text may name special tokens (Qwen's <c>&lt;|im_start|&gt;</c>); absent: false.</summary>
    public const string PromptSpecialTokensKey = "promptSpecialTokens";

    /// <summary>Decoder configuration key (#1911): whether the instruction is lower-cased before it goes into the prompt (openvla-mini's predict_action).</summary>
    public const string PromptLowercaseKey = "promptLowercase";

    /// <summary>
    /// Decoder configuration key (MiniVLA's VQ action tokenizers, #1911): the residual-VQ action decoder, JSON <c>{groups, codebookSize, horizon,
    /// actionDim, scale}</c>: one generated token per group is code <c>clamp(vocab - 1 - t, 0, codebookSize - 1)</c>; the sum of the groups' code vectors
    /// (<c>action_vq.codebooks</c>) goes through the ReLU MLP <c>action_vq.decoder.{0,1,2}</c> to <c>horizon × actionDim</c> normalized actions (times
    /// <c>scale</c>). Absent for per-dimension bins.
    /// </summary>
    public const string ActionVqKey = "actionVq";

    /// <summary>Feature-extractor configuration key (OpenVLA-OFT): the area of the center crop (0 or absent: none).</summary>
    public const string CropScaleKey = "cropScale";

    /// <summary>
    /// Vision-encoder config (OpenVLA-OFT with FiLM, #1912): true when the towers are modulated by the prompt's mean token embedding
    /// (<see cref="PrismaticVisionGraph.FilmTokensInput"/>).
    /// </summary>
    public const string FilmKey = "film";

    /// <inheritdoc/>
    public string Name => "OpenVLA vision-language-action model";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        if (src.Arch("action.head", "tokens") == L1RegressionHead)
        {
            return BuildParallel(src);
        }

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
        var (towers, processors, patchSizes) = Towers(src);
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
            (PromptSuffixKey, src.Arch("prompt.suffix_token", -1)),
            (PromptSpecialTokensKey, src.Arch("prompt.special_tokens", false)),
            (PromptLowercaseKey, src.Arch("prompt.lowercase", false))), StringComparer.Ordinal)
        {
            [ActionStatisticsKey] = ComponentConfig.Element(JsonNode.Parse(src.Arch("action.statistics", "{}"))),
        };
        if (src.Arch("action.vq.groups", 0) is > 0 and var groups)
        {
            decoderConfig[ActionVqKey] = ComponentConfig.Element(new JsonObject
            {
                ["groups"] = groups,
                ["codebookSize"] = src.Arch<int>("action.vq.codebook_size"),
                ["horizon"] = src.Arch<int>("action.vq.horizon"),
                ["actionDim"] = src.Arch<int>("action.vq.action_dim"),
                ["scale"] = src.Arch("action.vq.scale", 1f),
            });
        }

        var description = new ModelDescription
        {
            Kind = ModelKinds.RobotAction,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = ImageSequenceConfig(src, FeatureExtractorConfig(src, processors)),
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

    // The towers' preprocessing and, for letterboxing models, the square pad's fill.
    private static Dictionary<string, System.Text.Json.JsonElement> FeatureExtractorConfig(ModelSource src, JsonArray processors)
    {
        var config = new Dictionary<string, System.Text.Json.JsonElement>(StringComparer.Ordinal) { [ImageProcessorsKey] = ComponentConfig.Element(processors) };
        if (src.Arch("image.letterbox_fill", "") is { Length: > 0 } fill)
        {
            config[LetterboxFillKey] = ComponentConfig.Element(JsonNode.Parse(fill));
        }

        return config;
    }

    // Prismatic VLA runs with an image sequence (#1911): the image count and the cameras' names.
    private static Dictionary<string, System.Text.Json.JsonElement> ImageSequenceConfig(ModelSource src, Dictionary<string, System.Text.Json.JsonElement> config)
    {
        if (src.Arch("images", 1) is > 1 and var images)
        {
            config[ImageCountKey] = ComponentConfig.Element(images);
        }

        if (src.Arch("image.cameras", "") is { Length: > 0 } cameras)
        {
            config[CamerasKey] = ComponentConfig.Element(JsonNode.Parse(cameras));
        }

        return config;
    }

    // The vision towers (PrismaticVisionGraph), their preprocessing and patch sizes.
    private static (ImageTowerOptions[] Towers, JsonArray Processors, JsonArray PatchSizes) Towers(ModelSource src)
    {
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

        return (towers, processors, patchSizes);
    }

    // OpenVLA-OFT: the vision graph and the parallel-decoding action graph over the decoder's canonical weights (no decoder graphs: the language model
    // only runs inside OpenVlaOftGraph).
    private static ModelDefinition BuildParallel(ModelSource src)
    {
        var (towers, processors, patchSizes) = Towers(src);
        int grid = towers[0].ImageSize / towers[0].Patch;
        int imageCount = src.Arch("images", 1);
        var p = OpenVlaOftGraph.ParametersOf(src, src.Arch<int>("action.horizon"));
        string[] visionPrefixes = ["vision.", PrismaticVisionGraph.ProjectorPrefix];
        var decoderPrefixes = src.Weights.Keys
            .Where(k => !visionPrefixes.Any(v => k.StartsWith(v, StringComparison.Ordinal)))
            .Select(k => k.IndexOf('.', StringComparison.Ordinal) is var dot and > 0 ? k[..(dot + 1)] : k)
            .Distinct()
            .Order(StringComparer.Ordinal)
            .ToList();
        int imageRows = imageCount * grid * grid;
        int context = src.Get("decoder.context_length", 2048);
        bool film = PrismaticVisionGraph.HasFilm(src.Weight);
        var visionConfig = new Dictionary<string, System.Text.Json.JsonElement>(StringComparer.Ordinal)
        {
            [PatchSizesKey] = ComponentConfig.Element(patchSizes),
            [ImageRowsKey] = ComponentConfig.Element(grid * grid),
        };
        if (film)
        {
            visionConfig[FilmKey] = ComponentConfig.Element(true);
        }

        var description = new ModelDescription
        {
            Kind = ModelKinds.RobotAction,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = new Dictionary<string, System.Text.Json.JsonElement>(FeatureExtractorConfig(src, processors), StringComparer.Ordinal)
                    {
                        [ImageCountKey] = ComponentConfig.Element(imageCount),
                        [CropScaleKey] = ComponentConfig.Element(JsonValue.Create(src.Arch("image.crop_scale", 0f))),
                    },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = [PrismaticVisionGraph.GraphName],
                    // FiLM averages the language model's token embeddings (shared with the decoder).
                    WeightPrefixes = film ? [.. visionPrefixes, "token_embedding."] : visionPrefixes,
                    Config = visionConfig,
                    SymbolBounds = film ? new Dictionary<string, long>(StringComparer.Ordinal) { [PrismaticVisionGraph.FilmTokenSymbol] = context } : new Dictionary<string, long>(),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Decoder,
                    Graphs = [OpenVlaOftGraph.GraphName],
                    WeightPrefixes = decoderPrefixes,
                    Config = new Dictionary<string, System.Text.Json.JsonElement>(StringComparer.Ordinal)
                    {
                        [ActionHeadKey] = ComponentConfig.Element(L1RegressionHead),
                        [HorizonKey] = ComponentConfig.Element(p.Horizon),
                        [ActionDimKey] = ComponentConfig.Element(p.ActionDim),
                        [StateDimKey] = ComponentConfig.Element(p.ProprioWidth),
                        [SequenceTokensKey] = ComponentConfig.Element(new JsonArray(src.Arch("prompt.start_token", 1), src.Arch("prompt.stop_token", 2))),
                        [PromptTemplateKey] = ComponentConfig.Element(src.Arch<string>("prompt.template")),
                        [PromptSuffixKey] = ComponentConfig.Element(src.Arch("prompt.suffix_token", -1)),
                        [ActionStatisticsKey] = ComponentConfig.Element(JsonNode.Parse(src.Arch("action.statistics", "{}"))),
                    },
                    SymbolBounds = new Dictionary<string, long>(StringComparer.Ordinal)
                    {
                        [OpenVlaOftGraph.ImageRowsSymbol] = imageRows,
                        [WellKnown.TokenSymbol] = Math.Max(64, context - imageRows - OpenVlaOftGraph.FixedRows(p) - 1),
                    },
                },
                new ModelComponent { Role = ModelComponentRoles.Tokenizer, MetadataPrefix = null },
            ],
        };
        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = src.Get(CanonicalKeys.Name, Architecture),
            Weights = src.Weights,
            Graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal)
            {
                [PrismaticVisionGraph.GraphName] = PrismaticVisionGraph.Build(src.Weight, towers),
                [OpenVlaOftGraph.GraphName] = OpenVlaOftGraph.Build(src.Weight, p),
            },
            Attachments = src.Attachments,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }
}
