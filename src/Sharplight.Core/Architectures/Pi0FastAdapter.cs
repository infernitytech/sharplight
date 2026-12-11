using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// pi0-FAST vision-language-action policies (canonical architecture <c>pi0_fast</c>, kind <see cref="ModelKinds.RobotAction"/>; Physical Intelligence's
/// π0-FAST as LeRobot's <c>PI0FastPolicy</c> runs it): PaliGemma alone (SigLIP-So400m/14 at 224 px, Gemma 2B, no action expert) reads the camera
/// images and a prompt with the instruction and the discretized state, and decodes the action chunk autoregressively as FAST tokens (a BPE over
/// quantized DCT coefficients, <see cref="FastActionTokenizer"/>). The language model is the canonical decoder (<see cref="DecoderAdapter"/> over
/// embedding rows with the attention lookahead: the images and the prompt are one bidirectional prefix, the generated tokens causal); the cameras go
/// through pi0's vision graph (<see cref="Pi0Graph.VisionGraph"/>). The KV cache is f32 unless the load names a type
/// (<see cref="AdapterOptions.RequireKvCacheType"/>). <see cref="Pi0FastActionPredictor"/> runs it.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>pi0_fast.*</c>): <see cref="Pi0Keys"/>' cameras, state / action widths, statistics, <c>tokenizer_max_length</c> and SigLIP
/// settings, and <see cref="Pi0FastKeys"/>' horizon, decoding limit, FAST vocabulary / scale / min token, skipped tokens and the text vocabulary size;
/// the language model's are <c>decoder.*</c>. Weights: the decoder's canonical names, the tower <c>vision.</c> and projector <c>vision.merger.out</c> (as
/// <see cref="Pi0Adapter"/>).
/// </remarks>
internal sealed class Pi0FastAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "pi0_fast";

    /// <summary>Decoder configuration key: the actions one prediction returns.</summary>
    public const string HorizonKey = "horizon";

    /// <summary>Decoder configuration key: the robot's state width.</summary>
    public const string StateKey = "stateDim";

    /// <summary>Decoder configuration key: the robot's action width.</summary>
    public const string ActionKey = "actionDim";

    /// <summary>Decoder configuration key: the prompt's longest token count.</summary>
    public const string MaxTokensKey = "maxTokens";

    /// <summary>Decoder configuration key: the most tokens one prediction generates.</summary>
    public const string MaxDecodingStepsKey = "maxDecodingSteps";

    /// <summary>Decoder configuration key: the per-dataset statistics (JSON, see <see cref="Pi0Keys.Statistics"/>).</summary>
    public const string StatisticsKey = "statistics";

    /// <summary>Decoder configuration key: the FAST tokenizer (JSON <c>{vocabulary, scale, minToken, skipTokens, textVocabSize}</c>).</summary>
    public const string FastKey = "fast";

    /// <inheritdoc/>
    public string Name => "pi0-FAST vision-language-action policy";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        string[] cameras = JsonSerializer.Deserialize(src.Arch(Pi0Keys.Cameras, "[]"), ComponentConfigJsonContext.Default.StringArray) ?? [];
        if (cameras.Length == 0)
        {
            throw new InvalidDataException("pi0_fast: the model names no cameras.");
        }

        string vocabulary = src.Arch(Pi0FastKeys.FastVocabulary, "");
        if (vocabulary.Length == 0)
        {
            throw new InvalidDataException("pi0_fast: the model has no FAST tokenizer vocabulary.");
        }

        var tower = VisionTower(src);
        int grid = tower.ImageSize / tower.Patch;
        var metadata = new Dictionary<string, object>(src.Metadata, StringComparer.Ordinal)
        {
            ["decoder.embedding_input"] = true,
            ["decoder.embedding_lookahead"] = true,
        };
        var decoderSource = new ModelSource
        {
            Format = src.Format,
            Architecture = "decoder",
            Metadata = metadata,
            Weights = src.Weights,
            Attachments = src.Attachments,
            Path = src.Path,
        };
        // An f32 KV cache unless the load asks for another type: the caches are small (one key-value head, a prompt of a few hundred rows), and
        // f16 rounding alone flips late greedy tokens of long chunks (pi0fast-base's token 248 of 256, CPU and CUDA alike; #1926).
        var textOptions = options.RequireKvCacheType ? options : options.ForLoad(DataType.F32, false, options.ContextLength, options.RecurrentStateType, options.ConvWindowType);
        var text = new DecoderAdapter().Build(new ModelSourceSet { Primary = decoderSource }, textOptions);
        var graphs = new Dictionary<string, ComputeGraph>(text.Graphs, StringComparer.Ordinal)
        {
            [Pi0Graph.VisionGraph] = Pi0Graph.BuildVision(src.Weight, tower),
        };
        string[] visionPrefixes = ["vision."];
        var decoderPrefixes = text.Weights.Keys
            .Where(k => !visionPrefixes.Any(p => k.StartsWith(p, StringComparison.Ordinal)))
            .Select(k => k.IndexOf('.', StringComparison.Ordinal) is var dot and > 0 ? k[..(dot + 1)] : k)
            .Distinct()
            .Order(StringComparer.Ordinal)
            .ToList();
        var fast = new JsonObject
        {
            ["vocabulary"] = JsonNode.Parse(vocabulary),
            ["scale"] = src.Arch(Pi0FastKeys.FastScale, 10.0),
            ["minToken"] = src.Arch<int>(Pi0FastKeys.FastMinToken),
            ["skipTokens"] = src.Arch(Pi0FastKeys.FastSkipTokens, 128),
            ["textVocabSize"] = src.Arch<int>(Pi0FastKeys.TextVocabSize),
        };
        var description = new ModelDescription
        {
            Kind = ModelKinds.RobotAction,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = new Dictionary<string, JsonElement>(StringComparer.Ordinal)
                    {
                        [Pi0Adapter.ImageSizeKey] = ComponentConfig.Element(tower.ImageSize),
                        [Pi0Adapter.PatchSizeKey] = ComponentConfig.Element(tower.Patch),
                        [Pi0Adapter.CamerasKey] = ComponentConfig.Element(cameras),
                    },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = [Pi0Graph.VisionGraph],
                    WeightPrefixes = visionPrefixes,
                    Config = new Dictionary<string, JsonElement>(StringComparer.Ordinal) { [Pi0Adapter.ImageRowsKey] = ComponentConfig.Element(grid * grid) },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Decoder,
                    Graphs = [.. text.Graphs.Keys.Order(StringComparer.Ordinal)],
                    WeightPrefixes = decoderPrefixes,
                    Config = new Dictionary<string, JsonElement>(StringComparer.Ordinal)
                    {
                        [HorizonKey] = ComponentConfig.Element(src.Arch(Pi0FastKeys.Horizon, 10)),
                        [StateKey] = ComponentConfig.Element(src.Arch(Pi0Keys.StateDim, 32)),
                        [ActionKey] = ComponentConfig.Element(src.Arch(Pi0Keys.ActionDim, 32)),
                        [MaxTokensKey] = ComponentConfig.Element(src.Arch(Pi0Keys.MaxTokens, 200)),
                        [MaxDecodingStepsKey] = ComponentConfig.Element(src.Arch(Pi0FastKeys.MaxDecodingSteps, 256)),
                        [StatisticsKey] = ComponentConfig.Element(JsonNode.Parse(src.Arch(Pi0Keys.Statistics, "{}"))),
                        [FastKey] = ComponentConfig.Element(fast),
                    },
                },
                new ModelComponent { Role = ModelComponentRoles.Tokenizer, MetadataPrefix = null },
            ],
        };
        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = src.Get(CanonicalKeys.Name, Architecture),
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

    // PaliGemma's SigLIP tower: the width from the patch embedding, the depth from the layers present, the heads from the So400m head size.
    private static ImageTowerOptions VisionTower(ModelSource src)
    {
        var patchEmbed = src.Weight("vision.patch_embed.weight") ?? throw new InvalidDataException("pi0_fast: the weight 'vision.patch_embed.weight' is missing.");
        int hidden = (int)patchEmbed.Shape[0].Fixed;
        int layers = 0;
        while (src.Weight($"vision.layers.{layers}.attention.q.weight") is not null)
        {
            layers++;
        }

        var options = new TowerOptions(layers, hidden, hidden / src.Arch(Pi0Keys.VisionHeadSize, 72), src.Arch(Pi0Keys.VisionNormEps, 1e-6f), "gelu_tanh", "vision.");
        return new ImageTowerOptions(options, src.Arch(Pi0Keys.PatchSize, 14), src.Arch(Pi0Keys.ImageSize, 224), 0, "none");
    }
}
