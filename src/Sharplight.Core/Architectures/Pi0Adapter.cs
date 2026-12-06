using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// pi0 vision-language-action policies (canonical architecture <c>pi0</c>, kind <see cref="ModelKinds.RobotAction"/>; Physical Intelligence's π0 as
/// LeRobot's <c>PI0Policy</c> runs it): PaliGemma (SigLIP-So400m/14 at 224 px, Gemma 2B) reads the camera images and the instruction, and a smaller
/// Gemma "action expert" that shares its attention predicts a chunk of actions by flow matching from Gaussian noise (<see cref="Pi0Graph"/>).
/// The robot's state and actions are normalized with the statistics of the dataset the policy was trained on (<see cref="Pi0Keys.Statistics"/>).
/// <see cref="Pi0ActionPredictor"/> runs it.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>pi0.*</c>, see <see cref="Pi0Keys"/>); widths and depths come from the weights. Weights: the tower <c>vision.</c> (as
/// <see cref="ImageTowerGraph"/>: <c>patch_embed</c> [hidden, 3 · patch²], <c>position_embedding.weight</c>, <c>layers.{i}.{input_norm,
/// attention.{q,k,v,o}, post_attention_norm, mlp.{up,down}}</c>, <c>post_norm</c>, the projector <c>merger.out.{weight,bias}</c>: PaliGemma's canonical vision names); the language model
/// <c>text.</c> and the action expert <c>expert.</c> (<c>layers.{i}.{attention_norm, attention.{q,k,v,o}, mlp_norm, mlp.{gate,up,down}}.weight</c>, the
/// norms holding Gemma's <c>1 + w</c>; <c>text.token_embd.weight</c>, <c>expert.norm.weight</c>); <c>action.{state_proj, in_proj, out_proj, time_mlp_in,
/// time_mlp_out}.{weight,bias}</c>.
/// </remarks>
internal sealed class Pi0Adapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "pi0";

    /// <summary>The language model's weight prefix.</summary>
    public const string TextPrefix = "text.";

    /// <summary>The action expert's weight prefix.</summary>
    public const string ExpertPrefix = "expert.";

    /// <summary>The prefix of the state and action projections.</summary>
    public const string ActionPrefix = "action.";

    /// <summary>Feature-extractor configuration key: the side of the square image the tower sees.</summary>
    public const string ImageSizeKey = "imageSize";

    /// <summary>Feature-extractor configuration key: the patch side.</summary>
    public const string PatchSizeKey = "patchSize";

    /// <summary>Feature-extractor configuration key: the camera names, in the order the model takes them (JSON array).</summary>
    public const string CamerasKey = "cameras";

    /// <summary>Vision-encoder configuration key: the language-model rows per image.</summary>
    public const string ImageRowsKey = "imageRows";

    /// <summary>Decoder configuration key: the action chunk length.</summary>
    public const string HorizonKey = "horizon";

    /// <summary>Decoder configuration key: the model's (padded) state width.</summary>
    public const string MaxStateKey = "maxStateDim";

    /// <summary>Decoder configuration key: the model's (padded) action width.</summary>
    public const string MaxActionKey = "maxActionDim";

    /// <summary>Decoder configuration key: the robot's state width.</summary>
    public const string StateKey = "stateDim";

    /// <summary>Decoder configuration key: the robot's action width.</summary>
    public const string ActionKey = "actionDim";

    /// <summary>Decoder configuration key: the prompt's longest token count (longer prompts are cut, as LeRobot's tokenizer step truncates).</summary>
    public const string MaxTokensKey = "maxTokens";

    /// <summary>Decoder configuration key: the per-dataset statistics (JSON, see <see cref="Pi0Keys.Statistics"/>).</summary>
    public const string StatisticsKey = "statistics";

    /// <inheritdoc/>
    public string Name => "pi0 vision-language-action policy";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var p = Pi0Parameters.From(src);
        string[] cameras = JsonSerializer.Deserialize(src.Arch(Pi0Keys.Cameras, "[]"), ComponentConfigJsonContext.Default.StringArray) ?? [];
        if (cameras.Length == 0)
        {
            throw new InvalidDataException("pi0: the model names no cameras.");
        }

        int maxTokens = src.Arch(Pi0Keys.MaxTokens, 48);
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
                        [ImageSizeKey] = ComponentConfig.Element(p.ImageSize),
                        [PatchSizeKey] = ComponentConfig.Element(p.Patch),
                        [CamerasKey] = ComponentConfig.Element(cameras),
                    },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = [Pi0Graph.VisionGraph],
                    WeightPrefixes = ["vision."],
                    Config = new Dictionary<string, JsonElement>(StringComparer.Ordinal) { [ImageRowsKey] = ComponentConfig.Element(p.ImageRows) },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Decoder,
                    Graphs = [Pi0Graph.SampleGraph],
                    WeightPrefixes = [TextPrefix, ExpertPrefix, ActionPrefix],
                    Config = new Dictionary<string, JsonElement>(StringComparer.Ordinal)
                    {
                        [HorizonKey] = ComponentConfig.Element(p.Horizon),
                        [MaxStateKey] = ComponentConfig.Element(p.MaxStateDim),
                        [MaxActionKey] = ComponentConfig.Element(p.MaxActionDim),
                        [StateKey] = ComponentConfig.Element(src.Arch(Pi0Keys.StateDim, p.MaxStateDim)),
                        [ActionKey] = ComponentConfig.Element(src.Arch(Pi0Keys.ActionDim, p.MaxActionDim)),
                        [MaxTokensKey] = ComponentConfig.Element(maxTokens),
                        [StatisticsKey] = ComponentConfig.Element(JsonNode.Parse(src.Arch(Pi0Keys.Statistics, "{}"))),
                    },
                    SymbolBounds = new Dictionary<string, long>(StringComparer.Ordinal)
                    {
                        [WellKnown.TokenSymbol] = maxTokens,
                        [Pi0Graph.ImageRowsSymbol] = (long)cameras.Length * p.ImageRows,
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
                [Pi0Graph.VisionGraph] = Pi0Graph.BuildVision(src.Weight, p),
                [Pi0Graph.SampleGraph] = Pi0Graph.BuildSample(src.Weight, p),
            },
            Attachments = src.Attachments,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }
}
