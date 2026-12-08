using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// LeRobot pi0 policies (<c>PI0Policy</c>: <c>lerobot/pi0_base</c>, <c>lerobot/pi0_libero_finetuned_v044</c>, fine-tunes saved by LeRobot ≥ 0.4; a
/// <c>config.json</c> of <c>"type": "pi0"</c> beside <c>model.safetensors</c> and the processor pipelines) → canonical <c>pi0</c> (see
/// <c>Pi0Adapter</c>). PaliGemma's SigLIP tower and projector map through <see cref="PaliGemmaVisionHfMapping"/>; the language model
/// (<c>paligemma.model.language_model</c>) and the action expert (<c>gemma_expert.model</c>) map to <c>text.</c> / <c>expert.</c> with Gemma's
/// <c>1 + w</c> folded into the norms; the embedding is <c>embed_tokens</c> or, as the releases store it, the tied <c>lm_head</c>; the expert's
/// unused <c>lm_head</c> is dropped. The cameras are the config's image features without the empty ones (LeRobot masks those out of every
/// attention). The dataset statistics come from the processors' state files (<c>policy_preprocessor.json</c>'s normalizer for the state,
/// <c>policy_postprocessor.json</c>'s un-normalizer for the actions), named by <c>train_config.json</c>'s dataset; without them (base models)
/// the policy runs on normalized values. The tokenizer is PaliGemma's, which LeRobot fetches from <c>google/paligemma-3b-pt-224</c>: the folder
/// needs its files (<c>tokenizer.json</c>, ...) in the root or in <c>tokenizer/</c> (a verified-catalog install downloads them as a <c>tokenizer</c> companion, #1908).
/// </summary>
internal sealed partial class Pi0HfMapping : IHfArchitectureMapping
{
    /// <summary>The canonical architecture id.</summary>
    public const string ArchitectureId = "pi0";

    /// <summary>The model type the importer gives LeRobot pi0 configs (they have <c>type</c>, not <c>model_type</c>).</summary>
    public const string ModelType = "lerobot_pi0";

    private const string Images = "observation.images.";

    [GeneratedRegex(@"^layers\.(\d+)\.(.+)$")]
    private static partial Regex Layer();

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["self_attn.q_proj.weight"] = "attention.q.weight",
        ["self_attn.k_proj.weight"] = "attention.k.weight",
        ["self_attn.v_proj.weight"] = "attention.v.weight",
        ["self_attn.o_proj.weight"] = "attention.o.weight",
        ["mlp.gate_proj.weight"] = "mlp.gate.weight",
        ["mlp.up_proj.weight"] = "mlp.up.weight",
        ["mlp.down_proj.weight"] = "mlp.down.weight",
    };

    private static readonly Dictionary<string, string> s_projections = new(StringComparer.Ordinal)
    {
        ["state_proj"] = "state_proj",
        ["action_in_proj"] = "in_proj",
        ["action_out_proj"] = "out_proj",
        ["action_time_mlp_in"] = "time_mlp_in",
        ["action_time_mlp_out"] = "time_mlp_out",
        ["time_mlp_in"] = "time_mlp_in",
        ["time_mlp_out"] = "time_mlp_out",
    };

    /// <inheritdoc/>
    public string Architecture => ArchitectureId;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ModelType];

    /// <summary>Whether <paramref name="config"/> is a LeRobot pi0 policy config.</summary>
    /// <param name="config">The checkpoint's configuration.</param>
    public static bool IsConfig(HfConfig config)
        => config.Root.ValueKind == JsonValueKind.Object && config.Root.StringOrNull("type") == "pi0" && config.Root.TryGetProperty("chunk_size", out _);

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        var root = config.Root;
        if (root.IsTrue("use_relative_actions"))
        {
            yield return "pi0: relative actions (use_relative_actions) are not supported.";
        }

        if (root.IsTrue("adapt_to_pi_aloha") || root.IsTrue("use_delta_joint_actions_aloha"))
        {
            yield return "pi0: the ALOHA adaptation (adapt_to_pi_aloha / use_delta_joint_actions_aloha) is not supported.";
        }

        var resolution = Resolution(root);
        if (resolution.Length == 2 && resolution[0] != resolution[1])
        {
            yield return $"pi0: a non-square image resolution ({resolution[0]} x {resolution[1]}) is not supported.";
        }

        if (Cameras(root).Length == 0)
        {
            yield return "pi0: the config names no camera (VISUAL input feature).";
        }

        if (!File.Exists(Path.Combine(config.Directory, "tokenizer.json")) && !File.Exists(Path.Combine(config.Directory, "tokenizer", "tokenizer.json")))
        {
            yield return "pi0: the folder has no tokenizer.json; LeRobot loads PaliGemma's tokenizer from the gated google/paligemma-3b-pt-224. Install the policy from the verified catalog (it downloads the tokenizer into the folder; needs HF_TOKEN of an account that accepted the Gemma terms) or put that repository's tokenizer.json, tokenizer_config.json and special_tokens_map.json into the folder.";
        }

        foreach (string mode in NormModes(config.Directory).Values)
        {
            if (mode is not ("IDENTITY" or "MEAN_STD" or "MIN_MAX" or "QUANTILES" or "QUANTILE10"))
            {
                yield return $"pi0: normalization mode '{mode}' is not supported.";
            }
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        var root = config.Root;
        string a = ArchitectureId + ".";
        var resolution = Resolution(root);
        int maxState = root.Int("max_state_dim", 32);
        int maxAction = root.Int("max_action_dim", 32);
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "cameras"] = new JsonArray([.. Cameras(root).Select(c => (JsonNode?)JsonValue.Create(c))]).ToJsonString(),
            [a + "state_dim"] = FeatureWidth(root, "input_features", "observation.state") ?? maxState,
            [a + "action_dim"] = FeatureWidth(root, "output_features", "action") ?? maxAction,
            [a + "chunk_size"] = root.Int("chunk_size", 50),
            [a + "num_steps"] = root.IntOrNull("num_inference_steps") ?? root.Int("num_steps", 10),
            [a + "min_period"] = root.Double("min_period", 4e-3),
            [a + "max_period"] = root.Double("max_period", 4.0),
            [a + "tokenizer_max_length"] = root.Int("tokenizer_max_length", 48),
            [a + "head_count"] = 8,
            [a + "norm_eps"] = 1e-6f,
            [a + "rope_base"] = 10000f,
            [a + "vision.head_size"] = 72,
            [a + "vision.norm_eps"] = 1e-6f,
            [a + "vision.patch_size"] = 14,
            [a + "vision.image_size"] = resolution.Length > 0 ? resolution[0] : 224,
            [a + "statistics"] = Statistics(config.Directory).ToJsonString(),
        };
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        const string pali = "paligemma_with_expert.paligemma.";
        const string expert = "paligemma_with_expert.gemma_expert.";
        bool hasEmbed = tensors.Keys.Any(k => HfNames.StripPrefix(k).EndsWith("language_model.embed_tokens.weight", StringComparison.Ordinal));
        foreach (var (rawName, tensor) in tensors)
        {
            string name = HfNames.StripPrefix(rawName);
            if (HfNames.TryStripPrefix(name, pali + "model.", out string inner) && (inner.StartsWith("vision_tower.", StringComparison.Ordinal)
                    || inner.StartsWith("multi_modal_projector.", StringComparison.Ordinal)))
            {
                if (PaliGemmaVisionHfMapping.IsUnusedTensor(inner))
                {
                    continue;
                }

                var w = PaliGemmaVisionHfMapping.MapVisionTensor(inner, tensor)
                    ?? throw new NotSupportedException($"pi0: tensor '{rawName}' has no canonical mapping.");
                weights[w.Name] = w;
            }
            else if (HfNames.TryStripPrefix(name, pali + "model.language_model.", out inner))
            {
                if (inner == "embed_tokens.weight")
                {
                    weights["text.token_embd.weight"] = WeightTransforms.Plain(tensor.ToWeightInfo(), "text.token_embd.weight");
                }
                else if (inner != "norm.weight")                 // the prefix's final norm feeds nothing: only its keys and values are used
                {
                    Add(weights, "text.", inner, tensor, rawName);
                }
            }
            else if (name == pali + "lm_head.weight")
            {
                if (!hasEmbed)
                {
                    weights["text.token_embd.weight"] = WeightTransforms.Plain(tensor.ToWeightInfo(), "text.token_embd.weight");
                }
            }
            else if (HfNames.TryStripPrefix(name, expert + "model.", out inner))
            {
                if (inner == "norm.weight")
                {
                    weights["expert.norm.weight"] = WeightTransforms.NormPlusOne(tensor.ToWeightInfo(), "expert.norm.weight");
                }
                else if (inner != "embed_tokens.weight")
                {
                    Add(weights, "expert.", inner, tensor, rawName);
                }
            }
            else if (name.StartsWith(expert + "lm_head.", StringComparison.Ordinal))
            {
                continue;                                         // the expert's vocabulary head: pi0 reads its hidden states only
            }
            else if (name.Split('.') is [var module, var kind] && s_projections.TryGetValue(module, out var canonical))
            {
                string n = $"action.{canonical}.{kind}";
                weights[n] = WeightTransforms.Plain(tensor.ToWeightInfo(), n);
            }
            else
            {
                throw new NotSupportedException($"pi0: tensor '{rawName}' has no canonical mapping.");
            }
        }

        return weights;
    }

    // One decoder layer tensor of the language model or the action expert.
    private static void Add(Dictionary<string, WeightInfo> weights, string prefix, string inner, SafetensorsTensor tensor, string rawName)
    {
        var m = Layer().Match(inner);
        if (!m.Success)
        {
            throw new NotSupportedException($"pi0: tensor '{rawName}' has no canonical mapping.");
        }

        string layer = $"{prefix}layers.{m.Groups[1].Value}.";
        string rest = m.Groups[2].Value;
        if (rest is "input_layernorm.weight" or "post_attention_layernorm.weight")
        {
            string n = layer + (rest.StartsWith("input", StringComparison.Ordinal) ? "attention_norm.weight" : "mlp_norm.weight");
            weights[n] = WeightTransforms.NormPlusOne(tensor.ToWeightInfo(), n);
            return;
        }

        if (!s_layer.TryGetValue(rest, out var canonical))
        {
            throw new NotSupportedException($"pi0: tensor '{rawName}' has no canonical mapping.");
        }

        weights[layer + canonical] = WeightTransforms.Plain(tensor.ToWeightInfo(), layer + canonical);
    }

    // The cameras: the VISUAL input features in the config's order, without LeRobot's empty cameras (empty_camera_{i}, i < empty_cameras).
    internal static string[] Cameras(JsonElement root)
    {
        int empty = root.Int("empty_cameras", 0);
        var empties = Enumerable.Range(0, empty).Select(i => $"{Images}empty_camera_{i}").ToHashSet(StringComparer.Ordinal);
        if (root.Property("input_features") is not { ValueKind: JsonValueKind.Object } features)
        {
            return [];
        }

        return [.. features.EnumerateObject()
            .Where(f => f.Value.StringOrNull("type") == "VISUAL" && !empties.Contains(f.Name))
            .Select(f => f.Name.StartsWith(Images, StringComparison.Ordinal) ? f.Name[Images.Length..] : f.Name)];
    }

    internal static int? FeatureWidth(JsonElement root, string group, string feature)
        => root.Property(group) is { ValueKind: JsonValueKind.Object } g && g.Property(feature) is { ValueKind: JsonValueKind.Object } f
           && f.Property("shape") is { ValueKind: JsonValueKind.Array } s && s.GetArrayLength() > 0 ? s[s.GetArrayLength() - 1].GetInt32() : null;

    internal static int[] Resolution(JsonElement root)
        => root.Property("image_resolution") is { ValueKind: JsonValueKind.Array } r ? [.. r.EnumerateArray().Select(v => v.GetInt32())]
            : root.Property("resize_imgs_with_padding") is { ValueKind: JsonValueKind.Array } p ? [.. p.EnumerateArray().Select(v => v.GetInt32())]
            : [];

    // The normalization modes of the processors' (un)normalizer steps by feature type (STATE / ACTION).
    internal static Dictionary<string, string> NormModes(string directory)
    {
        var modes = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (step, _) in NormalizerSteps(directory))
        {
            if (step.Property("config") is { } c && c.Property("norm_map") is { ValueKind: JsonValueKind.Object } map)
            {
                foreach (var e in map.EnumerateObject().Where(e => e.Name is "STATE" or "ACTION"))
                {
                    modes[e.Name] = e.Value.GetString() ?? "IDENTITY";
                }
            }
        }

        return modes;
    }

    // The normalizer step of policy_preprocessor.json and the un-normalizer of policy_postprocessor.json (whichever exist), with their file.
    private static IEnumerable<(JsonElement Step, string File)> NormalizerSteps(string directory)
    {
        foreach (var (file, registry) in new[] { ("policy_preprocessor.json", "normalizer_processor"), ("policy_postprocessor.json", "unnormalizer_processor") })
        {
            string path = Path.Combine(directory, file);
            if (!File.Exists(path))
            {
                continue;
            }

            var pipeline = JsonValues.ReadFile(path);
            foreach (var step in pipeline.ArrayOrEmpty("steps"))
            {
                if (step.StringOrNull("registry_name") == registry)
                {
                    yield return (step, file);
                }
            }
        }
    }

    // {dataset: {state: {...}, action: {...}}} from the processors' state files; {} when there are none (base models: normalized values).
    internal static JsonObject Statistics(string directory)
    {
        JsonObject? state = null;
        JsonObject? action = null;
        foreach (var (step, file) in NormalizerSteps(directory))
        {
            if (step.StringOrNull("state_file") is not { } stateFile || !File.Exists(Path.Combine(directory, stateFile)) || step.Property("config") is not { } c)
            {
                continue;
            }

            float eps = c.Float("eps", 1e-8f);
            var map = c.Property("norm_map");
            using var stats = SafetensorsFile.Open(Path.Combine(directory, stateFile));
            if (file == "policy_preprocessor.json")
            {
                state = Feature(stats, "observation.state", map?.StringOrNull("STATE") ?? "IDENTITY", eps);
                action ??= Feature(stats, "action", map?.StringOrNull("ACTION") ?? "IDENTITY", eps);
            }
            else
            {
                action = Feature(stats, "action", map?.StringOrNull("ACTION") ?? "IDENTITY", eps) ?? action;
            }
        }

        if (state is null && action is null)
        {
            return [];
        }

        string dataset = "dataset";
        string trainConfig = Path.Combine(directory, "train_config.json");
        if (File.Exists(trainConfig) && JsonValues.ReadFile(trainConfig).Property("dataset") is { } d && d.StringOrNull("repo_id") is { } repo)
        {
            dataset = repo;
        }

        var entry = new JsonObject();
        if (state is not null)
        {
            entry["state"] = state;
        }

        if (action is not null)
        {
            entry["action"] = action;
        }

        return new JsonObject { [dataset] = entry };
    }

    private static JsonObject? Feature(SafetensorsFile stats, string feature, string mode, float eps)
    {
        if (mode == "IDENTITY" || !stats.Tensors.Keys.Any(k => k.StartsWith(feature + ".", StringComparison.Ordinal)))
        {
            return null;
        }

        var o = new JsonObject { ["mode"] = mode, ["eps"] = eps };
        foreach (var (key, tensor) in stats.Tensors.Where(t => t.Key.StartsWith(feature + ".", StringComparison.Ordinal)).OrderBy(t => t.Key, StringComparer.Ordinal))
        {
            string stat = key[(feature.Length + 1)..];
            if (stat == "count")
            {
                continue;
            }

            var values = new JsonArray();
            foreach (float v in WeightValues.ReadFloats(tensor.ToWeightInfo()))
            {
                values.Add((JsonNode?)JsonValue.Create(v));
            }

            o[stat] = values;
        }

        return o;
    }
}
