using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// LeRobot pi0-FAST policies (<c>PI0FastPolicy</c>: <c>lerobot/pi0fast-base</c>, <c>lerobot/pi0fast-libero</c>; a <c>config.json</c> of
/// <c>"type": "pi0_fast"</c> beside <c>model.safetensors</c> and the processor pipelines) → canonical <c>pi0_fast</c> (see <c>Pi0FastAdapter</c>).
/// PaliGemma's SigLIP tower and projector map through <see cref="PaliGemmaVisionHfMapping"/>; the Gemma language model
/// (<c>paligemma.model.language_model</c>, <c>paligemma.lm_head</c>) through <see cref="Gemma1HfMapping"/> over a text config derived from the
/// weights (LeRobot builds the Gemma from its variant table: eight heads, one key-value head; the widths and depths here come from the tensors);
/// <c>lm_head</c> stays the output projection when <c>embed_tokens</c> is stored too (the fine-tunes untie them). Cameras, statistics and the
/// PaliGemma tokenizer as <see cref="Pi0HfMapping"/> reads them; the state width is the statistics' (LeRobot discretizes the state as the dataset
/// gives it; the config's <c>max_state_dim</c>-wide feature only applies without statistics). The FAST action tokenizer the config names
/// (<c>action_tokenizer_name</c>, e.g. <c>lerobot/fast-action-tokenizer</c>) must be in <c>action_tokenizer/</c> or in a folder named like that
/// repository inside or beside the policy's (its <c>processor_config.json</c> and <c>tokenizer.json</c>, see <see cref="FastTokenizerFolder"/>): its BPE
/// vocabulary, scale and min token are stored as <c>pi0_fast.fast.*</c>.
/// </summary>
internal sealed class Pi0FastHfMapping : IHfArchitectureMapping
{
    /// <summary>The canonical architecture id.</summary>
    public const string ArchitectureId = "pi0_fast";

    /// <summary>The model type the importer gives LeRobot pi0-FAST configs (they have <c>type</c>, not <c>model_type</c>).</summary>
    public const string ModelType = "lerobot_pi0_fast";

    /// <summary>The folder (below the policy's) with the FAST action tokenizer's files.</summary>
    public const string ActionTokenizerFolder = "action_tokenizer";

    private const string Pali = "paligemma_with_expert.paligemma.";
    private static readonly Gemma1HfMapping s_gemma = new();

    /// <inheritdoc/>
    public string Architecture => ArchitectureId;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ModelType];

    /// <summary>Whether <paramref name="config"/> is a LeRobot pi0-FAST policy config.</summary>
    /// <param name="config">The checkpoint's configuration.</param>
    public static bool IsConfig(HfConfig config)
        => config.Root.ValueKind == JsonValueKind.Object && config.Root.StringOrNull("type") == "pi0_fast" && config.Root.TryGetProperty("chunk_size", out _);

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        var root = config.Root;
        if (root.IsTrue("use_relative_actions"))
        {
            yield return "pi0_fast: relative actions (use_relative_actions) are not supported.";
        }

        if (root.Double("temperature", 0) != 0)
        {
            yield return "pi0_fast: sampled decoding (temperature > 0) is not supported; the policy decodes greedily.";
        }

        var resolution = Pi0HfMapping.Resolution(root);
        if (resolution.Length == 2 && resolution[0] != resolution[1])
        {
            yield return $"pi0_fast: a non-square image resolution ({resolution[0]} x {resolution[1]}) is not supported.";
        }

        if (Pi0HfMapping.Cameras(root).Length == 0)
        {
            yield return "pi0_fast: the config names no camera (VISUAL input feature).";
        }

        if (!File.Exists(Path.Combine(config.Directory, "tokenizer.json")) && !File.Exists(Path.Combine(config.Directory, "tokenizer", "tokenizer.json")))
        {
            yield return "pi0_fast: the folder has no tokenizer.json; LeRobot loads PaliGemma's tokenizer from the gated google/paligemma-3b-pt-224. Put that repository's tokenizer.json, tokenizer_config.json and special_tokens_map.json into the folder (needs an account that accepted the Gemma terms).";
        }

        if (FastTokenizerFolder(config) is null)
        {
            yield return $"pi0_fast: the FAST action tokenizer (processor_config.json, tokenizer.json) is neither in {ActionTokenizerFolder}/ nor in a folder beside the policy named like the repository the config names ({root.StringOrNull("action_tokenizer_name") ?? "lerobot/fast-action-tokenizer"}); download that repository there.";
        }

        foreach (string mode in Pi0HfMapping.NormModes(config.Directory).Values)
        {
            if (mode is not ("IDENTITY" or "MEAN_STD" or "MIN_MAX" or "QUANTILES" or "QUANTILE10"))
            {
                yield return $"pi0_fast: normalization mode '{mode}' is not supported.";
            }
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        var root = config.Root;
        using var text = TextConfig(config);
        var md = new Dictionary<string, object>(s_gemma.MapHyperParameters(text, options), StringComparer.Ordinal);
        string a = ArchitectureId + ".";
        var resolution = Pi0HfMapping.Resolution(root);
        var statistics = Pi0HfMapping.Statistics(config.Directory);
        int? statsState = statistics.Select(d => d.Value?["state"]?["mean"] as JsonArray ?? d.Value?["state"]?["min"] as JsonArray ?? d.Value?["state"]?["q01"] as JsonArray)
            .FirstOrDefault(s => s is not null)?.Count;
        var (vocabulary, scale, minToken) = ReadFastTokenizer(FastTokenizerFolder(config)
            ?? throw new FileNotFoundException($"pi0_fast: the FAST action tokenizer is missing ({Path.Combine(config.Directory, ActionTokenizerFolder)})."));
        md[a + "cameras"] = new JsonArray([.. Pi0HfMapping.Cameras(root).Select(c => (JsonNode?)JsonValue.Create(c))]).ToJsonString();
        md[a + "state_dim"] = statsState ?? Pi0HfMapping.FeatureWidth(root, "input_features", "observation.state") ?? root.Int("max_state_dim", 32);
        md[a + "action_dim"] = Pi0HfMapping.FeatureWidth(root, "output_features", "action") ?? root.Int("max_action_dim", 32);
        md[a + "horizon"] = root.IntOrNull("n_action_steps") ?? root.Int("chunk_size", 10);
        md[a + "max_decoding_steps"] = root.Int("max_decoding_steps", 256);
        md[a + "tokenizer_max_length"] = root.Int("tokenizer_max_length", 200);
        md[a + "vision.head_size"] = 72;
        md[a + "vision.norm_eps"] = 1e-6f;
        md[a + "vision.patch_size"] = 14;
        md[a + "vision.image_size"] = resolution.Length > 0 ? resolution[0] : 224;
        md[a + "statistics"] = statistics.ToJsonString();
        md[a + "fast.vocabulary"] = vocabulary.ToJsonString();
        md[a + "fast.scale"] = scale;
        md[a + "fast.min_token"] = minToken;
        md[a + "fast.skip_tokens"] = root.Int("fast_skip_tokens", 128);
        md[a + "text_vocab_size"] = TextVocabularySize(config.Directory) ?? text.Int("vocab_size");
        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var textTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        foreach (var (rawName, tensor) in tensors)
        {
            string name = HfNames.StripPrefix(rawName);
            if (HfNames.TryStripPrefix(name, Pali + "model.", out string inner) && (inner.StartsWith("vision_tower.", StringComparison.Ordinal)
                    || inner.StartsWith("multi_modal_projector.", StringComparison.Ordinal)))
            {
                if (PaliGemmaVisionHfMapping.IsUnusedTensor(inner))
                {
                    continue;
                }

                var w = PaliGemmaVisionHfMapping.MapVisionTensor(inner, tensor)
                    ?? throw new NotSupportedException($"pi0_fast: tensor '{rawName}' has no canonical mapping.");
                weights[w.Name] = w;
            }
            else if (HfNames.TryStripPrefix(name, Pali + "model.language_model.", out inner))
            {
                textTensors["model." + inner] = tensor;
            }
            else if (name == Pali + "lm_head.weight")
            {
                textTensors["lm_head.weight"] = tensor;
            }
            else
            {
                throw new NotSupportedException($"pi0_fast: tensor '{rawName}' has no canonical mapping.");
            }
        }

        // The released base checkpoints store the embedding only as lm_head (LeRobot ties them on load).
        if (!textTensors.ContainsKey("model.embed_tokens.weight") && textTensors.Remove("lm_head.weight", out var head))
        {
            textTensors["model.embed_tokens.weight"] = head;
        }

        using var text = TextConfig(config, tied: !textTensors.ContainsKey("lm_head.weight"));
        foreach (var (name, w) in s_gemma.MapWeights(text, textTensors, options))
        {
            weights[name] = w;
        }

        return weights;
    }

    // The Gemma text config LeRobot builds from its variant table (gemma_2b: width 2048, 18 layers, MLP 16384, 8 heads of 256, one key-value
    // head), with the widths and depths read from the checkpoint's tensors so that smaller (test) models import too.
    private static HfConfig TextConfig(HfConfig config, bool? tied = null)
    {
        using var checkpoint = SafetensorsCheckpoint.Open(config.Directory, config.Torch);
        var shapes = checkpoint.Tensors.ToDictionary(t => HfNames.StripPrefix(t.Key), t => t.Value.Shape, StringComparer.Ordinal);
        string lm = Pali + "model.language_model.";
        long[] Shape(params string[] names) => names.Select(n => shapes.GetValueOrDefault(n)).FirstOrDefault(s => s is not null)
            ?? throw new InvalidDataException($"pi0_fast: the tensor '{names[0]}' is missing.");
        var embed = Shape(lm + "embed_tokens.weight", Pali + "lm_head.weight");
        var q = Shape(lm + "layers.0.self_attn.q_proj.weight");
        var k = Shape(lm + "layers.0.self_attn.k_proj.weight");
        var gate = Shape(lm + "layers.0.mlp.gate_proj.weight");
        int layers = 0;
        while (shapes.ContainsKey($"{lm}layers.{layers}.self_attn.q_proj.weight"))
        {
            layers++;
        }

        const int heads = 8;
        long headDim = q[0] / heads;
        bool tie = tied ?? !(shapes.ContainsKey(lm + "embed_tokens.weight") && shapes.ContainsKey(Pali + "lm_head.weight"));
        var json = new JsonObject
        {
            ["model_type"] = "gemma",
            ["architectures"] = new JsonArray("GemmaForCausalLM"),
            ["hidden_size"] = embed[1],
            ["intermediate_size"] = gate[0],
            ["num_hidden_layers"] = layers,
            ["num_attention_heads"] = heads,
            ["num_key_value_heads"] = k[0] / headDim,
            ["head_dim"] = headDim,
            ["vocab_size"] = embed[0],
            ["rms_norm_eps"] = 1e-6,
            ["rope_theta"] = 10000.0,
            ["hidden_activation"] = "gelu_pytorch_tanh",
            ["max_position_embeddings"] = 8192,
            ["tie_word_embeddings"] = tie,
            ["bos_token_id"] = 2,
            ["eos_token_id"] = 1,
            ["pad_token_id"] = 0,
        };
        return HfConfig.Parse(json.ToJsonString(), config.Directory);
    }

    /// <summary>
    /// The folder with the FAST action tokenizer: <see cref="ActionTokenizerFolder"/> in the policy's folder, or a folder named like the last segment of
    /// the config's <c>action_tokenizer_name</c> inside or beside it (a verified-catalog install puts the companion beside the policy); null if none has it.
    /// </summary>
    /// <param name="config">The policy's configuration.</param>
    internal static string? FastTokenizerFolder(HfConfig config)
    {
        string name = (config.Root.StringOrNull("action_tokenizer_name") ?? "lerobot/fast-action-tokenizer").TrimEnd('/');
        name = name[(name.LastIndexOf('/') + 1)..];
        string directory = Path.GetFullPath(config.Directory);
        var candidates = new List<string> { Path.Combine(directory, ActionTokenizerFolder) };
        if (name.Length > 0 && name is not ("." or ".."))
        {
            candidates.Add(Path.Combine(directory, name));
            if (Path.GetDirectoryName(directory.TrimEnd(Path.DirectorySeparatorChar)) is { } parent)
            {
                candidates.Add(Path.Combine(parent, name));
            }
        }

        return candidates.FirstOrDefault(c => File.Exists(Path.Combine(c, "processor_config.json")) && File.Exists(Path.Combine(c, "tokenizer.json")));
    }

    // The FAST tokenizer: the BPE tokens by id (byte-level strings), the scale and the min token.
    private static (JsonArray Vocabulary, double Scale, int MinToken) ReadFastTokenizer(string folder)
    {
        string processor = Path.Combine(folder, "processor_config.json");
        string tokenizer = Path.Combine(folder, "tokenizer.json");
        if (!File.Exists(processor) || !File.Exists(tokenizer))
        {
            throw new FileNotFoundException($"pi0_fast: the FAST action tokenizer is missing ({folder}: processor_config.json, tokenizer.json).");
        }

        var p = JsonValues.ReadFile(processor);
        var t = JsonValues.ReadFile(tokenizer);
        if (t.Property("model") is not { ValueKind: JsonValueKind.Object } model || model.StringOrNull("type") != "BPE"
            || model.Property("vocab") is not { ValueKind: JsonValueKind.Object } vocab)
        {
            throw new InvalidDataException($"pi0_fast: {tokenizer} is no BPE tokenizer.");
        }

        if (t.Property("decoder") is { ValueKind: JsonValueKind.Object } decoder && decoder.StringOrNull("type") is { } type && type != "ByteLevel")
        {
            throw new NotSupportedException($"pi0_fast: the FAST tokenizer's decoder '{type}' is not supported (ByteLevel).");
        }

        var tokens = new string?[vocab.EnumerateObject().Count()];
        foreach (var entry in vocab.EnumerateObject())
        {
            int id = entry.Value.GetInt32();
            if (id < 0 || id >= tokens.Length || tokens[id] is not null)
            {
                throw new InvalidDataException($"pi0_fast: the FAST vocabulary's ids are not 0 .. {tokens.Length - 1}.");
            }

            tokens[id] = entry.Name;
        }

        var array = new JsonArray([.. tokens.Select(s => (JsonNode?)JsonValue.Create(s))]);
        double scale = p.Double("scale", 10.0);
        int minToken = p.IntOrNull("min_token") ?? throw new InvalidDataException($"pi0_fast: {processor} has no min_token.");
        return (array, scale, minToken);
    }

    // transformers' tokenizer.vocab_size (the tokenizer model's vocabulary without added tokens) of the PaliGemma tokenizer in the folder.
    private static int? TextVocabularySize(string directory)
    {
        foreach (string dir in new[] { directory, Path.Combine(directory, "tokenizer") })
        {
            string path = Path.Combine(dir, "tokenizer.json");
            if (!File.Exists(path))
            {
                continue;
            }

            using var stream = File.OpenRead(path);
            using var doc = JsonDocument.Parse(stream);
            if (doc.RootElement.TryGetProperty("model", out var model) && model.TryGetProperty("vocab", out var vocab))
            {
                return vocab.ValueKind switch
                {
                    JsonValueKind.Object => vocab.EnumerateObject().Count(),
                    JsonValueKind.Array => vocab.GetArrayLength(),
                    _ => null,
                };
            }
        }

        return null;
    }
}
