using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Imaging;
using Sharplight.Import.PyTorch;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Prismatic VLA training runs (openvla-mini's MiniVLA: <c>Stanford-ILIAD/minivla-*-prismatic</c>) → canonical <c>openvla</c> (see <c>OpenVlaAdapter</c>).
/// Such a folder is not in Hugging Face's format: <c>config.json</c> is the run's configuration (<c>vla.base_vlm</c>, <c>vla.action_tokenizer</c>,
/// <c>vla.image_sequence_len</c>, ...), the weights are the training checkpoints <c>checkpoints/step-NNNNNN-epoch-NN-loss=….pt</c> (a pickle of
/// <c>{"model": {"vision_backbone", "projector", "llm_backbone"}}</c>; the highest step is read, as openvla-mini's <c>load_vla</c> picks it) and
/// <c>dataset_statistics.json</c> holds the action statistics. The base VLM's backbones come from openvla-mini's model registry
/// (<see cref="s_baseVlms"/>): DINOv2 + SigLIP at 224 px (the timm towers <see cref="OpenVlaHfMapping"/> maps, under <c>dino_featurizer</c> /
/// <c>siglip_featurizer</c>), the fused GELU MLP projector and Qwen2.5 (<c>llm_backbone.llm.</c>, a <c>Qwen2ForCausalLM</c> mapped by
/// <see cref="DecoderHfMapping"/> with Qwen2.5's configuration; widths and depth from the weights, the head size from the backbone id). The run has
/// no tokenizer: Qwen2.5's files (<c>Qwen/Qwen2.5-0.5B</c>'s <c>tokenizer.json</c>, ...) go into the folder or its <c>tokenizer/</c>.
/// <para>
/// Actions: the <c>extra_*</c> action tokenizers count their tokens down from the end of the tokenizer extended by the backbone's 256
/// <c>&lt;|extra_i|&gt;</c> tokens (<c>len(tokenizer)</c>, not Qwen's base vocabulary); the VQ tokenizers (<c>*_vq_*</c>) emit one token per residual-VQ
/// group whose codes decode to a chunk of actions through openvla-mini's VQ-VAE (vq_bet's <c>VqVae</c>: the sum of the groups' code vectors and an MLP
/// decoder). That VQ-VAE is not in the run's repository (<c>Stanford-ILIAD/pretrain_vq</c>): openvla-mini opens <c>vq/&lt;name&gt;/</c>
/// (<c>config.json</c>, <c>checkpoints/model.pt</c>); the importer looks there and in <c>&lt;name&gt;/</c> of the run folder. Runs with
/// <c>image_sequence_len</c> 2 take two images (the previous and the current frame, or with <c>use_wrist_image</c> the third-person and the wrist
/// camera), whose rows follow each other.
/// </para>
/// </summary>
internal sealed class PrismaticVlaHfMapping : IHfArchitectureMapping
{
    /// <summary>The model type the importer gives Prismatic VLA run configs (they have none).</summary>
    public const string ModelType = "prismatic_vla";

    // The prompt of openvla-mini's predict_action for a Qwen2.5 backbone: QwenPromptBuilder with the "prismatic" system prompt and one human turn.
    private const string QwenPromptTemplate = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        + "<|im_start|>user\nWhat action should the robot take to {instruction}?<|im_end|>\n<|im_start|>assistant\n";

    // Qwen25LLMBackbone adds this many <|extra_i|> tokens for the "-extra" backbones.
    private const int ExtraTokens = 256;

    // The prefix of the VQ-VAE's tensors (a side checkpoint).
    private const string VqPrefix = "vq.";

    private readonly DecoderHfMapping _text = new();

    // The text configuration per run config (MapHyperParameters and AddMetadata need it; it reads the checkpoint's shapes).
    private readonly ConditionalWeakTable<HfConfig, string> _textConfigs = new();

    /// <summary>openvla-mini's base VLMs (prismatic/conf/models.py) whose parts this mapping knows.</summary>
    private static readonly Dictionary<string, BaseVlm> s_baseVlms = new(StringComparer.Ordinal)
    {
        ["prism-qwen25-dinosiglip-224px+0_5b"] = new(["vit_large_patch14_reg4_dinov2.lvd142m", "vit_so400m_patch14_siglip_224"], "qwen25-0_5b-pure", 64, 32768),
        ["prism-qwen25-extra-dinosiglip-224px+0_5b"] = new(["vit_large_patch14_reg4_dinov2.lvd142m", "vit_so400m_patch14_siglip_224"], "qwen25-0_5b-extra", 64, 32768),
    };

    /// <summary>openvla-mini's action tokenizers (prismatic/vla/action_tokenizer.py): whether they use the extra tokens and the VQ-VAE they load.</summary>
    private static readonly Dictionary<string, ActionTokenizer> s_actionTokenizers = new(StringComparer.Ordinal)
    {
        ["action_tokenizer"] = new(Extra: false, Vq: null),
        ["extra_action_tokenizer"] = new(Extra: true, Vq: null),
        ["libero_vq_action_tokenizer"] = new(Extra: false, Vq: "pretrain_vq+mx-libero_90+fach-7+ng-7+nemb-128+nlatent-512"),
        ["libero_vq_extra_action_tokenizer"] = new(Extra: true, Vq: "pretrain_vq+mx-libero_90+fach-7+ng-7+nemb-128+nlatent-512"),
        ["libero_vq_h0_extra_action_tokenizer"] = new(Extra: true, Vq: "pretrain_vq+mx-libero_90+fach-0+ng-7+nemb-128+nlatent-512"),
        ["bridge_vq_extra_action_tokenizer"] = new(Extra: true, Vq: "pretrain_modvq+mx-bridge_dataset+fach-7+ng-7+nemb-256+nlatent-512"),
    };

    /// <inheritdoc/>
    public string Architecture => OpenVlaHfMapping.ArchitectureId;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ModelType];

    /// <summary>Whether <paramref name="config"/> is a Prismatic VLA run's configuration (a <c>vla</c> object naming the base VLM, no model type).</summary>
    /// <param name="config">The folder's configuration.</param>
    public static bool IsConfig(HfConfig config)
        => config.Root.ValueKind == JsonValueKind.Object && !config.Root.TryGetProperty("model_type", out _)
           && config.Root.TryGetProperty("vla", out var vla) && vla.ValueKind == JsonValueKind.Object && vla.StringOrNull("base_vlm") is not null;

    /// <summary>
    /// The training checkpoint of a run folder: <paramref name="path"/> itself when it names a <c>checkpoints/*.pt</c> file of the run, else the
    /// <c>checkpoints/step-*.pt</c> with the highest step; null when there is none.
    /// </summary>
    /// <param name="directory">The run folder.</param>
    /// <param name="path">The path the caller opened (the folder or a checkpoint file).</param>
    public static string? Checkpoint(string directory, string? path = null)
    {
        if (path is not null && File.Exists(path) && path.EndsWith(".pt", StringComparison.OrdinalIgnoreCase)
            && Path.GetFileName(Path.GetDirectoryName(Path.GetFullPath(path))) == "checkpoints")
        {
            return Path.GetFullPath(path);
        }

        string folder = Path.Combine(directory, "checkpoints");
        return Directory.Exists(folder)
            ? Directory.EnumerateFiles(folder, "step-*.pt").Select(p => (Path: p, Step: StepOf(p))).OrderByDescending(f => f.Step).ThenByDescending(f => f.Path, StringComparer.Ordinal)
                .Select(f => f.Path).FirstOrDefault()
            : null;
    }

    /// <summary>The unpickler settings of a training checkpoint: the state dicts sit under <c>model</c>.</summary>
    /// <param name="torch">The configured pickle limits, or null.</param>
    public static TorchCheckpointOptions CheckpointOptions(TorchCheckpointOptions? torch) => TorchCheckpointOptions.With(torch, stateDictKey: "model");

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        var vla = config.Root.GetProperty("vla");
        string baseVlm = vla.StringOrNull("base_vlm") ?? "";
        if (!s_baseVlms.ContainsKey(baseVlm))
        {
            yield return $"prismatic: base VLM '{baseVlm}' is not supported ({string.Join(", ", s_baseVlms.Keys)}).";
        }

        string tokenizer = vla.StringOrNull("action_tokenizer") ?? "action_tokenizer";
        if (!s_actionTokenizers.TryGetValue(tokenizer, out var actions))
        {
            yield return $"prismatic: action tokenizer '{tokenizer}' is not supported ({string.Join(", ", s_actionTokenizers.Keys)}).";
        }
        else if (actions.Vq is { } vq && VqFolder(config.Directory, vq) is null)
        {
            yield return $"prismatic: the VQ-VAE of action tokenizer '{tokenizer}' is missing: put Stanford-ILIAD/pretrain_vq's '{vq}' folder (config.json, "
                + "checkpoints/model.pt) into the run folder's vq/ (where openvla-mini opens it).";
        }

        if (Checkpoint(config.Directory) is null)
        {
            yield return "prismatic: the run folder has no training checkpoint (checkpoints/step-*.pt).";
        }

        if (!File.Exists(Path.Combine(config.Directory, "dataset_statistics.json")))
        {
            yield return "prismatic: the run folder has no dataset_statistics.json (the action statistics).";
        }

        if (!File.Exists(Path.Combine(config.Directory, "tokenizer.json")) && !File.Exists(Path.Combine(config.Directory, "tokenizer", "tokenizer.json")))
        {
            yield return "prismatic: the run folder has no tokenizer; openvla-mini loads Qwen2.5's from Qwen/Qwen2.5-0.5B: put that repository's tokenizer.json, "
                + "tokenizer_config.json, vocab.json and merges.txt into the folder (or its tokenizer/).";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyList<(string Path, string Prefix)> SideCheckpoints(HfConfig config, string directory)
        => ActionTokenizerOf(config).Vq is { } vq && VqFolder(directory, vq) is { } folder ? [(Path.Combine(folder, "checkpoints", "model.pt"), VqPrefix)] : [];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        using var text = TextConfig(config);
        var md = new Dictionary<string, object>(_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        var vla = config.Root.GetProperty("vla");
        var baseVlm = s_baseVlms[vla.GetProperty("base_vlm").GetString()!];
        var actions = ActionTokenizerOf(config);
        string a = OpenVlaHfMapping.ArchitectureId + ".";
        md[a + "vision.count"] = baseVlm.Towers.Length;
        for (int i = 0; i < baseVlm.Towers.Length; i++)
        {
            string id = baseVlm.Towers[i];
            var vit = OpenVlaHfMapping.s_vits[OpenVlaHfMapping.BaseId(id)];
            string v = $"{a}vision.{i}.";
            md[v + "attention.head_size"] = vit.HeadSize;
            md[v + "mlp.activation"] = vit.Activation;
            md[v + "norm_eps"] = 1e-6f;
            md[v + "patch_size"] = OpenVlaHfMapping.PatchSize(id);
            md[v + "image_size"] = 224;
            md[v + "register_count"] = vit.Registers;
            // resize-naive: torchvision's Resize((224, 224), bicubic) on the PIL image, ToTensor, then timm's Normalize with the tower's data config
            // (DINOv2: ImageNet's mean / std; SigLIP: 0.5).
            bool dino = id.Contains("dinov2", StringComparison.Ordinal);
            md[v + "image_processor"] = new ImageProcessorConfig
            {
                ResizeMode = ImageResizeMode.Exact,
                Width = 224,
                Height = 224,
                Filter = ImageResampleFilter.Bicubic,
                Mean = dino ? ImageNormalization.ImageNetMean : ImageNormalization.Half,
                Std = dino ? ImageNormalization.ImageNetStd : ImageNormalization.Half,
            }.ToJson().ToJsonString();
        }

        // ActionTokenizer.tokenizer_len: len(tokenizer) with the extra tokens, else the base vocabulary (tokenizer.vocab_size).
        var (baseVocab, length) = TokenizerSizes(config.Directory);
        int vocab = actions.Extra ? length + (baseVlm.Text.EndsWith("-extra", StringComparison.Ordinal) ? ExtraTokens : 0) : baseVocab;
        md[a + "action.vocab_size"] = vocab;
        md[a + "action.bins"] = 256;
        if (actions.Vq is { } vq)
        {
            var vqConfig = JsonValues.ReadFile(Path.Combine(VqFolder(config.Directory, vq)!, "config.json"));
            md[a + "action.vq.groups"] = vqConfig.GetProperty("vqvae_groups").GetInt32();
            md[a + "action.vq.codebook_size"] = vqConfig.GetProperty("vqvae_n_embed").GetInt32();
            md[a + "action.vq.horizon"] = vqConfig.GetProperty("input_dim_h").GetInt32();
            md[a + "action.vq.action_dim"] = vqConfig.GetProperty("input_dim_w").GetInt32();
            md[a + "action.vq.scale"] = vqConfig.Float("act_scale", 1f);
            md[a + "action.bins"] = vqConfig.GetProperty("vqvae_n_embed").GetInt32();
        }

        md[a + "prompt.template"] = QwenPromptTemplate;
        md[a + "prompt.special_tokens"] = true;
        md[a + "prompt.lowercase"] = true;
        md[a + "prompt.suffix_token"] = -1;
        int images = vla.Int("image_sequence_len", 1);
        md[a + "images"] = images;
        string[] cameras = images == 1 ? ["third-person"]
            : vla.IsTrue("use_wrist_image") && images == 2 ? ["third-person", "wrist"]
            : [.. Enumerable.Range(0, images).Select(i => i == images - 1 ? "third-person" : $"third-person t-{images - 1 - i}")];
        md[a + "image.cameras"] = new JsonArray([.. cameras.Select(c => (JsonNode)c)]).ToJsonString();
        var statistics = JsonValues.ReadFile(Path.Combine(config.Directory, "dataset_statistics.json"));
        md[a + "action.statistics"] = OpenVlaHfMapping.ActionStatistics(
            statistics.EnumerateObject().Select(p => new KeyValuePair<string, JsonElement>(p.Name, p.Value.Clone())), bounds: false, proprio: false).ToJsonString();
        md["decoder.embedding_input"] = true;
        return md;
    }

    /// <inheritdoc/>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
        using var text = TextConfig(config);
        ((IHfArchitectureMapping)_text).AddMetadata(metadata, text, directory);
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var baseVlm = s_baseVlms[config.Root.GetProperty("vla").GetProperty("base_vlm").GetString()!];
        string[] towers = baseVlm.Towers.Length == 2 ? ["vision_backbone.dino_featurizer.", "vision_backbone.siglip_featurizer."] : ["vision_backbone.featurizer."];
        int[] depths = new int[towers.Length];
        foreach (string name in tensors.Keys)
        {
            for (int t = 0; t < towers.Length; t++)
            {
                if (name.StartsWith(towers[t] + "blocks.", StringComparison.Ordinal)
                    && int.TryParse(name.AsSpan(towers[t].Length + 7, name.IndexOf('.', towers[t].Length + 7) - towers[t].Length - 7), NumberStyles.None, CultureInfo.InvariantCulture, out int block))
                {
                    depths[t] = Math.Max(depths[t], block + 1);
                }
            }
        }

        var textTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var codebooks = new SortedDictionary<int, WeightInfo>();
        foreach (var (name, tensor) in tensors)
        {
            if (name.StartsWith("llm_backbone.llm.", StringComparison.Ordinal))
            {
                textTensors[name["llm_backbone.llm.".Length..]] = tensor;
                continue;
            }

            if (name.StartsWith("projector.", StringComparison.Ordinal))
            {
                // Prismatic's projectors are nn.Sequential (Linear, GELU, Linear[, GELU, Linear]) under "projector.projector": layers 0 / 2 / 4 are
                // the HF export's fc1 / fc2 / fc3.
                string[] parts = name.Split('.');
                string canonical = parts is ["projector", "projector", "0" or "2" or "4", var kind]
                    ? $"projector.fc{(int.Parse(parts[2], CultureInfo.InvariantCulture) / 2) + 1}.{kind}"
                    : throw new NotSupportedException($"prismatic: projector tensor '{name}' has no canonical mapping (gelu-mlp, fused-gelu-mlp).");
                weights[canonical] = WeightTransforms.Plain(tensor.ToWeightInfo(), canonical);
                continue;
            }

            if (name.StartsWith(VqPrefix, StringComparison.Ordinal))
            {
                MapVqTensor(name[VqPrefix.Length..], tensor, weights, codebooks);
                continue;
            }

            int tower = Array.FindIndex(towers, t => name.StartsWith(t, StringComparison.Ordinal));
            if (tower < 0)
            {
                throw new NotSupportedException($"prismatic: tensor '{name}' has no canonical mapping.");
            }

            string local = name[towers[tower].Length..];
            string id = baseVlm.Towers[tower];
            foreach (var w in OpenVlaHfMapping.MapTowerTensor(local, tensor.ToWeightInfo(), $"vision.{tower}.", OpenVlaHfMapping.s_vits[OpenVlaHfMapping.BaseId(id)],
                         depths[tower] - 1, OpenVlaHfMapping.PatchSize(id)))
            {
                weights[w.Name] = w;
            }
        }

        if (codebooks.Count > 0)
        {
            weights[ActionVqCodebooks] = StackCodebooks([.. codebooks.Values]);
        }

        using var text = TextConfig(config);
        foreach (var (name, w) in _text.MapWeights(text, textTensors, options))
        {
            weights[name] = w;
        }

        return weights;
    }

    /// <summary>The canonical name of the VQ-VAE's codebooks, f32 [groups, codes, latent].</summary>
    private const string ActionVqCodebooks = "action_vq.codebooks";

    // vq_bet's VqVae state: "decoder.encoder.{0,2}" (Linear, ReLU), "decoder.fc" and the residual quantizer's per-group codebooks
    // "vq_embedding.layers.{g}._codebook.embed" [1, codes, latent]. The encoder, the optimizer and the codebooks' running statistics are not needed.
    private static void MapVqTensor(string name, SafetensorsTensor tensor, Dictionary<string, WeightInfo> weights, SortedDictionary<int, WeightInfo> codebooks)
    {
        string? canonical = name switch
        {
            "decoder.encoder.0.weight" => "action_vq.decoder.0.weight",
            "decoder.encoder.0.bias" => "action_vq.decoder.0.bias",
            "decoder.encoder.2.weight" => "action_vq.decoder.1.weight",
            "decoder.encoder.2.bias" => "action_vq.decoder.1.bias",
            "decoder.fc.weight" => "action_vq.decoder.2.weight",
            "decoder.fc.bias" => "action_vq.decoder.2.bias",
            _ => null,
        };
        if (canonical is not null)
        {
            weights[canonical] = WeightValues.ToF32(tensor.ToWeightInfo(), canonical);
            return;
        }

        string[] parts = name.Split('.');
        if (parts is ["vq_embedding", "layers", var g, "_codebook", "embed"])
        {
            codebooks[int.Parse(g, CultureInfo.InvariantCulture)] = tensor.ToWeightInfo();
        }
        else if (name.StartsWith("decoder.", StringComparison.Ordinal))
        {
            throw new NotSupportedException($"prismatic: VQ-VAE tensor '{name}' has no canonical mapping (a two-layer MLP decoder is expected).");
        }
    }

    // The groups' codebooks [1, codes, latent] stacked to f32 [groups, codes, latent].
    private static WeightInfo StackCodebooks(WeightInfo[] groups)
    {
        long codes = groups[0].Shape[groups[0].Shape.Rank - 2].Fixed;
        long latent = groups[0].Shape[groups[0].Shape.Rank - 1].Fixed;
        return WeightInfo.Derived(ActionVqCodebooks, DataType.F32, new Shape(groups.Length, codes, latent), () =>
        {
            var result = new float[groups.Length * codes * latent];
            for (int g = 0; g < groups.Length; g++)
            {
                WeightValues.ReadFloats(groups[g]).AsSpan().CopyTo(result.AsSpan((int)(g * codes * latent)));
            }

            return System.Runtime.InteropServices.MemoryMarshal.AsBytes(result.AsSpan()).ToArray();
        });
    }

    // The Qwen2 configuration of the run's language model: Qwen2.5's (Qwen/Qwen2.5-*'s config.json) with the widths, depth and vocabulary of the
    // checkpoint's weights (Qwen25LLMBackbone resizes the embedding to len(tokenizer) padded to 64) and the head size of the backbone id.
    private HfConfig TextConfig(HfConfig config)
    {
        string json = _textConfigs.GetValue(config, c =>
        {
            var baseVlm = s_baseVlms[c.Root.GetProperty("vla").GetProperty("base_vlm").GetString()!];
            string checkpoint = Checkpoint(c.Directory) ?? throw new FileNotFoundException("prismatic: the run folder has no training checkpoint (checkpoints/step-*.pt).");
            using var file = SafetensorsFile.OpenTorch(checkpoint, CheckpointOptions(c.Torch));
            long[] Shape(string name) => file.Tensors.TryGetValue("llm_backbone.llm." + name, out var t) ? t.Shape
                : throw new InvalidDataException($"prismatic: the checkpoint has no 'llm_backbone.llm.{name}'.");
            var embed = Shape("model.embed_tokens.weight");
            int layers = 0;
            while (file.Tensors.ContainsKey($"llm_backbone.llm.model.layers.{layers}.input_layernorm.weight"))
            {
                layers++;
            }

            long hidden = embed[1];
            var node = new JsonObject
            {
                ["model_type"] = "qwen2",
                ["architectures"] = new JsonArray("Qwen2ForCausalLM"),
                ["vocab_size"] = embed[0],
                ["hidden_size"] = hidden,
                ["intermediate_size"] = Shape("model.layers.0.mlp.gate_proj.weight")[0],
                ["num_hidden_layers"] = layers,
                ["num_attention_heads"] = hidden / baseVlm.HeadSize,
                ["num_key_value_heads"] = Shape("model.layers.0.self_attn.k_proj.weight")[0] / baseVlm.HeadSize,
                ["hidden_act"] = "silu",
                ["max_position_embeddings"] = baseVlm.MaxLength,
                ["rms_norm_eps"] = 1e-6,
                ["rope_theta"] = 1000000.0,
                ["sliding_window"] = baseVlm.MaxLength,
                ["use_sliding_window"] = false,
                ["tie_word_embeddings"] = !file.Tensors.ContainsKey("llm_backbone.llm.lm_head.weight"),
                ["bos_token_id"] = 151643,
                ["eos_token_id"] = 151643,
                ["attention_dropout"] = 0.0,
            };
            return node.ToJsonString();
        });
        return HfConfig.Parse(json, config.Directory);
    }

    // (tokenizer.vocab_size, len(tokenizer)) of the folder's tokenizer.json: the base vocabulary and the ids with the added tokens.
    private static (int BaseVocab, int Length) TokenizerSizes(string directory)
    {
        string path = Path.Combine(directory, "tokenizer.json") is var root && File.Exists(root) ? root : Path.Combine(directory, "tokenizer", "tokenizer.json");
        var tokenizer = JsonValues.ReadFile(path);
        int baseVocab = tokenizer.TryGetProperty("model", out var model) && model.TryGetProperty("vocab", out var vocab) && vocab.ValueKind == JsonValueKind.Object
            ? vocab.EnumerateObject().Count() : 0;
        int length = baseVocab;
        foreach (var added in tokenizer.ArrayOrEmpty("added_tokens"))
        {
            length = Math.Max(length, added.GetProperty("id").GetInt32() + 1);
        }

        return (baseVocab, length);
    }

    private static ActionTokenizer ActionTokenizerOf(HfConfig config)
        => s_actionTokenizers.GetValueOrDefault(config.Root.GetProperty("vla").StringOrNull("action_tokenizer") ?? "action_tokenizer", new ActionTokenizer(false, null));

    // openvla-mini's vq/<name> (relative to its working directory), or <name> in the run folder (a catalog companion's place).
    private static string? VqFolder(string directory, string name)
        => new[] { Path.Combine(directory, "vq", name), Path.Combine(directory, name) }.FirstOrDefault(d => File.Exists(Path.Combine(d, "checkpoints", "model.pt")) && File.Exists(Path.Combine(d, "config.json")));

    private static long StepOf(string path)
    {
        string name = Path.GetFileName(path);
        int end = name.IndexOf('-', 5);
        return end > 5 && long.TryParse(name.AsSpan(5, end - 5), NumberStyles.None, CultureInfo.InvariantCulture, out long step) ? step : -1;
    }

    private sealed record BaseVlm(string[] Towers, string Text, int HeadSize, int MaxLength);

    private sealed record ActionTokenizer(bool Extra, string? Vq);
}
