using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Imaging;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// OpenVLA (HF <c>openvla</c>, remote code <c>OpenVLAForActionPrediction</c>: a Prismatic VLM fine-tuned to emit robot actions) → canonical
/// <c>openvla</c> (see <c>OpenVlaAdapter</c>). The Llama-2 language model below <c>language_model.</c> is mapped by <see cref="DecoderHfMapping"/>
/// with transformers' <c>LlamaConfig</c> defaults (the checkpoint's <c>text_config</c> only names the model type and the padded vocabulary, the
/// remote code builds the rest from those defaults). The vision backbone is one or two timm ViTs (<c>vision_backbone.featurizer</c> and, fused,
/// <c>vision_backbone.fused_featurizer</c>: DINOv2-L/14 with four registers and SigLIP-So400m/14 at 224 px) whose second-to-last block's patch rows
/// are concatenated channel-wise; a GELU MLP projector (<c>projector.fc1..fc3</c>) maps them into the language model. Per tower the timm names map to
/// the canonical image-tower names (<c>vision.{i}.</c>: the fused <c>qkv</c> split into q / k / v, LayerScale <c>ls1</c> / <c>ls2</c>, a zero class
/// row in front of a patch-only position table); the unused last block, final norm and SigLIP's attention-pool head are dropped. The image
/// preprocessing of each tower (<c>preprocessor_config.json</c>'s <c>tvf_*</c> parameters), the action bins and the per-dataset action statistics
/// (<c>norm_stats</c>) and the prompt are stored as <c>openvla.*</c> metadata.
/// </summary>
internal sealed class OpenVlaHfMapping : IHfArchitectureMapping
{
    /// <summary>The canonical architecture id.</summary>
    public const string ArchitectureId = "openvla";

    // OpenVLA's prompt (README, prismatic's PurePromptBuilder for the "pure" Llama-2 backbone) and the empty "▁" token (Llama id 29871) that
    // predict_action appends after "Out:" (openvla-v01: "ASSISTANT:") because training prompts had it.
    private const string PromptTemplate = "In: What action should the robot take to {instruction}?\nOut:";

    // openvla-v01's prompt for its Vicuna v1.5 backbone (README; prismatic's VicunaV15ChatPromptBuilder with the system prompt).
    private const string VicunaPromptTemplate = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and "
        + "polite answers to the user's questions. USER: What action should the robot take to {instruction}? ASSISTANT:";
    private const int PromptSuffixToken = 29871;

    // openvla-oft keeps the action head and the proprio projector beside the checkpoint (DDP state dicts, "module." names); their tensors reach
    // MapWeights under this prefix.
    private const string SidePrefix = "oft.";

    // openvla-oft with FiLM (#1912): the whole fine-tuned vision backbone (FiLMedPrismaticVisionBackbone's state dict) is saved beside the checkpoint;
    // it replaces the shards' towers. Its linear layers (and the patch convolutions) are peft LoRA layers — base_layer plus lora_A / lora_B — with
    // lora_alpha = min(rank, 16) (openvla-oft's finetune.py and openvla_utils._apply_film_to_vla); every block has FiLM's scale / shift projections.
    private const string FilmPart = "vision_backbone";
    private const string FilmPrefix = SidePrefix + FilmPart + ".";

    // openvla-oft's prompt markers: the placeholders end with the stop token '</s>', the start token '<s>' leads the sequence.
    private const int StartToken = 1;
    private const int StopToken = 2;

    // The center crop openvla-oft's evaluations apply to every camera image (center_crop=True: the policies were trained with random-crop
    // augmentation): 90 % of the area.
    private const float OftCropScale = 0.9f;

    private readonly DecoderHfMapping _text = new();

    /// <summary>
    /// The timm ViTs Prismatic's fused backbones use: head size and layout (timm 0.9's model definitions; both use timm's default exact GELU, OpenVLA
    /// overrides no activation). Width and depth come from the weights.
    /// </summary>
    internal static readonly Dictionary<string, TimmVit> s_vits = new(StringComparer.Ordinal)
    {
        ["vit_large_patch14_reg4_dinov2"] = new(HeadSize: 64, Registers: 4, ClassToken: true, Activation: "gelu"),
        ["vit_so400m_patch14_siglip_224"] = new(HeadSize: 72, Registers: 0, ClassToken: false, Activation: "gelu"),
    };

    /// <inheritdoc/>
    public string Architecture => ArchitectureId;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["openvla"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        var root = config.Root;
        if (root.StringOrNull("image_resize_strategy") is { } resize && resize is not ("resize-naive" or "letterbox"))
        {
            yield return $"openvla: image_resize_strategy '{resize}' is not supported (resize-naive, letterbox).";
        }

        if (root.StringOrNull("llm_backbone_id") is { } backbone && Template(backbone) is null)
        {
            yield return $"openvla: language model backbone '{backbone}' has no known prompt (llama2-*-pure, vicuna-v15-*).";
        }

        if (root.StringOrNull("arch_specifier") is { } arch && !arch.EndsWith("gelu-mlp", StringComparison.Ordinal))
        {
            yield return $"openvla: projector '{arch}' is not supported (gelu-mlp, fused-gelu-mlp).";
        }

        if (TextModelType(root) is { } text && text != "llama")
        {
            yield return $"openvla: language model type '{text}' is not supported (llama).";
        }

        foreach (string id in TimmIds(root))
        {
            if (!s_vits.ContainsKey(BaseId(id)))
            {
                yield return $"openvla: vision backbone '{id}' is not supported ({string.Join(", ", s_vits.Keys)}).";
            }
        }

        if (Directory.Exists(config.Directory))
        {
            if (LatestCheckpoint(config.Directory, "noisy_action_projector") is not null)
            {
                yield return "openvla-oft: the diffusion action head (noisy_action_projector) is not supported (L1 regression).";
            }

        }
    }

    /// <inheritdoc/>
    public IReadOnlyList<(string Path, string Prefix)> SideCheckpoints(HfConfig config, string directory)
    {
        var files = new List<(string Path, string Prefix)>();
        foreach (string part in new[] { "action_head", "proprio_projector", FilmPart })
        {
            if (LatestCheckpoint(directory, part) is { } path)
            {
                files.Add((path, $"{SidePrefix}{part}."));
            }
        }

        return files;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        using var text = TextConfig(config);
        var md = new Dictionary<string, object>(_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        var root = config.Root;
        string a = Architecture + ".";
        string[] ids = TimmIds(root);
        int[] sizes = root.TryGetProperty("image_sizes", out var s) && s.ValueKind == JsonValueKind.Array ? [.. s.EnumerateArray().Select(v => v.GetInt32())] : [224, 224];
        var processors = Processors(config.Directory, ids.Length, sizes);
        md[a + "vision.count"] = ids.Length;
        for (int i = 0; i < ids.Length; i++)
        {
            var vit = s_vits[BaseId(ids[i])];
            string v = $"{a}vision.{i}.";
            md[v + "attention.head_size"] = vit.HeadSize;
            md[v + "mlp.activation"] = vit.Activation;
            md[v + "norm_eps"] = 1e-6f;
            md[v + "patch_size"] = PatchSize(ids[i]);
            md[v + "image_size"] = sizes[Math.Min(i, sizes.Length - 1)];
            md[v + "register_count"] = vit.Registers;
            md[v + "image_processor"] = processors[i].ToJson().ToJsonString();
        }

        int vocab = text.Int("vocab_size") - (root.IntOrNull("pad_to_multiple_of") ?? 0);
        md[a + "action.bins"] = root.Int("n_action_bins", 256);
        md[a + "action.vocab_size"] = vocab;
        md[a + "prompt.template"] = Template(root.StringOrNull("llm_backbone_id") ?? "llama2-7b-pure") ?? PromptTemplate;
        if (root.StringOrNull("image_resize_strategy") == "letterbox")
        {
            // PrismaticImageProcessor pads to a square before it resizes, with tvf_letterbox_fill (int(mean · 255) of the last tower's mean).
            md[a + "image.letterbox_fill"] = new JsonArray([.. LetterboxFill(config.Directory, processors[^1]).Select(v => (JsonNode)v)]).ToJsonString();
        }

        md[a + "prompt.suffix_token"] = PromptSuffixToken;
        if (IsParallel(config.Directory))
        {
            // openvla-oft: the dataset statistics of the fine-tuning data (dataset_statistics.json, which openvla-oft loads over config.json's
            // norm_stats) and the robot platform's constants (prismatic/vla/constants.py).
            var statistics = DatasetStatistics(config.Directory, root);
            var platform = OftPlatform.Of(statistics.Select(d => d.Key), config.Directory);
            md[a + "action.head"] = "l1_regression";
            md[a + "action.horizon"] = platform.Horizon;
            md[a + "images"] = platform.Images;
            md[a + "image.crop_scale"] = OftCropScale;
            md[a + "prompt.start_token"] = StartToken;
            md[a + "prompt.stop_token"] = StopToken;
            md[a + "action.statistics"] = ActionStatistics(statistics, platform.Bounds, proprio: true).ToJsonString();
        }
        else
        {
            md[a + "action.statistics"] = ActionStatistics(NormStats(root), bounds: false, proprio: false).ToJsonString();
        }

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
        string[] ids = TimmIds(config.Root);
        // Prismatic taps get_intermediate_layers(n={depth - 2}), the second-to-last block's output: the last block is not mapped.
        int[] depths = new int[ids.Length];
        foreach (string name in tensors.Keys)
        {
            if (BlockOf(name) is ({ } t, { } block) && t < depths.Length)
            {
                depths[t] = Math.Max(depths[t], block + 1);
            }
        }

        var textTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        bool parallel = IsParallel(config.Directory);
        bool film = tensors.Keys.Any(k => k.StartsWith(FilmPrefix, StringComparison.Ordinal));
        foreach (var (name, tensor) in tensors)
        {
            if (name.StartsWith(FilmPrefix, StringComparison.Ordinal))
            {
                foreach (var w in MapFilmTensor(name, tensor, tensors, ids, depths))
                {
                    weights[w.Name] = w;
                }

                continue;
            }

            if (film && name.StartsWith("vision_backbone.", StringComparison.Ordinal))
            {
                continue;                                        // the FiLM checkpoint's towers replace the shards'
            }

            if (name.StartsWith("language_model.", StringComparison.Ordinal))
            {
                // OpenVLA-OFT reads the last hidden states, never the logits.
                if (!(parallel && name == "language_model.lm_head.weight"))
                {
                    textTensors[name["language_model.".Length..]] = tensor;
                }

                continue;
            }

            if (name.StartsWith(SidePrefix, StringComparison.Ordinal))
            {
                var info = tensor.ToWeightInfo();
                string canonical = OftWeightName(name[SidePrefix.Length..]);
                weights[canonical] = WeightTransforms.Plain(info, canonical);
                continue;
            }

            if (name.StartsWith("projector.", StringComparison.Ordinal))
            {
                var info = tensor.ToWeightInfo();
                weights[name] = WeightTransforms.Plain(info, name);
                continue;
            }

            int tower = name.StartsWith("vision_backbone.featurizer.", StringComparison.Ordinal) ? 0
                : name.StartsWith("vision_backbone.fused_featurizer.", StringComparison.Ordinal) ? 1
                : throw new NotSupportedException($"openvla: tensor '{name}' has no canonical mapping.");
            if (tower >= ids.Length)
            {
                throw new NotSupportedException($"openvla: tensor '{name}' belongs to a vision backbone the config does not list.");
            }

            string local = name[(name.IndexOf("featurizer.", StringComparison.Ordinal) + "featurizer.".Length)..];
            foreach (var w in MapTowerTensor(local, tensor.ToWeightInfo(), $"vision.{tower}.", s_vits[BaseId(ids[tower])], depths[tower] - 1, PatchSize(ids[tower])))
            {
                weights[w.Name] = w;
            }
        }

        using var text = TextConfig(config);
        foreach (var (name, w) in _text.MapWeights(text, textTensors, options))
        {
            weights[name] = w;
        }

        return weights;
    }

    // One tensor of an openvla-oft FiLM vision backbone ("oft.vision_backbone.vision_backbone.featurizer.blocks.3.block.attn.qkv.base_layer.weight"):
    // a timm tower tensor (LoRA merged into the base weight, FiLMedVisionTransformerBlock's ".block" level dropped) or a block's FiLM projection.
    private static IEnumerable<WeightInfo> MapFilmTensor(string name, SafetensorsTensor tensor, IReadOnlyDictionary<string, SafetensorsTensor> tensors, string[] ids,
        int[] depths)
    {
        string inner = name[FilmPrefix.Length..];
        inner = inner.StartsWith("module.", StringComparison.Ordinal) ? inner["module.".Length..] : inner;
        if (inner.Contains(".lora_", StringComparison.Ordinal))
        {
            yield break;                                         // merged into its base weight
        }

        int tower = inner.StartsWith("vision_backbone.featurizer.", StringComparison.Ordinal) ? 0
            : inner.StartsWith("vision_backbone.fused_featurizer.", StringComparison.Ordinal) ? 1
            : throw new NotSupportedException($"openvla-oft: FiLM tensor '{inner}' has no canonical mapping.");
        if (tower >= ids.Length)
        {
            throw new NotSupportedException($"openvla-oft: FiLM tensor '{inner}' belongs to a vision backbone the config does not list.");
        }

        string local = inner[(inner.IndexOf("featurizer.", StringComparison.Ordinal) + "featurizer.".Length)..];
        string[] parts = local.Split('.');
        if (parts.Length == 4 && parts[0] == "blocks" && parts[2] is "scale" or "shift")
        {
            int layer = int.Parse(parts[1], CultureInfo.InvariantCulture);
            if (layer < depths[tower] - 1)
            {
                string canonical = $"vision.{tower}.layers.{layer}.film.{parts[2]}.{parts[3]}";
                yield return WeightTransforms.Plain(tensor.ToWeightInfo(), canonical);
            }

            yield break;
        }

        if (parts.Length > 3 && parts[0] == "blocks" && parts[2] == "block")
        {
            local = string.Join('.', parts.Where((_, i) => i != 2));
        }

        var info = tensor.ToWeightInfo();
        const string Base = ".base_layer.";
        int at = local.IndexOf(Base, StringComparison.Ordinal);
        if (at >= 0)
        {
            string module = name[..name.IndexOf(Base, StringComparison.Ordinal)];
            if (local.EndsWith(".weight", StringComparison.Ordinal)
                && tensors.TryGetValue(module + ".lora_A.default.weight", out var a) && tensors.TryGetValue(module + ".lora_B.default.weight", out var b))
            {
                info = MergeLora(info, a.ToWeightInfo(), b.ToWeightInfo());
            }

            local = local[..at] + "." + local[(at + Base.Length)..];
        }

        foreach (var w in MapTowerTensor(local, info, $"vision.{tower}.", s_vits[BaseId(ids[tower])], depths[tower] - 1, PatchSize(ids[tower])))
        {
            yield return w;
        }
    }

    // A peft LoRA layer's effective weight, f32: W + (alpha / rank) · B A with B [out, rank] and A [rank, in] (a convolution's A [rank, c, kh, kw] and
    // B [out, rank, 1, 1] flattened alike), alpha = min(rank, 16) as openvla-oft sets it.
    private static WeightInfo MergeLora(WeightInfo weight, WeightInfo a, WeightInfo b)
    {
        long rows = weight.Shape[0].Fixed;
        long cols = weight.Shape.Elements() / rows;
        int rank = (int)a.Shape[0].Fixed;
        if (a.Shape.Elements() != rank * cols || b.Shape.Elements() != rows * rank)
        {
            throw new InvalidDataException($"openvla-oft: LoRA pair {a.Shape} / {b.Shape} does not fit the weight {weight.Name} {weight.Shape}.");
        }

        float scale = Math.Min(rank, 16) / (float)rank;
        return WeightInfo.Derived(weight.Name, DataType.F32, weight.Shape, () =>
        {
            var w = WeightValues.ReadFloats(weight);
            var down = WeightValues.ReadFloats(a);
            var up = WeightValues.ReadFloats(b);
            Parallel.For(0, rows, r =>
            {
                var row = w.AsSpan((int)(r * cols), (int)cols);
                for (int k = 0; k < rank; k++)
                {
                    float s = up[(r * rank) + k] * scale;
                    if (s == 0)
                    {
                        continue;
                    }

                    var source = down.AsSpan((int)(k * cols), (int)cols);
                    for (int c = 0; c < source.Length; c++)
                    {
                        row[c] += s * source[c];
                    }
                }
            });
            return System.Runtime.InteropServices.MemoryMarshal.AsBytes(w.AsSpan()).ToArray();
        });
    }

    // One timm ViT tensor under the canonical image-tower names (ImageTowerGraph / TowerBlocks); nothing for the parts past the tapped block.
    internal static IEnumerable<WeightInfo> MapTowerTensor(string local, WeightInfo info, string p, TimmVit vit, int layers, int patch)
    {
        string[] parts = local.Split('.');
        if (parts[0] == "blocks")
        {
            int layer = int.Parse(parts[1], CultureInfo.InvariantCulture);
            if (layer >= layers)
            {
                yield break;
            }

            string l = $"{p}layers.{layer}.";
            string module = string.Join('.', parts[2..^1]);
            string kind = parts[^1];
            if (module == "attn.qkv")
            {
                long hidden = info.Shape[0].Fixed / 3;
                string[] heads = ["q", "k", "v"];
                for (int i = 0; i < 3; i++)
                {
                    yield return WeightTransforms.Plain(info.RowSlice($"{l}attention.{heads[i]}.{kind}", i * hidden, hidden), $"{l}attention.{heads[i]}.{kind}");
                }

                yield break;
            }

            string? canonical = module switch
            {
                "norm1" => "input_norm",
                "norm2" => "post_attention_norm",
                "attn.proj" => "attention.o",
                "mlp.fc1" => "mlp.up",
                "mlp.fc2" => "mlp.down",
                "ls1" => "layer_scale_1",
                "ls2" => "layer_scale_2",
                _ => null,
            };
            if (canonical is null)
            {
                throw new NotSupportedException($"openvla: vision tensor '{local}' has no canonical mapping.");
            }

            // HF's patched LayerScale stores its gamma as "scale_factor".
            string suffix = kind is "scale_factor" or "gamma" ? "weight" : kind;
            yield return WeightTransforms.Plain(info, $"{l}{canonical}.{suffix}");
            yield break;
        }

        switch (local)
        {
            case "patch_embed.proj.weight":
                // The patch convolution [hidden, 3, p, p] as a matrix over the channel-major flattened patch (zero-copy).
                yield return info.As(p + "patch_embed.weight", new Shape(info.Shape[0].Fixed, 3L * patch * patch));
                break;
            case "patch_embed.proj.bias":
                yield return WeightTransforms.Plain(info, p + "patch_embed.bias");
                break;
            case "cls_token":
                yield return WeightValues.ToF32(info.As(p + "class_embedding", new Shape(info.Shape.Elements())), p + "class_embedding");
                break;
            case "reg_token":
            {
                long hidden = info.Shape[info.Shape.Rank - 1].Fixed;
                yield return WeightValues.ToF32(info.As(p + "register_embedding.weight", new Shape(info.Shape.Elements() / hidden, hidden)), p + "register_embedding.weight");
                break;
            }

            case "pos_embed":
                yield return PositionTable(info, p + "position_embedding.weight", vit.ClassToken);
                break;
            case "norm.weight" or "norm.bias" or "fc_norm.weight" or "fc_norm.bias":
                break;                                           // after the tapped block
            default:
                if (local.StartsWith("attn_pool.", StringComparison.Ordinal) || local.StartsWith("head.", StringComparison.Ordinal))
                {
                    break;                                       // SigLIP's pooling head: unused for patch features
                }

                throw new NotSupportedException($"openvla: vision tensor '{local}' has no canonical mapping.");
        }
    }

    // timm's position table [1, rows, hidden] as f32 [rows, hidden]. DINOv2 with registers (no_embed_class) has rows for the patches only and adds no
    // position to the class token, so a zero row goes in front where the tower has a class token and the table does not cover it.
    private static WeightInfo PositionTable(WeightInfo info, string name, bool classToken)
    {
        long hidden = info.Shape[info.Shape.Rank - 1].Fixed;
        long rows = info.Shape.Elements() / hidden;
        bool square = (long)Math.Round(Math.Sqrt(rows)) is var side && side * side == rows;
        var flat = info.As(name, new Shape(rows, hidden));
        if (!classToken || !square)
        {
            return WeightValues.ToF32(flat, name);
        }

        return WeightInfo.Derived(name, DataType.F32, new Shape(rows + 1, hidden), () =>
        {
            var values = WeightValues.ReadFloats(flat);
            var result = new float[(rows + 1) * hidden];
            values.AsSpan().CopyTo(result.AsSpan((int)hidden));
            return System.Runtime.InteropServices.MemoryMarshal.AsBytes(result.AsSpan()).ToArray();
        });
    }

    // preprocessor_config.json's tvf_letterbox_fill, else int(mean · 255) of the tower's mean as PrismaticImageProcessor computes it.
    private static int[] LetterboxFill(string directory, ImageProcessorConfig last)
    {
        string path = Path.Combine(directory, "preprocessor_config.json");
        if (File.Exists(path) && JsonValues.ReadFile(path) is { ValueKind: JsonValueKind.Object } root
            && root.TryGetProperty("tvf_letterbox_fill", out var fill) && fill.ValueKind == JsonValueKind.Array && fill.GetArrayLength() == 3)
        {
            return [.. fill.EnumerateArray().Select(v => v.GetInt32())];
        }

        return last.Mean.Count == 3 ? [.. last.Mean.Select(m => (int)(m * 255))] : [127, 127, 127];
    }

    // The prompt template of a Prismatic language-model backbone id, or null.
    private static string? Template(string backbone)
        => backbone.EndsWith("-pure", StringComparison.Ordinal) ? PromptTemplate
            : backbone.StartsWith("vicuna-v15", StringComparison.Ordinal) ? VicunaPromptTemplate
            : null;

    // transformers' LlamaConfig defaults under the checkpoint's text_config (the remote code's PrismaticConfig builds its text config that way).
    private static HfConfig TextConfig(HfConfig config)
    {
        var node = new JsonObject
        {
            ["model_type"] = "llama",
            ["architectures"] = new JsonArray("LlamaForCausalLM"),
            ["vocab_size"] = 32000,
            ["hidden_size"] = 4096,
            ["intermediate_size"] = 11008,
            ["num_hidden_layers"] = 32,
            ["num_attention_heads"] = 32,
            ["hidden_act"] = "silu",
            ["max_position_embeddings"] = 2048,
            ["rms_norm_eps"] = 1e-6,
            ["rope_theta"] = 10000.0,
            ["tie_word_embeddings"] = false,
            ["attention_bias"] = false,
            ["bos_token_id"] = 1,
            ["eos_token_id"] = 2,
        };
        if (config.Root.TryGetProperty("text_config", out var text) && text.ValueKind == JsonValueKind.Object)
        {
            foreach (var property in text.EnumerateObject())
            {
                node[property.Name] = JsonNode.Parse(property.Value.GetRawText());
            }
        }

        node["num_key_value_heads"] ??= node["num_attention_heads"]!.DeepClone();
        if (config.Root.IntOrNull("llm_max_length") is { } length)
        {
            node["max_position_embeddings"] = length;
        }

        return HfConfig.Parse(node.ToJsonString(), config.Directory);
    }

    private static string? TextModelType(JsonElement root)
        => root.TryGetProperty("text_config", out var text) && text.ValueKind == JsonValueKind.Object ? text.StringOrNull("model_type") : null;

    private static string[] TimmIds(JsonElement root)
        => root.TryGetProperty("timm_model_ids", out var ids) && ids.ValueKind == JsonValueKind.Array
            ? [.. ids.EnumerateArray().Select(v => v.GetString() ?? "")]
            : throw new NotSupportedException("openvla: config.json has no timm_model_ids.");

    // timm ids may carry a pretrained tag ("vit_large_patch14_reg4_dinov2.lvd142m").
    internal static string BaseId(string id) => id.Split('.')[0];

    internal static int PatchSize(string id)
    {
        string baseId = BaseId(id);
        int at = baseId.IndexOf("patch", StringComparison.Ordinal);
        int end = at + 5;
        while (end < baseId.Length && char.IsAsciiDigit(baseId[end]))
        {
            end++;
        }

        return at >= 0 && end > at + 5 ? int.Parse(baseId[(at + 5)..end], CultureInfo.InvariantCulture)
            : throw new NotSupportedException($"openvla: no patch size in the vision backbone id '{id}'.");
    }

    // The per-tower transforms of PrismaticImageProcessor (resize-naive: a square Pillow resize, then ToTensor and Normalize with tvf_normalize_params,
    // whose means / stds are the bf16-rounded values the model was trained with).
    private static ImageProcessorConfig[] Processors(string directory, int towers, int[] sizes)
    {
        var result = new ImageProcessorConfig[towers];
        string path = Path.Combine(directory, "preprocessor_config.json");
        JsonElement? root = File.Exists(path) ? JsonValues.ReadFile(path) : null;
        for (int i = 0; i < towers; i++)
        {
            int size = sizes[Math.Min(i, sizes.Length - 1)];
            float[] mean = [0.5f, 0.5f, 0.5f];
            float[] std = [0.5f, 0.5f, 0.5f];
            var filter = ImageResampleFilter.Bicubic;
            if (root is { } r)
            {
                if (r.TryGetProperty("tvf_normalize_params", out var normalize) && normalize.ValueKind == JsonValueKind.Array && normalize.GetArrayLength() > i)
                {
                    mean = normalize[i].FloatsOrNull("mean") ?? mean;
                    std = normalize[i].FloatsOrNull("std") ?? std;
                }
                else if (r.TryGetProperty("means", out var means) && means.ValueKind == JsonValueKind.Array && means.GetArrayLength() > i
                    && r.TryGetProperty("stds", out var stds) && stds.ValueKind == JsonValueKind.Array && stds.GetArrayLength() > i)
                {
                    mean = [.. means[i].EnumerateArray().Select(v => v.GetSingle())];
                    std = [.. stds[i].EnumerateArray().Select(v => v.GetSingle())];
                }

                if (r.TryGetProperty("interpolations", out var interpolations) && interpolations.ValueKind == JsonValueKind.Array && interpolations.GetArrayLength() > i)
                {
                    filter = interpolations[i].GetString() switch
                    {
                        "bicubic" => ImageResampleFilter.Bicubic,
                        "bilinear" => ImageResampleFilter.Bilinear,
                        var other => throw new NotSupportedException($"openvla: interpolation '{other}' is not supported (bicubic, bilinear)."),
                    };
                }
            }

            result[i] = new ImageProcessorConfig { ResizeMode = ImageResizeMode.Exact, Width = size, Height = size, Filter = filter, Mean = mean, Std = std };
        }

        return result;
    }

    // config.json's norm_stats (the datasets of the pre-training mix), by dataset.
    private static List<KeyValuePair<string, JsonElement>> NormStats(JsonElement root)
        => root.TryGetProperty("norm_stats", out var stats) && stats.ValueKind == JsonValueKind.Object
            ? [.. stats.EnumerateObject().Select(p => new KeyValuePair<string, JsonElement>(p.Name, p.Value.Clone()))]
            : [];

    // dataset_statistics.json beside an openvla-oft checkpoint (the fine-tuning datasets), else config.json's norm_stats.
    private static List<KeyValuePair<string, JsonElement>> DatasetStatistics(string directory, JsonElement root)
    {
        string path = Path.Combine(directory, "dataset_statistics.json");
        if (!File.Exists(path))
        {
            return NormStats(root);
        }

        var stats = JsonValues.ReadFile(path);
        return stats.ValueKind == JsonValueKind.Object ? [.. stats.EnumerateObject().Select(p => new KeyValuePair<string, JsonElement>(p.Name, p.Value.Clone()))] : [];
    }

    // Statistics → {dataset: {low, high, mask[, proprio: {low, high, mask}]}}: q01 / q99 (bounds: min / max) of the actions and, for openvla-oft, of the
    // robot state.
    internal static JsonObject ActionStatistics(IEnumerable<KeyValuePair<string, JsonElement>> datasets, bool bounds, bool proprio)
    {
        var result = new JsonObject();
        foreach (var (name, dataset) in datasets)
        {
            if (!dataset.TryGetProperty("action", out var action) || Range(action, bounds) is not { } range)
            {
                continue;
            }

            if (proprio && dataset.TryGetProperty("proprio", out var state) && Range(state, bounds) is { } stateRange)
            {
                range["proprio"] = stateRange;
            }

            result[name] = range;
        }

        return result;
    }

    // {low, high, mask} of one feature's statistics; null when they are missing.
    private static JsonObject? Range(JsonElement feature, bool bounds)
    {
        // float64 as in the JSON: the reference un-normalizes in numpy float64.
        double[] low = [.. feature.ArrayOrEmpty(bounds ? "min" : "q01").Select(v => v.GetDouble())];
        double[] high = [.. feature.ArrayOrEmpty(bounds ? "max" : "q99").Select(v => v.GetDouble())];
        if (low.Length == 0 || high.Length != low.Length)
        {
            return null;
        }

        bool[] mask = feature.TryGetProperty("mask", out var m) && m.ValueKind == JsonValueKind.Array ? [.. m.EnumerateArray().Select(v => v.GetBoolean())] : [.. low.Select(_ => true)];
        return new JsonObject
        {
            ["low"] = new JsonArray([.. low.Select(v => (JsonNode)v)]),
            ["high"] = new JsonArray([.. high.Select(v => (JsonNode)v)]),
            ["mask"] = new JsonArray([.. mask.Select(v => (JsonNode)v)]),
        };
    }

    // An openvla-oft checkpoint: an L1-regression action head beside the shards.
    private static bool IsParallel(string directory) => Directory.Exists(directory) && LatestCheckpoint(directory, "action_head") is not null;

    // openvla-oft's "<part>--<step>_checkpoint.pt" with the highest step, or null.
    private static string? LatestCheckpoint(string directory, string part)
        => Directory.EnumerateFiles(directory, $"{part}--*_checkpoint.pt")
            .Select(p => (Path: p, Step: long.TryParse(Path.GetFileName(p)[(part.Length + 2)..^"_checkpoint.pt".Length], NumberStyles.None, CultureInfo.InvariantCulture, out long step) ? step : -1))
            .OrderByDescending(f => f.Step)
            .Select(f => f.Path)
            .FirstOrDefault();

    // The canonical name of an openvla-oft side tensor ("action_head.module.model.fc1.weight", "proprio_projector.module.fc2.bias").
    private static string OftWeightName(string name)
    {
        string[] parts = name.Split('.');
        int at = parts[1] == "module" ? 2 : 1;
        if (parts[0] == "proprio_projector" && parts.Length == at + 2 && parts[at] is "fc1" or "fc2")
        {
            return $"proprio_projector.{parts[at]}.{parts[^1]}";
        }

        if (parts[0] == "action_head" && parts.Length > at + 1 && parts[at] == "model")
        {
            string module = string.Join('.', parts[(at + 1)..^1]);
            string? canonical = module switch
            {
                "layer_norm1" => "input_norm",
                "fc1" => "fc1",
                "layer_norm2" => "output_norm",
                "fc2" => "fc2",
                _ when parts.Length == at + 6 && parts[at + 1] == "mlp_resnet_blocks" && parts[at + 3] == "ffn" => parts[at + 4] switch
                {
                    "0" => $"blocks.{parts[at + 2]}.norm",
                    "1" => $"blocks.{parts[at + 2]}.fc",
                    _ => null,
                },
                _ => null,
            };
            if (canonical is not null)
            {
                return $"action_head.{canonical}.{parts[^1]}";
            }
        }

        throw new NotSupportedException($"openvla-oft: tensor '{name}' has no canonical mapping (L1-regression action head and proprio projector only).");
    }

    // The tower (0: featurizer, 1: fused_featurizer) and block index of a timm block tensor.
    private static (int? Tower, int? Block) BlockOf(string name)
    {
        string[] parts = name.Split('.');
        if (parts.Length < 4 || parts[0] != "vision_backbone" || parts[2] != "blocks" || !int.TryParse(parts[3], NumberStyles.None, CultureInfo.InvariantCulture, out int block))
        {
            return (null, null);
        }

        return parts[1] switch
        {
            "featurizer" => (0, block),
            "fused_featurizer" => (1, block),
            _ => (null, null),
        };
    }

    internal sealed record TimmVit(int HeadSize, int Registers, bool ClassToken, string Activation);
}
