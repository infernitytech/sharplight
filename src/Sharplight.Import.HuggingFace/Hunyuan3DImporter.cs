using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Import.PyTorch;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Importer for Hunyuan3D shape models as released (<c>tencent/Hunyuan3D-2</c>, <c>-2mini</c>, <c>-2mv</c>, <c>-2.1</c>: a <c>hunyuan3d-dit-*</c> folder with
/// <c>config.yaml</c> and the combined checkpoint <c>model*.safetensors</c> or <c>model*.ckpt</c> holding the DiT, the ShapeVAE and the DINOv2 conditioner) →
/// canonical <c>hunyuan3d</c> (documented on <c>Hunyuan3DAdapter</c>). Opens the folder, the checkpoint file in it, or a repository folder with one such folder
/// inside. PyTorch files are read with the restricted unpickler. Matrices keep the released type (f16); vectors, tokens and position tables become f32.
/// The 2.0 denoiser (<c>Hunyuan3DDiT</c>) keeps its names; 2.1's <c>HunYuanDiTPlain</c> gets its self-attention q / k / v and its cross-attention k / v fused
/// (<c>attn1.qkv</c>, <c>attn2.kv</c>, rows in the released order, which the authors split per head) and its MoE experts stacked
/// (<c>moe.experts.{up,down}</c> [E, ...], <c>moe.router</c>, <c>moe.shared_mlp.{fc1,fc2}</c>).
/// </summary>
public sealed partial class Hunyuan3DImporter : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "hunyuan3d";

    private const string ConfigName = "config.yaml";
    private const string DualStreamTarget = ".Hunyuan3DDiT";
    private const string PlainTarget = ".HunYuanDiTPlain";
    private const string ConditionerPrefix = "conditioner.main_image_encoder.model.";
    private const string EulerSchedule = "flow_match_euler";
    private const string ConsistencySchedule = "consistency_flow_match_euler";
    private const int DinoHeadDim = 64;
    private const string DualStreamDenoiser = "dual_stream";
    private const string PlainDenoiser = "plain";

    private readonly TorchCheckpointOptions _torch;

    /// <summary>Creates the importer.</summary>
    /// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
    public Hunyuan3DImporter(TorchCheckpointOptions? torch = null)
    {
        _torch = TorchCheckpointOptions.CopyOf(torch);
        _torch.StateDictKey = null;
    }

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 20;

    /// <inheritdoc/>
    /// <remarks>Recognizes what <see cref="CanOpen"/> accepts and reports its kind from the folder layout; nothing else is checked before the import.</remarks>
    public ModelInspection? Inspect(ModelInspectionSource source)
        => source.Path is { } path && CanOpen(path) ? new ModelInspection { Format = Format, Kind = ModelKinds.ThreeDGeneration, Support = SupportLevel.Supported } : null;

    /// <inheritdoc/>
    public bool CanOpen(string path) => Locate(path) is not null;

    /// <summary>Opens a Hunyuan3D shape model.</summary>
    /// <param name="path">The <c>hunyuan3d-dit-*</c> folder, its checkpoint, or the repository folder holding one such folder.</param>
    /// <returns>The canonical source; it owns the memory-mapped file.</returns>
    /// <exception cref="NotSupportedException">The checkpoint is not a Hunyuan3D 2.0 / 2mini / 2mv / 2.1 shape model.</exception>
    public ModelSource Open(string path)
    {
        string checkpoint = Locate(path) ?? throw new NotSupportedException($"'{path}' is not a Hunyuan3D shape model (config.yaml with its model*.safetensors or model*.ckpt).");
        string folder = Path.GetDirectoryName(Path.GetFullPath(checkpoint))!;
        var config = new Hunyuan3DConfig(File.ReadLines(Path.Combine(folder, ConfigName)));
        if (config.Text("conditioner", "type") is { } type && type is not ("DinoImageEncoder" or "DinoImageEncoderMV"))
        {
            throw new NotSupportedException($"{Path.GetFileName(folder)}: the image encoder '{type}' is not supported (DINOv2 single- and multi-view encoders are).");
        }

        var file = checkpoint.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) ? SafetensorsFile.Open(checkpoint) : SafetensorsFile.OpenTorch(checkpoint, _torch);
        try
        {
            var (weights, metadata) = Map(file.Tensors, config);
            metadata[CanonicalKeys.Architecture] = FormatName;
            metadata[CanonicalKeys.Name] = Path.GetFileName(folder);
            return new ModelSource
            {
                Format = FormatName,
                Architecture = FormatName,
                Metadata = metadata,
                Weights = weights,
                OwnedResources = [file],
                Path = checkpoint,
            };
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    // The checkpoint a path names, or null when the path is not a Hunyuan3D shape model.
    private static string? Locate(string path)
    {
        if (File.Exists(path))
        {
            string folder = Path.GetDirectoryName(Path.GetFullPath(path))!;
            return IsCheckpoint(path) && HasConfig(folder) ? path : null;
        }

        if (!Directory.Exists(path))
        {
            return null;
        }

        if (File.Exists(Path.Combine(path, ConfigName)))
        {
            return HasConfig(path) ? CheckpointIn(path) : null;
        }

        var inner = Directory.EnumerateDirectories(path, "hunyuan3d-dit-*").Where(d => HasConfig(d) && CheckpointIn(d) is not null).Take(2).ToList();
        return inner.Count == 1 ? CheckpointIn(inner[0]) : null;
    }

    private static bool IsCheckpoint(string path)
        => Path.GetFileName(path).StartsWith("model", StringComparison.Ordinal)
            && (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".ckpt", StringComparison.OrdinalIgnoreCase));

    // safetensors before ckpt, the fp16 variants (what the authors' pipeline loads) before the full ones.
    private static string? CheckpointIn(string folder)
        => Directory.EnumerateFiles(folder, "model*").Where(IsCheckpoint)
            .OrderBy(p => p.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) ? 0 : 1)
            .ThenBy(p => p.Contains("fp16", StringComparison.Ordinal) ? 0 : 1)
            .ThenBy(p => p, StringComparer.Ordinal).FirstOrDefault();

    private static bool HasConfig(string folder)
    {
        string path = Path.Combine(folder, ConfigName);
        try
        {
            return File.Exists(path) && new Hunyuan3DConfig(File.ReadLines(path)).Text("model", "target") is { } target
                && (target.EndsWith(DualStreamTarget, StringComparison.Ordinal) || target.EndsWith(PlainTarget, StringComparison.Ordinal));
        }
        catch (IOException)
        {
            return false;
        }
    }

    private static (Dictionary<string, WeightInfo> Weights, Dictionary<string, object> Metadata) Map(IReadOnlyDictionary<string, SafetensorsTensor> tensors, Hunyuan3DConfig config)
    {
        bool plain = config.Text("model", "target")?.EndsWith(PlainTarget, StringComparison.Ordinal) == true;
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        // 2.1's parts that become one weight: the fused name → (part index → part).
        var parts = new Dictionary<string, SortedDictionary<int, WeightInfo>>(StringComparer.Ordinal);
        int imageLayers = 0;
        int doubleLayers = 0;
        int singleLayers = 0;
        int plainLayers = 0;
        int vaeLayers = 0;
        int patch = 0;
        int imageHidden = 0;
        int positions = 0;
        string? imageMlp = null;
        int Layers(Match m, int known) => Math.Max(known, int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture) + 1);
        foreach (var (key, tensor) in tensors)
        {
            string name;
            Shape? shape = null;
            (string Name, int Index)? part = null;
            if (key.StartsWith("model.", StringComparison.Ordinal))
            {
                name = "dit." + key["model.".Length..];
                if (DoubleBlock().Match(name) is { Success: true } d)
                {
                    doubleLayers = Layers(d, doubleLayers);
                }
                else if (SingleBlock().Match(name) is { Success: true } s)
                {
                    singleLayers = Layers(s, singleLayers);
                }
                else if (plain && PlainBlock().Match(name) is { Success: true } p)
                {
                    plainLayers = Layers(p, plainLayers);
                    (name, part) = PlainName(name, p);
                }
            }
            else if (key.StartsWith("vae.", StringComparison.Ordinal))
            {
                // The point-cloud encoder is not needed to generate.
                if (key.StartsWith("vae.encoder.", StringComparison.Ordinal) || key.StartsWith("vae.pre_kl.", StringComparison.Ordinal))
                {
                    continue;
                }

                name = key;
                if (VaeBlock().Match(name) is { Success: true } v)
                {
                    vaeLayers = Layers(v, vaeLayers);
                }
            }
            else if (key.StartsWith(ConditionerPrefix, StringComparison.Ordinal))
            {
                string local = key[ConditionerPrefix.Length..];
                switch (local)
                {
                    case "embeddings.mask_token":
                        continue;
                    case "embeddings.cls_token":
                        name = "image.cls_token";
                        shape = new Shape(1, tensor.Shape[^1]);
                        break;
                    case "embeddings.position_embeddings":
                        name = "image.position_embedding";
                        positions = (int)tensor.Shape[^2];
                        shape = new Shape(positions, tensor.Shape[^1]);
                        break;
                    case "embeddings.patch_embeddings.projection.weight":
                        name = "image.patch_embed.weight";
                        imageHidden = (int)tensor.Shape[0];
                        patch = (int)tensor.Shape[3];
                        shape = new Shape(imageHidden, 3L * patch * patch);
                        break;
                    case "embeddings.patch_embeddings.projection.bias":
                        name = "image.patch_embed.bias";
                        break;
                    case "layernorm.weight" or "layernorm.bias":
                        name = "image.norm." + local["layernorm.".Length..];
                        break;
                    default:
                        var m = ImageLayer().Match(local);
                        if (!m.Success)
                        {
                            throw new NotSupportedException($"Hunyuan3D: unexpected image encoder tensor '{key}'.");
                        }

                        imageLayers = Layers(m, imageLayers);
                        string module = m.Groups[2].Value;
                        string mlp = module is "mlp.weights_in" or "mlp.weights_out" ? "swiglu" : module is "mlp.fc1" or "mlp.fc2" ? "gelu" : "";
                        if (mlp.Length > 0)
                        {
                            imageMlp = imageMlp is null || imageMlp == mlp ? mlp : throw new NotSupportedException("Hunyuan3D: the image encoder mixes SwiGLU and GELU MLPs.");
                        }

                        name = $"image.layers.{m.Groups[1].Value}." + module switch
                        {
                            "attention.attention.query" => "attn.q." + m.Groups[3].Value,
                            "attention.attention.key" => "attn.k." + m.Groups[3].Value,
                            "attention.attention.value" => "attn.v." + m.Groups[3].Value,
                            "attention.output.dense" => "attn.o." + m.Groups[3].Value,
                            "mlp.weights_in" or "mlp.fc1" => "mlp.in." + m.Groups[3].Value,
                            "mlp.weights_out" or "mlp.fc2" => "mlp.out." + m.Groups[3].Value,
                            "norm1" => "ln1." + m.Groups[3].Value,
                            "norm2" => "ln2." + m.Groups[3].Value,
                            "layer_scale1" => "ls1",
                            "layer_scale2" => "ls2",
                            var other => throw new NotSupportedException($"Hunyuan3D: unexpected image encoder tensor '{other}' (DINOv2 with SwiGLU or GELU MLPs is supported)."),
                        };
                        break;
                }
            }
            else
            {
                throw new NotSupportedException($"Hunyuan3D: unexpected tensor '{key}'.");
            }

            var info = tensor.ToWeightInfo();
            bool matrix = tensor.Shape.Length >= 2 && name is not ("image.cls_token" or "image.position_embedding");
            var mapped = matrix || info.Type == DataType.F32 ? info.As(name, shape) : HfTransforms.ToF32(info, name, shape);
            if (part is { } into)
            {
                if (!parts.TryGetValue(into.Name, out var members))
                {
                    parts[into.Name] = members = [];
                }

                members[into.Index] = mapped;
            }
            else
            {
                weights[name] = mapped;
            }
        }

        foreach (var (name, members) in parts)
        {
            if (members.Keys.First() != 0 || members.Keys.Last() != members.Count - 1)
            {
                throw new NotSupportedException($"Hunyuan3D: '{name}' lacks some of its parts.");
            }

            var list = members.Values.ToList();
            weights[name] = name.Contains(".moe.experts.", StringComparison.Ordinal) ? WeightInfo.Stack(name, list) : WeightInfo.ConcatRows(name, list);
        }

        bool hasDenoiser = plain ? plainLayers > 0 : doubleLayers > 0;
        if (!hasDenoiser || vaeLayers == 0 || imageLayers == 0)
        {
            throw new NotSupportedException("Hunyuan3D: the checkpoint lacks the DiT, the ShapeVAE or the image encoder (the combined hunyuan3d-dit checkpoint holds all three).");
        }

        int trained = (int)Math.Round(Math.Sqrt(positions - 1));
        int imageSize = config.Int("conditioner", "image_size", trained * patch);
        if (((long)trained * trained) + 1 != positions || imageSize < patch)
        {
            throw new NotSupportedException($"Hunyuan3D: a position table of {positions} rows for {imageSize} px is not supported.");
        }

        // The turbo models run the encoder at 1022 px on the 518 px table, which transformers resizes (bicubic to the exact grid, no antialiasing).
        int grid = imageSize / patch;
        if (grid != trained)
        {
            var table = weights["image.position_embedding"];
            weights[table.Name] = WeightInfo.Derived(table.Name, DataType.F32, new Shape(1 + ((long)grid * grid), imageHidden), () =>
            {
                var values = HfTransforms.DecodeF32(table);
                var patches = PositionGridResampling.ResizeGrid(values.AsSpan(imageHidden), trained, grid, imageHidden, antialias: false, sourcePerTarget: (double)trained / grid);
                return HfTransforms.EncodeF32([.. values.AsSpan(0, imageHidden), .. patches]);
            });
        }

        string target = config.Text("scheduler", "target") ?? "FlowMatchEulerDiscreteScheduler";
        bool consistency = target.EndsWith("ConsistencyFlowMatchEulerDiscreteScheduler", StringComparison.Ordinal);
        bool guidanceEmbed = config.Flag("model", "guidance_embed", false);
        if (config.Float("model", "time_factor", 1000f) != 1000f || config.Flag("scheduler", "use_dynamic_shifting", false))
        {
            throw new NotSupportedException("Hunyuan3D: time_factor other than 1000 and dynamic shifting are not supported.");
        }

        if (plain && (config.Flag("model", "use_attention_pooling", true) || config.Flag("model", "with_decoupled_ca", false) || config.Flag("model", "use_pos_emb", false)
            || config.Text("model", "guidance_cond_proj_dim") is { } projection && projection != "null" || !config.Flag("model", "qk_norm", false)))
        {
            throw new NotSupportedException("Hunyuan3D 2.1: attention pooling, decoupled cross-attention, position embeddings, guidance conditioning and denoisers "
                + "without query / key norms are not supported (the released hunyuan3d-dit-v2-1 uses none of them).");
        }

        if (!config.Flag("conditioner", "use_cls_token", true))
        {
            throw new NotSupportedException("Hunyuan3D: image encoders without the class token are not supported.");
        }

        bool multiView = config.Text("conditioner", "type") == "DinoImageEncoderMV";
        const string A = FormatName + ".";
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [A + "image_size"] = imageSize,
            [A + "prepared_size"] = config.Int("image_processor", "size", 512),
            [A + "patch_size"] = patch,
            [A + "foreground_ratio"] = (float)(1.0 - double.Parse(config.Text("image_processor", "border_ratio") ?? "0.15", CultureInfo.InvariantCulture)),
            [A + "view_count"] = multiView ? config.Int("conditioner", "view_num", 4) : 1,
            [A + "image.layer_count"] = imageLayers,
            [A + "image.hidden_size"] = imageHidden,
            [A + "image.head_count"] = config.Int("conditioner", "num_attention_heads", imageHidden / DinoHeadDim),
            [A + "image.eps"] = config.Float("conditioner", "layer_norm_eps", 1e-6f),
            [A + "image.mlp"] = imageMlp ?? "swiglu",
            [A + "dit.type"] = plain ? PlainDenoiser : DualStreamDenoiser,
            [A + "dit.head_count"] = config.Int("model", "num_heads", 16),
            [A + "dit.guidance_embed"] = guidanceEmbed,
            [A + "vae.layer_count"] = vaeLayers,
            [A + "vae.head_count"] = config.Int("vae", "heads", 16),
            [A + "vae.latent_count"] = config.Int("vae", "num_latents", 512),
            [A + "vae.frequency_count"] = config.Int("vae", "num_freqs", 8),
            [A + "vae.include_pi"] = config.Flag("vae", "include_pi", true),
            [A + "vae.scale_factor"] = config.Float("vae", "scale_factor", 1f),
            [A + "schedule"] = consistency ? ConsistencySchedule : EulerSchedule,
            [A + "schedule.train_steps"] = config.Int("scheduler", "num_train_timesteps", 1000),
            [A + "schedule.shift"] = config.Float("scheduler", "shift", 1f),
            [A + "schedule.consistency_steps"] = config.Int("scheduler", "pcm_timesteps", 50),
            [A + "steps"] = consistency ? 5 : 50,
            [A + "guidance_scale"] = 5f,
            [A + "bounds"] = 1.01f,
            [A + "resolution"] = 256,
        };
        if (plain)
        {
            metadata[A + "dit.layer_count"] = plainLayers;
            metadata[A + "dit.expert_count"] = config.Int("model", "num_experts", 8);
            metadata[A + "dit.experts_used"] = config.Int("model", "moe_top_k", 2);
        }
        else
        {
            metadata[A + "dit.double_layer_count"] = doubleLayers;
            metadata[A + "dit.single_layer_count"] = singleLayers;
        }

        return (weights, metadata);
    }

    // A 2.1 block tensor's canonical name, and the fused weight it is a part of (with its index there) when it is one.
    private static (string Name, (string Name, int Index)? Part) PlainName(string name, Match block)
    {
        string p = block.Value;
        string local = name[p.Length..];
        if (QkvPart().Match(local) is { Success: true } qkv)
        {
            string kind = qkv.Groups[3].Value;
            return qkv.Groups[1].Value == "attn1"
                ? (name, (p + "attn1.qkv." + kind, "qkv".IndexOf(qkv.Groups[2].Value, StringComparison.Ordinal)))
                : qkv.Groups[2].Value == "q" ? (p + "attn2.to_q." + kind, null) : (name, (p + "attn2.kv." + kind, qkv.Groups[2].Value == "k" ? 0 : 1));
        }

        if (ExpertPart().Match(local) is { Success: true } expert)
        {
            string projection = expert.Groups[2].Value == "0.proj" ? "up" : "down";
            return (name, (p + $"moe.experts.{projection}.{expert.Groups[3].Value}", int.Parse(expert.Groups[1].Value, CultureInfo.InvariantCulture)));
        }

        string kindOf = local[(local.LastIndexOf('.') + 1)..];
        return local switch
        {
            "moe.gate.weight" => (p + "moe.router.weight", null),
            _ when local.StartsWith("moe.shared_experts.net.0.proj.", StringComparison.Ordinal) => (p + "moe.shared_mlp.fc1." + kindOf, null),
            _ when local.StartsWith("moe.shared_experts.net.2.", StringComparison.Ordinal) => (p + "moe.shared_mlp.fc2." + kindOf, null),
            _ => (name, null),
        };
    }

    [GeneratedRegex(@"^dit\.double_blocks\.(\d+)\.")]
    private static partial Regex DoubleBlock();

    [GeneratedRegex(@"^dit\.single_blocks\.(\d+)\.")]
    private static partial Regex SingleBlock();

    [GeneratedRegex(@"^dit\.blocks\.(\d+)\.")]
    private static partial Regex PlainBlock();

    [GeneratedRegex(@"^(attn1|attn2)\.to_(q|k|v)\.(weight|bias)$")]
    private static partial Regex QkvPart();

    [GeneratedRegex(@"^moe\.experts\.(\d+)\.net\.(0\.proj|2)\.(weight|bias)$")]
    private static partial Regex ExpertPart();

    [GeneratedRegex(@"^vae\.transformer\.resblocks\.(\d+)\.")]
    private static partial Regex VaeBlock();

    [GeneratedRegex(@"^encoder\.layer\.(\d+)\.(.+)\.(weight|bias|lambda1)$")]
    private static partial Regex ImageLayer();
}
