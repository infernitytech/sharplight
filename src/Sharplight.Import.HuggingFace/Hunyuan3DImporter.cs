using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Import.PyTorch;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Importer for Hunyuan3D shape models as released (<c>tencent/Hunyuan3D-2</c>, <c>-2mini</c>: a <c>hunyuan3d-dit-*</c> folder with <c>config.yaml</c> and the
/// combined checkpoint <c>model*.safetensors</c> or <c>model*.ckpt</c> holding the DiT, the ShapeVAE and the DINOv2 conditioner) → canonical <c>hunyuan3d</c>
/// (documented on <c>Hunyuan3DAdapter</c>). Opens the folder, the checkpoint file in it, or a repository folder with one such folder inside. PyTorch files are
/// read with the restricted unpickler. Matrices keep the released type (f16); vectors, tokens and position tables become f32.
/// </summary>
public sealed partial class Hunyuan3DImporter : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "hunyuan3d";

    private const string ConfigName = "config.yaml";
    private const string ModelTarget = ".Hunyuan3DDiT";
    private const string ConditionerPrefix = "conditioner.main_image_encoder.model.";
    private const string EulerSchedule = "flow_match_euler";
    private const string ConsistencySchedule = "consistency_flow_match_euler";
    private const int DinoHeadDim = 64;

    private static readonly TorchCheckpointOptions s_torchOptions = new() { StateDictKey = null };

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 20;

    /// <inheritdoc/>
    public bool CanOpen(string path) => Locate(path) is not null;

    /// <summary>Opens a Hunyuan3D shape model.</summary>
    /// <param name="path">The <c>hunyuan3d-dit-*</c> folder, its checkpoint, or the repository folder holding one such folder.</param>
    /// <returns>The canonical source; it owns the memory-mapped file.</returns>
    /// <exception cref="NotSupportedException">The checkpoint is not a single-image Hunyuan3D 2.0 / 2mini shape model.</exception>
    public ModelSource Open(string path)
    {
        string checkpoint = Locate(path) ?? throw new NotSupportedException($"'{path}' is not a Hunyuan3D shape model (config.yaml with its model*.safetensors or model*.ckpt).");
        string folder = Path.GetDirectoryName(Path.GetFullPath(checkpoint))!;
        var config = new Hunyuan3DConfig(File.ReadLines(Path.Combine(folder, ConfigName)));
        if (config.Text("conditioner", "type") is { } type && type != "DinoImageEncoder")
        {
            throw new NotSupportedException($"{Path.GetFileName(folder)}: the image encoder '{type}' is not supported (single-image DINOv2 models are).");
        }

        var file = checkpoint.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) ? SafetensorsFile.Open(checkpoint) : SafetensorsFile.OpenTorch(checkpoint, s_torchOptions);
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
            return File.Exists(path) && new Hunyuan3DConfig(File.ReadLines(path)).Text("model", "target")?.EndsWith(ModelTarget, StringComparison.Ordinal) == true;
        }
        catch (IOException)
        {
            return false;
        }
    }

    private static (Dictionary<string, WeightInfo> Weights, Dictionary<string, object> Metadata) Map(IReadOnlyDictionary<string, SafetensorsTensor> tensors, Hunyuan3DConfig config)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        int imageLayers = 0;
        int doubleLayers = 0;
        int singleLayers = 0;
        int vaeLayers = 0;
        int patch = 0;
        int imageHidden = 0;
        int positions = 0;
        int Layers(Match m, int known) => Math.Max(known, int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture) + 1);
        foreach (var (key, tensor) in tensors)
        {
            string name;
            Shape? shape = null;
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
                        name = $"image.layers.{m.Groups[1].Value}." + m.Groups[2].Value switch
                        {
                            "attention.attention.query" => "attn.q." + m.Groups[3].Value,
                            "attention.attention.key" => "attn.k." + m.Groups[3].Value,
                            "attention.attention.value" => "attn.v." + m.Groups[3].Value,
                            "attention.output.dense" => "attn.o." + m.Groups[3].Value,
                            "mlp.weights_in" => "mlp.in." + m.Groups[3].Value,
                            "mlp.weights_out" => "mlp.out." + m.Groups[3].Value,
                            "norm1" => "ln1." + m.Groups[3].Value,
                            "norm2" => "ln2." + m.Groups[3].Value,
                            "layer_scale1" => "ls1",
                            "layer_scale2" => "ls2",
                            var other => throw new NotSupportedException($"Hunyuan3D: unexpected image encoder tensor '{other}' (the SwiGLU DINOv2 is supported)."),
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
            weights[name] = matrix || info.Type == DataType.F32 ? info.As(name, shape) : HfTransforms.ToF32(info, name, shape);
        }

        if (doubleLayers == 0 || vaeLayers == 0 || imageLayers == 0)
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

        if (!config.Flag("conditioner", "use_cls_token", true))
        {
            throw new NotSupportedException("Hunyuan3D: image encoders without the class token are not supported.");
        }

        const string A = FormatName + ".";
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [A + "image_size"] = imageSize,
            [A + "prepared_size"] = config.Int("image_processor", "size", 512),
            [A + "patch_size"] = patch,
            [A + "foreground_ratio"] = (float)(1.0 - double.Parse(config.Text("image_processor", "border_ratio") ?? "0.15", CultureInfo.InvariantCulture)),
            [A + "image.layer_count"] = imageLayers,
            [A + "image.hidden_size"] = imageHidden,
            [A + "image.head_count"] = config.Int("conditioner", "num_attention_heads", imageHidden / DinoHeadDim),
            [A + "image.eps"] = config.Float("conditioner", "layer_norm_eps", 1e-6f),
            [A + "dit.head_count"] = config.Int("model", "num_heads", 16),
            [A + "dit.double_layer_count"] = doubleLayers,
            [A + "dit.single_layer_count"] = singleLayers,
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
        return (weights, metadata);
    }

    [GeneratedRegex(@"^dit\.double_blocks\.(\d+)\.")]
    private static partial Regex DoubleBlock();

    [GeneratedRegex(@"^dit\.single_blocks\.(\d+)\.")]
    private static partial Regex SingleBlock();

    [GeneratedRegex(@"^vae\.transformer\.resblocks\.(\d+)\.")]
    private static partial Regex VaeBlock();

    [GeneratedRegex(@"^encoder\.layer\.(\d+)\.(.+)\.(weight|bias|lambda1)$")]
    private static partial Regex ImageLayer();
}
