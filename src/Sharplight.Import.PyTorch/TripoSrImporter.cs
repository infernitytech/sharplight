using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Import.PyTorch;

/// <summary>
/// Importer for TripoSR checkpoints (<c>stabilityai/TripoSR</c>: <c>model.ckpt</c>, a PyTorch state dict read with the restricted unpickler, and its
/// <c>config.yaml</c>) → canonical <c>triposr</c> (documented on <c>TripoSrAdapter</c>). The sizes come from the tensors; the renderer's radius and density
/// bias and the backbone's head layout from <c>config.yaml</c> when present (TripoSR's values otherwise). The DINO position table of the 224 px training
/// grid is resampled to the 512 px input as transformers 4.35 (TripoSR's pinned version) does it: bicubic with the scale factor (grid + 0.1) / 14.
/// </summary>
public sealed partial class TripoSrImporter : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "triposr";

    private const string CheckpointName = "model.ckpt";
    private const string ConfigName = "config.yaml";
    private const int DefaultImageSize = 512;
    private const int DinoHeadDim = 64;

    private readonly TorchCheckpointOptions _options;

    /// <summary>Creates the importer.</summary>
    /// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
    public TripoSrImporter(TorchCheckpointOptions? torch = null)
    {
        _options = TorchCheckpointOptions.CopyOf(torch);
        _options.StateDictKey = null;
    }

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 10;

    /// <inheritdoc/>
    /// <remarks>Recognizes what <see cref="CanOpen"/> accepts and reports its kind from the folder layout; nothing else is checked before the import.</remarks>
    public ModelInspection? Inspect(ModelInspectionSource source)
        => source.Path is { } path && CanOpen(path) ? new ModelInspection { Format = Format, Kind = ModelKinds.ThreeDGeneration, Support = SupportLevel.Supported } : null;

    /// <inheritdoc/>
    public bool CanOpen(string path)
    {
        path = CheckpointOf(path);
        if (!File.Exists(path) || !Path.GetExtension(path).Equals(".ckpt", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        try
        {
            using var file = TorchCheckpointFile.Open(path, _options);
            return file.Tensors.ContainsKey("tokenizer.embeddings") && file.Tensors.ContainsKey("image_tokenizer.model.embeddings.cls_token")
                && file.Tensors.ContainsKey("post_processor.upsample.weight");
        }
        catch (Exception e) when (e is InvalidDataException or UnsafePickleException or NotSupportedException or IOException)
        {
            return false;
        }
    }

    // A folder (the downloaded repository) holds the checkpoint as model.ckpt.
    private static string CheckpointOf(string path) => Directory.Exists(path) ? Path.Combine(path, CheckpointName) : path;

    /// <summary>Opens a TripoSR checkpoint.</summary>
    /// <param name="path">The <c>model.ckpt</c> file or the folder holding it (and <c>config.yaml</c>).</param>
    /// <returns>The canonical source; it owns the memory-mapped file.</returns>
    /// <exception cref="NotSupportedException">The file is not a TripoSR checkpoint, or its tensors are not float32.</exception>
    public ModelSource Open(string path)
    {
        string checkpoint = CheckpointOf(path);
        var config = ReadConfig(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(checkpoint))!, ConfigName));
        var file = TorchCheckpointFile.Open(checkpoint, _options);
        try
        {
            var raw = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
            foreach (var (key, entry) in file.Tensors)
            {
                if (entry.DType != TorchDType.Float32 || entry.Permutation is not null)
                {
                    throw new NotSupportedException($"{Path.GetFileName(checkpoint)}: tensor '{key}' is not a contiguous float32 tensor.");
                }

                raw[key] = new WeightInfo
                {
                    Name = key,
                    Type = DataType.F32,
                    Shape = new Shape(entry.Shape.Select(d => (Dim)d)),
                    Source = new TorchTensorSource(file, entry.FileOffset, entry.ByteLength),
                };
            }

            if (!raw.ContainsKey("tokenizer.embeddings") || !raw.ContainsKey("post_processor.upsample.weight"))
            {
                throw new NotSupportedException($"{Path.GetFileName(checkpoint)}: not a TripoSR checkpoint.");
            }

            var (weights, metadata) = Map(raw, config);
            metadata[CanonicalKeys.Architecture] = "triposr";
            metadata[CanonicalKeys.Name] = Path.GetFileName(Path.GetDirectoryName(Path.GetFullPath(checkpoint))) ?? "TripoSR";
            return new ModelSource
            {
                Format = FormatName,
                Architecture = "triposr",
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

    private static (Dictionary<string, WeightInfo> Weights, Dictionary<string, object> Metadata) Map(Dictionary<string, WeightInfo> raw, IReadOnlyDictionary<string, string> config)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        void Add(WeightInfo w) => weights[w.Name] = w;

        // DINO ViT.
        var patchWeight = raw["image_tokenizer.model.embeddings.patch_embeddings.projection.weight"];
        long hidden = patchWeight.Shape[0].Fixed;
        int patch = (int)patchWeight.Shape[3].Fixed;
        int imageSize = config.TryGetValue("cond_image_size", out var s) ? int.Parse(s, CultureInfo.InvariantCulture) : DefaultImageSize;
        int grid = imageSize / patch;
        Add(patchWeight.As("vit.patch_embed.weight", new Shape(hidden, patchWeight.Shape.Elements() / hidden)));
        Add(raw["image_tokenizer.model.embeddings.patch_embeddings.projection.bias"].As("vit.patch_embed.bias"));
        Add(raw["image_tokenizer.model.embeddings.cls_token"].As("vit.cls_token", new Shape(1, hidden)));
        Add(PositionEmbedding(raw["image_tokenizer.model.embeddings.position_embeddings"], hidden, grid));
        int vitLayers = 0;
        foreach (var (key, w) in raw)
        {
            var m = VitLayer().Match(key);
            if (!m.Success)
            {
                continue;
            }

            int layer = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            vitLayers = Math.Max(vitLayers, layer + 1);
            string name = m.Groups[2].Value switch
            {
                "attention.attention.query" => "attn.q",
                "attention.attention.key" => "attn.k",
                "attention.attention.value" => "attn.v",
                "attention.output.dense" => "attn.o",
                "intermediate.dense" => "mlp.fc1",
                "output.dense" => "mlp.fc2",
                "layernorm_before" => "ln1",
                "layernorm_after" => "ln2",
                var other => throw new NotSupportedException($"TripoSR: unexpected ViT tensor '{other}'."),
            };
            Add(w.As($"vit.layers.{layer}.{name}.{m.Groups[3].Value}"));
        }

        Add(raw["image_tokenizer.model.layernorm.weight"].As("vit.norm.weight"));
        Add(raw["image_tokenizer.model.layernorm.bias"].As("vit.norm.bias"));

        // Triplane tokens: [3, C, H, W] → [C, 3·H·W] (einops "Np Ct Hp Wp -> Ct (Np Hp Wp)").
        var embeddings = raw["tokenizer.embeddings"];
        long channels = embeddings.Shape[1].Fixed;
        int plane = (int)embeddings.Shape[2].Fixed;
        long columns = 3L * plane * plane;
        Add(WeightInfo.Derived("triplane.tokens", DataType.F32, new Shape(channels, columns), () =>
        {
            var values = Floats(embeddings);
            var result = new float[values.Length];
            long area = (long)plane * plane;
            for (long p = 0; p < 3; p++)
            {
                for (long c = 0; c < channels; c++)
                {
                    Array.Copy(values, ((p * channels) + c) * area, result, (c * columns) + (p * area), area);
                }
            }

            return Bytes(result);
        }));

        int blocks = 0;
        foreach (var (key, w) in raw)
        {
            if (key.StartsWith("backbone.", StringComparison.Ordinal))
            {
                Add(w.As(key));
                var m = BackboneBlock().Match(key);
                if (m.Success)
                {
                    blocks = Math.Max(blocks, int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture) + 1);
                }
            }
        }

        var upsample = raw["post_processor.upsample.weight"];
        Add(upsample.As("upsample.weight"));
        Add(raw["post_processor.upsample.bias"].As("upsample.bias"));
        long planeChannels = upsample.Shape[1].Fixed;

        // NeRF MLP: nn.Sequential with activations between the linear layers (decoder.layers.0, .2, ...).
        int nerfLayers = 0;
        while (raw.TryGetValue($"decoder.layers.{2 * nerfLayers}.weight", out var w))
        {
            Add(w.As($"nerf.layers.{nerfLayers}.weight"));
            Add(raw[$"decoder.layers.{2 * nerfLayers}.bias"].As($"nerf.layers.{nerfLayers}.bias"));
            nerfLayers++;
        }

        var first = raw["decoder.layers.0.weight"];
        long width = first.Shape[0].Fixed;
        if (first.Shape[1].Fixed != 3 * planeChannels)
        {
            throw new NotSupportedException($"TripoSR: the decoder takes {first.Shape[1].Fixed} features, expected the concatenation of three {planeChannels}-channel planes.");
        }

        string[] planes = ["xy", "xz", "yz"];
        for (int p = 0; p < 3; p++)
        {
            int offset = p;
            Add(WeightInfo.Derived($"nerf.layers.0.{planes[p]}", DataType.F32, new Shape(width, planeChannels), () =>
            {
                var values = Floats(first);
                var result = new float[width * planeChannels];
                for (long r = 0; r < width; r++)
                {
                    Array.Copy(values, (r * 3 * planeChannels) + (offset * planeChannels), result, r * planeChannels, planeChannels);
                }

                return Bytes(result);
            }));
        }

        int heads = Int(config, "num_attention_heads", 16);
        int headDim = Int(config, "attention_head_dim", (int)(channels / heads));
        string a = "triposr.";
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "image_size"] = imageSize,
            [a + "patch_size"] = patch,
            [a + "vit.layer_count"] = vitLayers,
            [a + "vit.hidden_size"] = (int)hidden,
            [a + "vit.head_count"] = (int)(hidden / DinoHeadDim),
            [a + "vit.eps"] = 1e-12f,
            [a + "backbone.layer_count"] = blocks,
            [a + "backbone.head_count"] = heads,
            [a + "backbone.head_dim"] = headDim,
            [a + "backbone.groups"] = Int(config, "norm_num_groups", 32),
            [a + "plane_size"] = plane,
            [a + "plane_channels"] = (int)planeChannels,
            [a + "nerf.layer_count"] = nerfLayers,
            [a + "radius"] = Float(config, "radius", 0.87f),
            [a + "density_bias"] = Float(config, "density_bias", -1f),
            [a + "threshold"] = 25f,
            [a + "foreground_ratio"] = 0.85f,
        };
        return (weights, metadata);
    }

    // [1, 1 + 14², hidden] → [1 + grid², hidden]: the class row is kept, the patch grid resampled with transformers 4.35's scale factor.
    private static WeightInfo PositionEmbedding(WeightInfo info, long hidden, int grid)
    {
        long rows = info.Shape.Elements() / hidden;
        int trained = (int)Math.Round(Math.Sqrt(rows - 1));
        if (((long)trained * trained) + 1 != rows)
        {
            throw new InvalidDataException($"{info.Name}: not a square position table.");
        }

        return WeightInfo.Derived("vit.position_embedding", DataType.F32, new Shape(1 + ((long)grid * grid), hidden), () =>
        {
            var values = Floats(info);
            int width = (int)hidden;
            var patches = grid == trained
                ? values.AsSpan(width).ToArray()
                : PositionGridResampling.ResizeGrid(values.AsSpan(width), trained, grid, width, antialias: false, sourcePerTarget: trained / (grid + 0.1));
            var all = new float[width + patches.Length];
            values.AsSpan(0, width).CopyTo(all);
            patches.CopyTo(all.AsSpan(width));
            return Bytes(all);
        });
    }

    private static float[] Floats(WeightInfo info)
    {
        using var pooled = info.ReadPooled();
        var values = new float[pooled.Length / 4];
        pooled.Span.CopyTo(MemoryMarshal.AsBytes(values.AsSpan()));
        return values;
    }

    private static byte[] Bytes(float[] values)
    {
        var bytes = new byte[values.Length * 4];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static int Int(IReadOnlyDictionary<string, string> config, string key, int fallback)
        => config.TryGetValue(key, out var v) && int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int i) ? i : fallback;

    private static float Float(IReadOnlyDictionary<string, string> config, string key, float fallback)
        => config.TryGetValue(key, out var v) && float.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out float f) ? f : fallback;

    // TripoSR's config.yaml is flat enough to read as "key: value" lines (the last occurrence of a key wins; interpolations such as ${...} are skipped).
    private static Dictionary<string, string> ReadConfig(string path)
    {
        var values = new Dictionary<string, string>(StringComparer.Ordinal);
        if (!File.Exists(path))
        {
            return values;
        }

        foreach (string line in File.ReadLines(path))
        {
            string text = line.Split('#')[0];
            int colon = text.IndexOf(':', StringComparison.Ordinal);
            if (colon <= 0)
            {
                continue;
            }

            string key = text[..colon].Trim();
            string value = text[(colon + 1)..].Trim().Trim('"');
            if (value.Length > 0 && !value.StartsWith("${", StringComparison.Ordinal))
            {
                values[key] = value;
            }
        }

        return values;
    }

    [GeneratedRegex(@"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex VitLayer();

    [GeneratedRegex(@"^backbone\.transformer_blocks\.(\d+)\.")]
    private static partial Regex BackboneBlock();
}
