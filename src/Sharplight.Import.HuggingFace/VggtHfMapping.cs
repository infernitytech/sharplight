using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// VGGT (<c>facebook/VGGT-1B</c>, <c>facebook/VGGT-1B-Commercial</c>; the repositories carry the authors' <c>PyTorchModelHubMixin</c> configuration, a
/// <c>config.json</c> with only <c>img_size</c> / <c>patch_size</c> / <c>embed_dim</c>, no <c>model_type</c>) → canonical <c>vggt</c> (documented on
/// <c>VggtAdapter</c>). The aggregator, the camera head, the depth and point heads and the tracking head (<c>track_head.*</c>, query-point tracks; its
/// <c>nn.MultiheadAttention</c> projections split into q / k / v) are mapped; DINOv2's unused mask token is not read.
/// </summary>
internal sealed class VggtHfMapping : IHfArchitectureMapping
{
    /// <summary>The model type the configuration is recognized as.</summary>
    public const string ModelType = "vggt";

    private const int Registers = 4;

    /// <inheritdoc/>
    public string Architecture => "vggt";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = [ModelType];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <summary>Whether <paramref name="config"/> is VGGT's hub-mixin configuration: exactly <c>embed_dim</c>, <c>img_size</c>, <c>patch_size</c> (and optional
    /// <c>enable_*</c> switches), no model type or architectures.</summary>
    /// <param name="config">The configuration.</param>
    public static bool IsConfig(HfConfig config)
    {
        var root = config.Root;
        if (root.ValueKind != System.Text.Json.JsonValueKind.Object || !root.TryGetProperty("embed_dim", out _) || !root.TryGetProperty("img_size", out _)
            || !root.TryGetProperty("patch_size", out _))
        {
            return false;
        }

        return root.EnumerateObject().All(p => p.Name is "embed_dim" or "img_size" or "patch_size" || p.Name.StartsWith("enable_", StringComparison.Ordinal));
    }

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if (c.Root.GetProperty("embed_dim").GetInt32() != 1024)
        {
            yield return "vggt: only the ViT-L aggregator (embed_dim 1024) of the released checkpoints is supported.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "patch_size"] = c.Root.GetProperty("patch_size").GetInt32(),
            [a + "image_size"] = c.Root.GetProperty("img_size").GetInt32(),
            [a + "hidden_size"] = c.Root.GetProperty("embed_dim").GetInt32(),
            [a + "head_count"] = 16,
            [a + "layer_count"] = 24,
            [a + "register_count"] = Registers,
            [a + "rope_frequency"] = 100f,
            [a + "head.layers"] = "4,11,17,23",
            [a + "camera.iterations"] = 4,
            [a + "camera.trunk_depth"] = 4,
            [a + "camera.head_count"] = 16,
        };
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        int hidden = c.Root.GetProperty("embed_dim").GetInt32();
        var collector = new HfWeightCollector();
        foreach (var (name, tensor) in tensors)
        {
            if (name == "aggregator.patch_embed.mask_token")
            {
                continue;
            }

            if (!name.StartsWith("aggregator.", StringComparison.Ordinal) && !name.StartsWith("camera_head.", StringComparison.Ordinal)
                && !name.StartsWith("depth_head.", StringComparison.Ordinal) && !name.StartsWith("point_head.", StringComparison.Ordinal)
                && !name.StartsWith("track_head.", StringComparison.Ordinal))
            {
                collector.AddUnmapped(name);
                continue;
            }

            var info = tensor.ToWeightInfo();
            long elements = info.Shape.Elements();
            switch (name)
            {
                case "aggregator.patch_embed.patch_embed.proj.weight":
                    collector.Add(WeightValues.ToF32(info, name, new Shape(info.Shape[0].Fixed, elements / info.Shape[0].Fixed)));
                    continue;
                case "aggregator.patch_embed.pos_embed":
                case "aggregator.patch_embed.cls_token":
                case "aggregator.patch_embed.register_tokens":
                case "aggregator.camera_token":
                case "aggregator.register_token":
                    // Tables the graph slices, adds or resamples by matrix products: f32 rows [n, hidden].
                    collector.Add(WeightValues.ToF32(info, name, new Shape(elements / hidden, hidden)));
                    continue;
                case "camera_head.empty_pose_tokens":
                    collector.Add(WeightValues.ToF32(info, name, new Shape(1, elements)));
                    continue;
                case "track_head.tracker.query_ref_token":
                    collector.Add(WeightValues.ToF32(info, name, new Shape(2, elements / 2)));
                    continue;
                case "track_head.tracker.updateformer.virual_tracks":
                    collector.Add(WeightValues.ToF32(info, name, new Shape(info.Shape[1].Fixed, info.Shape[3].Fixed)));
                    continue;
            }

            if (name.EndsWith(".in_proj_weight", StringComparison.Ordinal) || name.EndsWith(".in_proj_bias", StringComparison.Ordinal))
            {
                // nn.MultiheadAttention's packed q / k / v rows.
                bool bias = name.EndsWith("_bias", StringComparison.Ordinal);
                string module = name[..name.LastIndexOf('.')];
                long width = info.Shape[0].Fixed / 3;
                var packed = bias ? WeightValues.ToF32(info, name) : info;
                string[] parts = ["q_proj", "k_proj", "v_proj"];
                for (int i = 0; i < 3; i++)
                {
                    collector.Add(packed.RowSlice($"{module}.{parts[i]}.{(bias ? "bias" : "weight")}", i * width, width));
                }

                continue;
            }

            collector.Add(info.Shape.Rank == 1 ? WeightTransforms.Plain(info, name) : info.As(name));
        }

        collector.ThrowIfUnmapped(c.ModelType);
        return collector.Weights;
    }
}
