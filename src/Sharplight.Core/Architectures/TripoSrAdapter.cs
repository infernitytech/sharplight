using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.ThreeD;

namespace Sharplight.Architectures;

/// <summary>
/// TripoSR (canonical arch <c>triposr</c>, Stability AI / Tripo AI's single-image 3D reconstruction): a DINO ViT encodes the 512 px image into 1025 tokens,
/// a transformer over 3·32² learned triplane tokens (self-attention, cross-attention to the image tokens, GEGLU feed-forward) refines them, a 2×2 transposed
/// convolution upsamples them to three 64² feature planes, and a SiLU MLP decodes a point's concatenated plane features into density and colour. Builds
/// <see cref="TriplaneGraphs.Triplane"/>, <see cref="TriplaneGraphs.Density"/> (for the grid resolution in <see cref="AdapterOptions.Dimensions"/>
/// <see cref="TriplaneGraphs.ResolutionDimension"/>, default 256) and <see cref="TriplaneGraphs.Points"/>; the model kind is
/// <see cref="ModelKinds.ThreeDGeneration"/>, run by the triplane mesh generator (marching cubes on the host).
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>triposr.*</c>): <c>image_size</c>, <c>patch_size</c>, <c>vit.{layer_count,hidden_size,head_count,eps}</c>,
/// <c>backbone.{layer_count,head_count,head_dim,groups}</c>, <c>plane_size</c> (token planes' side), <c>plane_channels</c> (upsampled planes' channels),
/// <c>nerf.layer_count</c> (linear layers), <c>radius</c>, <c>density_bias</c>, <c>threshold</c>, <c>foreground_ratio</c>.
/// Weights: <c>vit.patch_embed.{weight [hidden, 3·patch²], bias}</c>, <c>vit.cls_token</c> [1, hidden], <c>vit.position_embedding</c> [1 + grid², hidden]
/// (already resampled to the grid), <c>vit.layers.{i}.{ln1,ln2,attn.q,attn.k,attn.v,attn.o,mlp.fc1,mlp.fc2}</c>, <c>vit.norm</c>; <c>triplane.tokens</c>
/// [channels, 3·plane²] (the learned planes as transformer columns), <c>backbone.{norm,proj_in,proj_out}</c> and <c>backbone.transformer_blocks.{i}.*</c>
/// with the diffusers names; <c>upsample.{weight [channels, C, 2, 2], bias}</c>; <c>nerf.layers.{n}.{weight,bias}</c> and the first layer's weight split
/// by plane as <c>nerf.layers.0.{xy,xz,yz}</c> [width, C].
/// </remarks>
internal sealed class TripoSrAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "triposr";

    /// <summary>The grid resolution the density graph is built for when no dimension is given (TripoSR's default).</summary>
    public const int DefaultResolution = 256;

    /// <summary>Grid points per density pass at most (S·R² rows).</summary>
    public const int MaxDensityRows = 1 << 20;

    /// <summary>Points per pass of the point graph.</summary>
    public const int PointRows = 16384;

    /// <inheritdoc/>
    public string Name => "TripoSR";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <summary>Grid slices per density pass at resolution <paramref name="resolution"/>.</summary>
    /// <param name="resolution">The grid resolution.</param>
    public static int SlicesPerPass(int resolution) => Math.Clamp(MaxDensityRows / (resolution * resolution), 1, resolution);

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int imageSize = src.Arch<int>("image_size");
        int patch = src.Arch<int>("patch_size");
        int resolution = (int)options.Dimensions.GetValueOrDefault(TriplaneGraphs.ResolutionDimension, DefaultResolution);
        if (resolution < 8 || resolution > 1024)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"TripoSR: grid resolution {resolution} is outside 8 to 1024.");
        }

        var graphs = new Dictionary<string, ComputeGraph>
        {
            [TriplaneGraphs.Triplane] = BuildTriplane(src, imageSize, patch),
            [TriplaneGraphs.Density] = BuildDensity(src, resolution),
            [TriplaneGraphs.Points] = BuildPoints(src),
        };
        var description = new ModelDescription
        {
            Kind = ModelKinds.ThreeDGeneration,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = ComponentConfig.Of((TriplaneGraphs.ImageSizeKey, imageSize), (TriplaneGraphs.PatchSizeKey, patch),
                        (TriplaneGraphs.ForegroundRatioKey, src.Arch("foreground_ratio", 0.85f))),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = [TriplaneGraphs.Triplane],
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Decoder,
                    Graphs = [TriplaneGraphs.Density, TriplaneGraphs.Points],
                    Config = ComponentConfig.Of((TriplaneGraphs.RadiusKey, src.Arch("radius", 0.87f)), (TriplaneGraphs.DensityBiasKey, src.Arch("density_bias", -1f)),
                        (TriplaneGraphs.ThresholdKey, src.Arch("threshold", 25f)), (TriplaneGraphs.ResolutionKey, resolution)),
                },
            ],
        };
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = graphs,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }

    private static ComputeGraph BuildTriplane(ModelSource src, int imageSize, int patch)
    {
        int vitLayers = src.Arch<int>("vit.layer_count");
        int hidden = src.Arch<int>("vit.hidden_size");
        int vitHeads = src.Arch<int>("vit.head_count");
        float vitEps = src.Arch("vit.eps", 1e-12f);
        int blocks = src.Arch<int>("backbone.layer_count");
        int heads = src.Arch<int>("backbone.head_count");
        int headDim = src.Arch<int>("backbone.head_dim");
        int groups = src.Arch("backbone.groups", 32);
        int plane = src.Arch<int>("plane_size");
        int grid = imageSize / patch;
        int imageRows = (grid * grid) + 1;
        var b = new GraphBuilder(TriplaneGraphs.Triplane, src.Weight);
        var patches = b.Input(TriplaneGraphs.PatchesInput, InputRole.Media, DataType.F32, new Shape(grid * grid, 3 * patch * patch));

        Value image;
        using (b.Group("vit"))
        {
            var x = b.Linear(patches, "vit.patch_embed.weight", "vit.patch_embed.bias");
            x = b.Concat(0, b.Weight("vit.cls_token"), x);
            x = b.Add(x, b.Weight("vit.position_embedding"));
            int vitHeadDim = hidden / vitHeads;
            for (int i = 0; i < vitLayers; i++)
            {
                string p = $"vit.layers.{i}.";
                using var _ = b.Group(p.TrimEnd('.'));
                var h = LayerNorm(b, x, p + "ln1", vitEps);
                var q = b.Reshape(b.Linear(h, p + "attn.q.weight", p + "attn.q.bias"), imageRows, vitHeads, vitHeadDim);
                var k = b.Reshape(b.Linear(h, p + "attn.k.weight", p + "attn.k.bias"), imageRows, vitHeads, vitHeadDim);
                var v = b.Reshape(b.Linear(h, p + "attn.v.weight", p + "attn.v.bias"), imageRows, vitHeads, vitHeadDim);
                var a = b.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(vitHeadDim)), ("causal", false)));
                x = b.Add(x, b.Linear(b.Reshape(a, imageRows, hidden), p + "attn.o.weight", p + "attn.o.bias"));
                h = LayerNorm(b, x, p + "ln2", vitEps);
                x = b.Add(x, b.Linear(b.Unary("Gelu", b.Linear(h, p + "mlp.fc1.weight", p + "mlp.fc1.bias")), p + "mlp.fc2.weight", p + "mlp.fc2.bias"));
            }

            image = LayerNorm(b, x, "vit.norm", vitEps);
        }

        var tokens = b.Weight("triplane.tokens");
        long channels = tokens.Shape[0].Fixed;
        long columns = tokens.Shape[1].Fixed;
        int inner = heads * headDim;
        Value y;
        using (b.Group("backbone"))
        {
            var n = b.Emit1("GroupNorm", [b.Reshape(tokens, 1, channels, columns), b.Weight("backbone.norm.weight"), b.Weight("backbone.norm.bias")],
                Attributes.From(("groups", (long)groups), ("eps", 1e-6f)));
            var h = b.Linear(b.Contiguous(b.Permute(b.Reshape(n, channels, columns), 1, 0)), "backbone.proj_in.weight", "backbone.proj_in.bias");
            for (int i = 0; i < blocks; i++)
            {
                string p = $"backbone.transformer_blocks.{i}.";
                using var _ = b.Group(p.TrimEnd('.'));
                h = b.Add(h, AttentionBlock(b, LayerNorm(b, h, p + "norm1", 1e-5f), null, p + "attn1.", columns, heads, headDim));
                h = b.Add(h, AttentionBlock(b, LayerNorm(b, h, p + "norm2", 1e-5f), image, p + "attn2.", columns, heads, headDim));
                var f = b.Linear(LayerNorm(b, h, p + "norm3", 1e-5f), p + "ff.net.0.proj.weight", p + "ff.net.0.proj.bias");
                long half = f.Shape[1].Fixed / 2;
                var gated = b.Mul(b.Slice(f, 1, 0, half), b.Unary("Gelu", b.Slice(f, 1, half, half)));
                h = b.Add(h, b.Linear(gated, p + "ff.net.2.weight", p + "ff.net.2.bias"));
            }

            h = b.Linear(h, "backbone.proj_out.weight", "backbone.proj_out.bias");
            if (inner != channels)
            {
                throw new InvalidDataException($"TripoSR: the backbone's width {inner} differs from the triplane channels {channels}.");
            }

            y = b.Add(b.Contiguous(b.Permute(h, 1, 0)), tokens);
        }

        using (b.Group("upsample"))
        {
            var planes = b.Contiguous(b.Permute(b.Reshape(y, channels, 3, plane, plane), 1, 0, 2, 3));
            var up = b.Emit1("ConvTranspose", [planes, b.Weight("upsample.weight"), b.Weight("upsample.bias")],
                Attributes.From(("strides", new long[] { 2, 2 }), ("pads", new long[] { 0, 0, 0, 0 })));
            b.Output(TriplaneGraphs.TriplanesOutput, up);
        }

        return b.Build();
    }

    // Multi-head attention without q / k / v biases (diffusers' Attention): self-attention when context is null, else cross-attention to it.
    private static Value AttentionBlock(GraphBuilder b, Value x, Value? context, string p, long rows, int heads, int headDim)
    {
        var kv = context ?? x;
        long keys = kv.Shape[0].Fixed;
        var q = b.Reshape(b.Linear(x, p + "to_q.weight"), rows, heads, headDim);
        var k = b.Reshape(b.Linear(kv, p + "to_k.weight"), keys, heads, headDim);
        var v = b.Reshape(b.Linear(kv, p + "to_v.weight"), keys, heads, headDim);
        var a = b.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(headDim)), ("causal", false)));
        return b.Linear(b.Reshape(a, rows, (long)heads * headDim), p + "to_out.0.weight", p + "to_out.0.bias");
    }

    // The first decoder layer is linear in the concatenated plane features, so on a grid it splits into per-plane terms that broadcast over the third axis:
    // h[s, j, k] = W_xy · xy[s, j] + W_xz · xz[s, k] + W_yz · yz[j, k] + b.
    private static ComputeGraph BuildDensity(ModelSource src, int resolution)
    {
        int layers = src.Arch<int>("nerf.layer_count");
        int c = src.Arch<int>("plane_channels");
        int slices = SlicesPerPass(resolution);
        var b = new GraphBuilder(TriplaneGraphs.Density, src.Weight);
        var xy = b.Input(TriplaneGraphs.XyInput, InputRole.Other, DataType.F32, new Shape(slices, resolution, c));
        var xz = b.Input(TriplaneGraphs.XzInput, InputRole.Other, DataType.F32, new Shape(slices, resolution, c));
        var yz = b.Input(TriplaneGraphs.YzInput, InputRole.Other, DataType.F32, new Shape(resolution, resolution, c));
        var w = b.Weight("nerf.layers.0.xy");
        long width = w.Shape[0].Fixed;
        var a = b.Reshape(b.Linear(xy, "nerf.layers.0.xy"), slices, resolution, 1, width);
        var z = b.Reshape(b.Linear(xz, "nerf.layers.0.xz"), slices, 1, resolution, width);
        var p = b.Reshape(b.Linear(yz, "nerf.layers.0.yz", "nerf.layers.0.bias"), 1, resolution, resolution, width);
        var h = b.Reshape(b.Add(b.Add(a, z), p), (long)slices * resolution * resolution, width);
        var y = Mlp(b, h, layers, first: 1);
        b.Output(TriplaneGraphs.DensityOutput, b.Contiguous(b.Slice(y, 1, 0, 1)));
        return b.Build();
    }

    private static ComputeGraph BuildPoints(ModelSource src)
    {
        int layers = src.Arch<int>("nerf.layer_count");
        int c = src.Arch<int>("plane_channels");
        var b = new GraphBuilder(TriplaneGraphs.Points, src.Weight);
        var features = b.Input(TriplaneGraphs.FeaturesInput, InputRole.Other, DataType.F32, new Shape(PointRows, 3 * c));
        b.Output(TriplaneGraphs.DecoderOutput, Mlp(b, b.Linear(features, "nerf.layers.0.weight", "nerf.layers.0.bias"), layers, first: 1));
        return b.Build();
    }

    // SiLU before every linear layer from `first` on (the decoder's activations sit between its linear layers, none after the last).
    private static Value Mlp(GraphBuilder b, Value h, int layers, int first)
    {
        for (int n = first; n < layers; n++)
        {
            h = b.Linear(b.Unary("Silu", h), $"nerf.layers.{n}.weight", $"nerf.layers.{n}.bias");
        }

        return h;
    }

    private static Value LayerNorm(GraphBuilder b, Value x, string name, float eps)
        => b.Emit1("LayerNorm", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("eps", eps)));
}
