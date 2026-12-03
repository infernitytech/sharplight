using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Dense-prediction depth estimators on a vision transformer (canonical arch <c>dpt_depth</c>: Depth Anything, DPT): the backbone
/// (<see cref="ImageTowerGraph.Embed"/> + layer stack with intermediate taps), a reassemble stage that turns four tapped layers into feature maps of
/// different scales, a feature-fusion pyramid of residual convolution units and a convolutional head. Builds <see cref="WellKnown.DepthGraph"/> for a fixed
/// square input and describes the model as <see cref="ModelKinds.DepthEstimation"/>.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>dpt_depth.*</c>): the backbone as <see cref="ImageEncoderAdapter"/> under <c>backbone.</c> (<c>layer_count</c>, <c>hidden_size</c>, ..., <c>patch_size</c>,
/// <c>image_size</c>), <c>tap_layers</c> ("3,6,9,12": 1-based layers), <c>tap_norm</c> (default true: the taps pass the backbone's final norm, as in Depth Anything;
/// false for DPT), <c>neck.readout</c> (<c>ignore</c>, the default: the class row is dropped; <c>project</c>: DPT's readout, each patch row concatenated with the
/// class row through <c>neck.readout.{i}</c> (a [hidden, 2 hidden] linear layer) and a GELU), <c>neck.hidden_sizes</c> ("48,96,192,384"), <c>neck.factors</c> ("4,2,1,0.5": the scale of
/// each map relative to the patch grid), <c>fusion_hidden_size</c>, <c>head.hidden_size</c>. Weights: the backbone's under <c>backbone.</c>;
/// <c>neck.reassemble.{i}.{proj,resize}</c>, <c>neck.convs.{i}.weight</c> (no bias), <c>neck.fusion.{i}.{proj,res1.conv1,res1.conv2,res2.conv1,res2.conv2}</c>,
/// <c>head.{conv1,conv2,conv3}</c> (convolution weights [O, I, KH, KW], <c>resize</c> a transposed convolution for factors above 1). DPT variants: the fusion
/// convolutions' biases are optional; <c>head.proj</c> (3x3 + ReLU before the head, DPT on DINOv2); <c>neck.fusion_doubling</c> (DPT: every fusion stage
/// doubles its map and the next input is resized to it; default false: each stage resizes to the next input's size, as Depth Anything); <c>stem</c> "bit"
/// (DPT-hybrid: a BiT ResNet over the whole image, the input is one patch of the image size; <c>stem.depths</c>, <c>stem.hidden_sizes</c>,
/// <c>stem.groups</c>, <c>stem.taps</c> = how many of its stage outputs are the first neck inputs, the last stage's map is the ViT's patch rows through
/// <c>backbone.patch_embed</c>; weights <c>stem.embed.{conv,norm}</c>, <c>stem.stages.{s}.{k}.{conv1..3,norm1..3,down.conv,down.norm}</c>, convolutions
/// already standardized and without bias). Backbone layers with <c>attention.relative_bias_table</c> run BEiT's relative position bias. <c>backbone.type</c> "swinv2"
/// (DPT on Swin-v2, MiDaS 3.1): a <see cref="Swinv2Backbone"/> under <c>backbone.</c> (<c>backbone.embed_dim</c>, <c>depths</c>, <c>head_counts</c>, <c>window</c>,
/// <c>pretrained_windows</c>, <c>norm_eps</c>, <c>image_size</c>; <c>patch_size</c> 4) over the whole image, whose four stage maps are the neck inputs as they are
/// (only <c>neck.convs</c>, no reassemble stage, no readout).
/// </remarks>
internal sealed class DepthEstimationAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "dpt_depth";

    /// <inheritdoc/>
    public string Name => "Dense depth estimator";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int patch = src.Arch<int>("backbone.patch_size");
        int size = src.Arch<int>("backbone.image_size");
        var graph = BuildGraph(src, patch, size);
        // A convolutional stem reads the whole image: one "patch" of the input size is the image in CHW order.
        int inputPatch = src.Arch("stem", "") == "bit" || IsSwinv2(src) ? size : patch;
        var processor = JsonNode.Parse(src.Get<string>(CanonicalKeys.ImageProcessor))!;
        var description = new ModelDescription
        {
            Kind = ModelKinds.DepthEstimation,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = new Dictionary<string, JsonElement> { [ImageProcessor.ComponentKey] = ComponentConfig.Element(processor) },
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = [WellKnown.DepthGraph],
                    Config = ComponentConfig.Of(("patchSize", inputPatch), ("imageSize", size)),
                },
            ],
        };
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = new Dictionary<string, ComputeGraph> { [WellKnown.DepthGraph] = graph },
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }

    private static bool IsSwinv2(ModelSource src) => src.Arch("backbone.type", "vit") == "swinv2";

    private static int[] Ints(ModelSource src, string key) => [.. src.Arch<string>(key).Split(',').Select(int.Parse)];

    private static ComputeGraph BuildGraph(ModelSource src, int patch, int size)
    {
        int[] hidden = [.. src.Arch<string>("neck.hidden_sizes").Split(',').Select(int.Parse)];
        int count = hidden.Length;
        var features = new Value[count];
        var sizes = new (int H, int W)[count];
        var b = new GraphBuilder(WellKnown.DepthGraph, src.Weight);
        int grid = size / patch;
        if (IsSwinv2(src))
        {
            // DPT on Swin-v2 (MiDaS 3.1): the hierarchical stage maps go straight into neck.convs (no reassemble stage).
            var pixels = b.Reshape(b.Input("patches", InputRole.Media, DataType.F32, new Shape(1, 3 * size * size)), 1, 3, size, size);
            var swin = new Swinv2Backbone(b, new ConstantCache(b), "backbone.", src.Arch<int>("backbone.embed_dim"), Ints(src, "backbone.depths"),
                Ints(src, "backbone.head_counts"), src.Arch<int>("backbone.window"), Ints(src, "backbone.pretrained_windows"), src.Arch("backbone.norm_eps", 1e-5f));
            var maps = swin.Build(pixels, size, size);
            if (maps.Length != count)
            {
                throw new NotSupportedException($"dpt_depth: {maps.Length} Swin-v2 stages for {count} neck inputs.");
            }

            for (int i = 0; i < count; i++)
            {
                int side = size / 4 >> i;
                features[i] = b.Emit1("Conv", [maps[i], b.Weight($"neck.convs.{i}.weight")], Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));
                sizes[i] = (side, side);
            }

            return FusionAndHead(src, b, features, sizes, grid, patch);
        }

        var tower = new TowerOptions(src.Arch<int>("backbone.layer_count"), src.Arch<int>("backbone.hidden_size"), src.Arch<int>("backbone.attention.head_count"),
            src.Arch("backbone.norm_eps", 1e-6f), src.Arch("backbone.mlp.activation", "gelu"), "backbone.");
        var image = new ImageTowerOptions(tower, patch, size, src.Arch("backbone.register_count", 0), "cls");
        int[] taps = [.. src.Arch<string>("tap_layers").Split(',').Select(int.Parse)];
        double[] factors = [.. src.Arch<string>("neck.factors").Split(',').Select(v => double.Parse(v, System.Globalization.CultureInfo.InvariantCulture))];
        bool tapNorm = src.Arch("tap_norm", true);
        string readout = src.Arch("neck.readout", "ignore");
        if (readout is not ("ignore" or "project"))
        {
            throw new NotSupportedException($"dpt_depth: readout '{readout}' is not supported.");
        }

        bool bit = src.Arch("stem", "") == "bit";
        int stemTaps = 0;
        Value x;
        if (bit)
        {
            // DPT-hybrid: a BiT ResNet over the image; its first stages are the first neck inputs as they are, the last stage's map enters the ViT
            // through the 1x1 patch projection (patch_embed).
            var patches = b.Input("patches", InputRole.Media, DataType.F32, new Shape(1, 3 * size * size));
            var stages = BitStem(b, b.Reshape(patches, 1, 3, size, size), src, size, out var stageSizes);
            stemTaps = src.Arch("stem.taps", 2);
            for (int i = 0; i < stemTaps; i++)
            {
                features[i] = b.Emit1("Conv", [stages[i], b.Weight($"neck.convs.{i}.weight")], Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));
                sizes[i] = (stageSizes[i], stageSizes[i]);
            }

            int channels = src.Arch<string>("stem.hidden_sizes").Split(',').Select(int.Parse).Last();
            var last = b.Contiguous(b.Permute(b.Reshape(stages[^1], channels, grid * grid), 1, 0));
            x = ImageTowerGraph.Embed(b, last, image, out _);
        }
        else
        {
            var patches = b.Input("patches", InputRole.Media, DataType.F32, new Shape(grid * grid, 3 * patch * patch));
            x = ImageTowerGraph.Embed(b, patches, image, out _);
        }

        int rows = 1 + image.Registers + grid * grid;
        var tapped = new List<Value>();
        TowerBlocks.Layers(b, x, tower, rows, causal: false, tapped, taps);
        if (stemTaps + taps.Length != count)
        {
            throw new NotSupportedException($"dpt_depth: {stemTaps} stem taps and {taps.Length} layer taps for {count} neck inputs.");
        }

        for (int t = 0; t < taps.Length; t++)
        {
            int i = stemTaps + t;
            using var _ = b.Group($"neck.reassemble.{i}");
            var normed = tapNorm ? TowerBlocks.LayerNorm(b, tapped[t], "backbone.output_norm", tower.Eps) : tapped[t];
            var patchRows = b.Slice(normed, 0, rows - grid * grid, grid * grid);
            if (readout == "project")
            {
                var cls = b.Emit1("Expand", [b.Slice(normed, 0, 0, 1)], Attributes.From(("shape", new long[] { grid * grid, tower.Hidden })));
                patchRows = b.Unary("Gelu", b.Linear(b.Concat(1, patchRows, cls), $"neck.readout.{i}.weight", $"neck.readout.{i}.bias"));
            }

            var map = b.Reshape(b.Contiguous(b.Permute(patchRows, 1, 0)), 1, tower.Hidden, grid, grid);
            map = Conv(b, map, $"neck.reassemble.{i}.proj", 1, 0);
            double f = factors[i];
            if (f > 1)
            {
                int k = (int)f;
                map = b.Emit1("ConvTranspose", [map, b.Weight($"neck.reassemble.{i}.resize.weight"), b.Weight($"neck.reassemble.{i}.resize.bias")],
                    Attributes.From(("strides", new long[] { k, k }), ("pads", new long[] { 0, 0, 0, 0 })));
            }
            else if (f < 1)
            {
                int stride = (int)Math.Round(1 / f);
                map = Conv(b, map, $"neck.reassemble.{i}.resize", stride, 1);
            }

            sizes[i] = f > 1 ? (grid * (int)f, grid * (int)f) : f < 1 ? ((grid + 2 - 3) / (int)Math.Round(1 / f) + 1, (grid + 2 - 3) / (int)Math.Round(1 / f) + 1) : (grid, grid);
            features[i] = b.Emit1("Conv", [map, b.Weight($"neck.convs.{i}.weight")], Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));
        }

        return FusionAndHead(src, b, features, sizes, grid, patch);
    }

    private static ComputeGraph FusionAndHead(ModelSource src, GraphBuilder b, Value[] features, (int H, int W)[] sizes, int grid, int patch)
    {
        int count = features.Length;

        // Fusion runs from the smallest map up; each stage resizes its result to the next (larger) map, the last one doubles it.
        // neck.fusion_doubling (DPT): every stage doubles its result and the next map is resized to it; otherwise (Depth Anything) each stage
        // resizes its result to the next map's size. The two differ on odd patch grids.
        bool doubling = src.Arch("neck.fusion_doubling", false);
        Value? fused = null;
        var fusedSize = sizes[^1];
        for (int idx = 0; idx < count; idx++)
        {
            using var _ = b.Group($"neck.fusion.{idx}");
            string p = $"neck.fusion.{idx}.";
            var level = features[count - 1 - idx];
            var current = level;
            if (fused is not null)
            {
                var residual = sizes[count - 1 - idx] == fusedSize ? level : Resize(b, level, fusedSize, alignCorners: false);
                current = b.Add(fused, ResidualUnit(b, residual, p + "res1."));
            }

            current = ResidualUnit(b, current, p + "res2.");
            fusedSize = idx + 1 < count && !doubling ? sizes[count - 2 - idx] : (fusedSize.H * 2, fusedSize.W * 2);
            fused = Conv(b, Resize(b, current, fusedSize, alignCorners: true), p + "proj", 1, 0);
        }

        using (b.Group("head"))
        {
            // add_projection (DPT on DINOv2): a 3x3 convolution and ReLU before the head.
            var head = b.HasWeight("head.proj.weight") ? b.Unary("Relu", Conv(b, fused!, "head.proj", 1, 1)) : fused!;
            var depth = Conv(b, head, "head.conv1", 1, 1);
            depth = Resize(b, depth, doubling ? (fusedSize.H * 2, fusedSize.W * 2) : (grid * patch, grid * patch), alignCorners: true);
            depth = b.Unary("Relu", Conv(b, depth, "head.conv2", 1, 1));
            b.Output(WellKnown.DepthOutput, b.Unary("Relu", Conv(b, depth, "head.conv3", 1, 0)));
        }

        return b.Build();
    }

    private static Value ResidualUnit(GraphBuilder b, Value x, string p)
    {
        var y = Conv(b, b.Unary("Relu", x), p + "conv1", 1, 1);
        y = Conv(b, b.Unary("Relu", y), p + "conv2", 1, 1);
        return b.Add(y, x);
    }

    // The bias is optional (DPT on DINOv2 has bias-free fusion convolutions).
    private static Value Conv(GraphBuilder b, Value x, string name, int stride, int pad)
        => b.Emit1("Conv", b.TryWeight(name + ".bias") is { } bias ? [x, b.Weight(name + ".weight"), bias] : [x, b.Weight(name + ".weight")],
            Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad })));

    /// <summary>
    /// BiT (ResNet v2 with bottleneck blocks, transformers' <c>layer_type</c> "bottleneck"): convolutions with standardized weights (standardized at import,
    /// no bias) and TF "SAME" padding, group norm. Stem: 7x7 / 2 convolution, group norm + ReLU, 3x3 / 2 max pool; stage s block k:
    /// conv1 (1x1) → norm1 + ReLU → conv2 (3x3, stride 2 in the first block of stages after the first) → norm2 + ReLU → conv3 (1x1) → norm3, plus the
    /// shortcut (the first block: <c>down.conv</c> 1x1 with the block's stride and <c>down.norm</c>), then ReLU. Returns every stage's output.
    /// </summary>
    private static Value[] BitStem(GraphBuilder b, Value image, ModelSource src, int size, out int[] stageSizes)
    {
        int[] depths = [.. src.Arch<string>("stem.depths").Split(',').Select(int.Parse)];
        int groups = src.Arch("stem.groups", 32);
        float eps = src.Arch("stem.norm_eps", 1e-5f);
        var outputs = new Value[depths.Length];
        stageSizes = new int[depths.Length];
        using var _ = b.Group("stem");
        int side = size;
        var x = SameConv(b, image, "stem.embed.conv", 7, 2, ref side);
        x = b.Unary("Relu", GroupNorm(b, x, "stem.embed.norm", groups, eps));
        int poolPad = SamePadding(side, 3, 2);
        x = b.Emit1("Pool", [x], Attributes.From(("mode", "max"), ("kernel", new long[] { 3, 3 }), ("strides", new long[] { 2, 2 }),
            ("pads", new long[] { poolPad / 2, poolPad / 2, poolPad - poolPad / 2, poolPad - poolPad / 2 })));
        side = (side + poolPad - 3) / 2 + 1;
        for (int s = 0; s < depths.Length; s++)
        {
            for (int k = 0; k < depths[s]; k++)
            {
                string p = $"stem.stages.{s}.{k}.";
                int stride = s > 0 && k == 0 ? 2 : 1;
                int inner = side;
                var y = b.Unary("Relu", GroupNorm(b, SameConv(b, x, p + "conv1", 1, 1, ref inner), p + "norm1", groups, eps));
                y = b.Unary("Relu", GroupNorm(b, SameConv(b, y, p + "conv2", 3, stride, ref inner), p + "norm2", groups, eps));
                y = GroupNorm(b, SameConv(b, y, p + "conv3", 1, 1, ref inner), p + "norm3", groups, eps);
                var shortcut = x;
                if (b.HasWeight(p + "down.conv.weight"))
                {
                    int s2 = side;
                    shortcut = GroupNorm(b, SameConv(b, x, p + "down.conv", 1, stride, ref s2), p + "down.norm", groups, eps);
                }

                x = b.Unary("Relu", b.Add(y, shortcut));
                side = inner;
            }

            outputs[s] = x;
            stageSizes[s] = side;
        }

        return outputs;
    }

    // TF "SAME": total padding max((ceil(x / s) - 1) s + k - x, 0), the smaller half before.
    private static int SamePadding(int side, int kernel, int stride) => Math.Max(((side + stride - 1) / stride - 1) * stride + kernel - side, 0);

    private static Value SameConv(GraphBuilder b, Value x, string name, int kernel, int stride, ref int side)
    {
        int pad = SamePadding(side, kernel, stride);
        side = (side + pad - kernel) / stride + 1;
        return b.Emit1("Conv", [x, b.Weight(name + ".weight")],
            Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad / 2, pad / 2, pad - pad / 2, pad - pad / 2 })));
    }

    private static Value GroupNorm(GraphBuilder b, Value x, string name, int groups, float eps)
        => b.Emit1("GroupNorm", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("groups", (long)groups), ("eps", eps)));

    private static Value Resize(GraphBuilder b, Value x, (int H, int W) size, bool alignCorners)
        => b.Emit1("Resize", [x], Attributes.From(("size", new long[] { size.H, size.W }), ("mode", "linear"), ("coord", alignCorners ? "align_corners" : "half_pixel")));
}
