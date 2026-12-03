using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.ThreeD;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// VGGT (Visual Geometry Grounded Transformer, canonical arch <c>vggt</c>; facebook/VGGT-1B) as a multi-view reconstruction model: a DINOv2 ViT-L/14 with
/// four registers embeds every view, then 24 pairs of frame (within a view) and global (over all views) attention blocks with 2-D rotary positions and q / k
/// layer norms run over the patch tokens plus a camera token and four register tokens per view (the first view's own tokens, the others share a second pair).
/// The camera head refines a 9-value pose encoding in four iterations (adaptive layer norm on the camera tokens, four blocks attending across views); two DPT
/// heads read the concatenated frame / global tokens of layers 4, 11, 17 and 23 and give a depth map and a world point map with confidences per pixel. Builds
/// <see cref="ReconstructionGraphs.Reconstruct"/> for the view count and image size in <see cref="AdapterOptions.Dimensions"/> (default 2 views of 518 x 518);
/// the activations (exp, inverse log, 1 + exp, the field of view's ReLU) run on the host. When the checkpoint has the tracking head (<c>track_head.*</c>), the
/// adapter dimension <see cref="ReconstructionGraphs.TrackingDimension"/> adds its DPT feature maps to that graph and <see cref="ReconstructionGraphs.TrackUpdate"/>
/// holds one step of its update transformer (see VggtAdapter.Tracking.cs).
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>vggt.*</c>): <c>patch_size</c>, <c>image_size</c> (the DINOv2 training side, 518), <c>hidden_size</c>, <c>head_count</c>,
/// <c>layer_count</c> (DINOv2 and alternating blocks alike), <c>register_count</c>, <c>rope_frequency</c>, <c>head.layers</c> ("4,11,17,23"),
/// <c>camera.iterations</c>, <c>camera.trunk_depth</c>, <c>camera.head_count</c>. Weights keep the authors' names, with
/// <c>aggregator.patch_embed.patch_embed.proj.weight</c> as [hidden, 3·patch²], <c>aggregator.patch_embed.pos_embed</c> [1 + grid², hidden],
/// <c>aggregator.patch_embed.cls_token</c> [1, hidden], <c>aggregator.patch_embed.register_tokens</c> [registers, hidden],
/// <c>aggregator.camera_token</c> [2, hidden], <c>aggregator.register_token</c> [2 · registers, hidden] and <c>camera_head.empty_pose_tokens</c> [1, 9].
/// </remarks>
internal sealed partial class VggtAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "vggt";

    /// <summary>The views the stored graph is built for when no dimension is given.</summary>
    public const int DefaultViews = 2;

    /// <summary>The most views one request may have (memory grows with the square of the views in the global attention).</summary>
    public const int MaxViews = 32;

    /// <inheritdoc/>
    public string Name => "VGGT";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int patch = src.Arch<int>("patch_size");
        int imageSize = src.Arch<int>("image_size");
        int views = (int)options.Dimensions.GetValueOrDefault(ReconstructionGraphs.ViewsDimension, DefaultViews);
        int height = (int)options.Dimensions.GetValueOrDefault(ReconstructionGraphs.HeightDimension, imageSize);
        int width = (int)options.Dimensions.GetValueOrDefault(ReconstructionGraphs.WidthDimension, imageSize);
        if (views < 1 || views > MaxViews)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"VGGT: {views} views is outside 1 to {MaxViews}.");
        }

        if (height < patch || width < patch || height % patch != 0 || width % patch != 0 || height > 4 * imageSize || width > 4 * imageSize)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"VGGT: the image size {width}x{height} must be multiples of {patch} up to {4 * imageSize}.");
        }

        bool tracking = HasTrackHead(src);
        bool trackFeatures = tracking && options.Dimensions.GetValueOrDefault(ReconstructionGraphs.TrackingDimension, 0) != 0;
        int queries = (int)options.Dimensions.GetValueOrDefault(ReconstructionGraphs.QueriesDimension, 1);
        if (queries < 1 || queries > MaxTrackQueries)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"VGGT: {queries} query points is outside 1 to {MaxTrackQueries}.");
        }

        var graph = BuildGraph(src, patch, views, height, width, trackFeatures);
        var graphs = new Dictionary<string, ComputeGraph> { [ReconstructionGraphs.Reconstruct] = graph };
        var encoderConfig = new List<(string, object)>
        {
            (ReconstructionGraphs.ViewsKey, views), (ReconstructionGraphs.HeightKey, height), (ReconstructionGraphs.WidthKey, width),
            (ReconstructionGraphs.MaxViewsKey, MaxViews),
        };
        if (tracking)
        {
            graphs[ReconstructionGraphs.TrackUpdate] = BuildTrackUpdate(src, views, queries);
            encoderConfig.AddRange([(ReconstructionGraphs.TrackIterationsKey, TrackIterations), (ReconstructionGraphs.TrackStrideKey, TrackStride),
                (ReconstructionGraphs.TrackChannelsKey, TrackChannels), (ReconstructionGraphs.TrackLevelsKey, TrackLevels),
                (ReconstructionGraphs.TrackRadiusKey, TrackRadius), (ReconstructionGraphs.MaxTrackQueriesKey, MaxTrackQueries)]);
        }

        var description = new ModelDescription
        {
            Kind = ModelKinds.ThreeDGeneration,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = ComponentConfig.Of((ReconstructionGraphs.PatchSizeKey, patch), (ReconstructionGraphs.ImageSizeKey, imageSize)),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.VisionEncoder,
                    Graphs = tracking ? [ReconstructionGraphs.Reconstruct, ReconstructionGraphs.TrackUpdate] : [ReconstructionGraphs.Reconstruct],
                    Config = ComponentConfig.Of([.. encoderConfig]),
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

    private sealed record Dims(int Views, int GridH, int GridW, int Specials, int Hidden, int Heads)
    {
        public int Patches => GridH * GridW;

        public int Rows => Specials + Patches;

        public int AllRows => Views * Rows;

        public int HeadDim => Hidden / Heads;
    }

    private static ComputeGraph BuildGraph(ModelSource src, int patch, int views, int height, int width, bool trackFeatures)
    {
        int hidden = src.Arch<int>("hidden_size");
        int heads = src.Arch<int>("head_count");
        int layers = src.Arch<int>("layer_count");
        int registers = src.Arch("register_count", 4);
        float ropeBase = src.Arch("rope_frequency", 100f);
        int[] headLayers = [.. src.Arch("head.layers", "4,11,17,23").Split(',').Select(int.Parse)];
        var d = new Dims(views, height / patch, width / patch, 1 + registers, hidden, heads);
        var b = new GraphBuilder(ReconstructionGraphs.Reconstruct, src.Weight);
        var patches = b.Input(ReconstructionGraphs.PatchesInput, InputRole.Media, DataType.F32, new Shape((long)views * d.Patches, 3 * patch * patch));

        Value tokens;
        using (b.Group("aggregator.patch_embed"))
        {
            tokens = Dinov2(b, patches, d, layers);
        }

        // The aggregator's tokens per view: camera token, registers, patches (the first view takes the first of each pair).
        var camera = b.Weight("aggregator.camera_token");
        var register = b.Weight("aggregator.register_token");
        var parts = new List<Value>();
        for (int v = 0; v < views; v++)
        {
            int pair = v == 0 ? 0 : 1;
            parts.Add(b.Slice(camera, 0, pair, 1));
            parts.Add(b.Slice(register, 0, (long)pair * registers, registers));
            parts.Add(b.Slice(tokens, 0, ((long)v * d.Rows) + d.Specials, d.Patches));
        }

        var x = b.Concat(0, [.. parts]);
        var (cos, sin) = RotaryTables(b, d, ropeBase);
        float scale = 1f / MathF.Sqrt(d.HeadDim);
        var cached = new Dictionary<int, Value>();
        for (int i = 0; i < layers; i++)
        {
            Value frame;
            using (b.Group($"aggregator.frame_blocks.{i}"))
            {
                frame = Block(b, x, $"aggregator.frame_blocks.{i}.", d.AllRows, heads, hidden, scale, 1e-5f, qkNorm: true, cos, sin, sequenceRows: d.Rows);
            }

            using (b.Group($"aggregator.global_blocks.{i}"))
            {
                x = Block(b, frame, $"aggregator.global_blocks.{i}.", d.AllRows, heads, hidden, scale, 1e-5f, qkNorm: true, cos, sin, sequenceRows: 0);
            }

            if (Array.IndexOf(headLayers, i) >= 0 || i == layers - 1)
            {
                cached[i] = b.Concat(1, frame, x);
            }
        }

        using (b.Group("camera_head"))
        {
            b.Output(ReconstructionGraphs.PoseOutput, CameraHead(b, src, cached[layers - 1], d));
        }

        var features = headLayers.Select(l => cached[l]).ToArray();
        using (b.Group("depth_head"))
        {
            b.Output(ReconstructionGraphs.DepthOutput, DptHead(b, "depth_head", features, d, height, width));
        }

        using (b.Group("point_head"))
        {
            b.Output(ReconstructionGraphs.PointsOutput, DptHead(b, "point_head", features, d, height, width));
        }

        if (trackFeatures)
        {
            using (b.Group(TrackPrefix + "feature_extractor"))
            {
                b.Output(ReconstructionGraphs.TrackFeaturesOutput, TrackFeatures(b, features, d, height, width));
            }
        }

        return b.Build();
    }

    // DINOv2 ViT with registers over each view (class token + position, registers, patches + position), its blocks attending within the view; returns
    // the final-norm tokens [views · (1 + registers + patches), hidden].
    private static Value Dinov2(GraphBuilder b, Value patches, Dims d, int layers)
    {
        const string p = "aggregator.patch_embed.";
        var x = b.Linear(patches, p + "patch_embed.proj.weight", p + "patch_embed.proj.bias");
        var table = b.Weight(p + "pos_embed");
        int trained = (int)Math.Round(Math.Sqrt(table.Shape[0].Fixed - 1));
        var cls = b.Add(b.Weight(p + "cls_token"), b.Slice(table, 0, 0, 1));
        var grid = ResamplePositions(b, b.Slice(table, 0, 1, (long)trained * trained), trained, d.GridH, d.GridW, d.Hidden);
        var regs = b.Weight(p + "register_tokens");
        var parts = new List<Value>();
        for (int v = 0; v < d.Views; v++)
        {
            parts.Add(cls);
            parts.Add(regs);
            parts.Add(b.Add(b.Slice(x, 0, (long)v * d.Patches, d.Patches), grid));
        }

        x = b.Concat(0, [.. parts]);
        float scale = 1f / MathF.Sqrt(d.HeadDim);
        for (int i = 0; i < layers; i++)
        {
            using var _ = b.Group($"{p}blocks.{i}");
            x = Block(b, x, $"{p}blocks.{i}.", d.AllRows, d.Heads, d.Hidden, scale, 1e-6f, qkNorm: false, null, null, sequenceRows: d.Rows);
        }

        return LayerNorm(b, x, p + "norm", 1e-6f);
    }

    // The learned [trained², hidden] patch table resized to the view's grid as DINOv2 does (bicubic, antialiased, exact output size): rows, then columns,
    // as products with the dense resampling weights.
    private static Value ResamplePositions(GraphBuilder b, Value table, int trained, int gridH, int gridW, int hidden)
    {
        if (gridH == trained && gridW == trained)
        {
            return table;
        }

        var wy = b.Constant($"pos_resample_y_{trained}_{gridH}", DataType.F32, new Shape(gridH, trained), Bytes(ImageResampling.AntialiasedBicubic(trained, gridH)));
        var wx = b.Constant($"pos_resample_x_{trained}_{gridW}", DataType.F32, new Shape(gridW, trained), Bytes(ImageResampling.AntialiasedBicubic(trained, gridW)));
        var t = b.Reshape(b.Contiguous(b.Permute(b.Reshape(table, trained, trained, hidden), 2, 1, 0)), (long)hidden * trained, trained);   // [C·x, y]
        t = b.MatMul(t, wy);                                                                                                               // [C·x, gh]
        t = b.Reshape(b.Contiguous(b.Permute(b.Reshape(t, hidden, trained, gridH), 0, 2, 1)), (long)hidden * gridH, trained);             // [C·gh, x]
        t = b.MatMul(t, wx);                                                                                                               // [C·gh, gw]
        return b.Reshape(b.Contiguous(b.Permute(b.Reshape(t, hidden, gridH, gridW), 1, 2, 0)), (long)gridH * gridW, hidden);
    }

    private static Value Block(GraphBuilder b, Value x, string p, int rows, int heads, int hidden, float scale, float eps, bool qkNorm, Value? cos, Value? sin,
        int sequenceRows)
    {
        int headDim = hidden / heads;
        var h = LayerNorm(b, x, p + "norm1", eps);
        var qkv = b.Linear(h, p + "attn.qkv.weight", p + "attn.qkv.bias");
        var q = b.Reshape(b.Contiguous(b.Slice(qkv, 1, 0, hidden)), rows, heads, headDim);
        var k = b.Reshape(b.Contiguous(b.Slice(qkv, 1, hidden, hidden)), rows, heads, headDim);
        var v = b.Reshape(b.Contiguous(b.Slice(qkv, 1, 2L * hidden, hidden)), rows, heads, headDim);
        if (qkNorm)
        {
            q = LayerNorm(b, q, p + "attn.q_norm", 1e-5f);
            k = LayerNorm(b, k, p + "attn.k_norm", 1e-5f);
        }

        if (cos is not null)
        {
            q = Rotate(b, q, cos, sin!, headDim);
            k = Rotate(b, k, cos, sin!, headDim);
        }

        var attributes = sequenceRows > 0 && sequenceRows < rows
            ? Attributes.From(("scale", scale), ("causal", false), ("sequence_rows", (long)sequenceRows), ("sequence_keys", (long)sequenceRows))
            : Attributes.From(("scale", scale), ("causal", false));
        var attn = b.Emit1("Attention", [q, k, v], attributes, $"{p}attn");
        var o = b.Linear(b.Reshape(attn, rows, hidden), p + "attn.proj.weight", p + "attn.proj.bias");
        x = b.Add(x, b.Mul(o, b.Weight(p + "ls1.gamma")), $"{p}attn_residual");
        h = LayerNorm(b, x, p + "norm2", eps);
        var mlp = b.Linear(b.Unary("Gelu", b.Linear(h, p + "mlp.fc1.weight", p + "mlp.fc1.bias")), p + "mlp.fc2.weight", p + "mlp.fc2.bias");
        return b.Add(x, b.Mul(mlp, b.Weight(p + "ls2.gamma")), $"{p}l_out");
    }

    private static Value LayerNorm(GraphBuilder b, Value x, string name, float eps)
        => b.Emit1("LayerNorm", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("eps", eps)));

    // [views · rows, 1, D] tables: the first half of each head rotates with the patch row + 1, the second with the column + 1; the camera and register
    // tokens sit at (0, 0). Each half is [x1 | x2] → [-x2 | x1] (rotate_half), so that rotated = x · cos + swap(x) · sinSigned.
    private static (Value Cos, Value SinSigned) RotaryTables(GraphBuilder b, Dims d, float baseFrequency)
    {
        int headDim = d.HeadDim;
        int feature = headDim / 2;
        int quarter = feature / 2;
        var cos = new float[(long)d.AllRows * headDim];
        var sin = new float[(long)d.AllRows * headDim];
        for (int r = 0; r < d.AllRows; r++)
        {
            int t = r % d.Rows;
            int py = t < d.Specials ? 0 : ((t - d.Specials) / d.GridW) + 1;
            int px = t < d.Specials ? 0 : ((t - d.Specials) % d.GridW) + 1;
            for (int axis = 0; axis < 2; axis++)
            {
                int pos = axis == 0 ? py : px;
                for (int j = 0; j < quarter; j++)
                {
                    float inv = (float)(1.0 / Math.Pow(baseFrequency, (double)(2 * j) / feature));
                    float angle = pos * inv;
                    float cs = MathF.Cos(angle);
                    float sn = MathF.Sin(angle);
                    long index = ((long)r * headDim) + (axis * feature) + j;
                    cos[index] = cs;
                    cos[index + quarter] = cs;
                    sin[index] = -sn;
                    sin[index + quarter] = sn;
                }
            }
        }

        var shape = new Shape(d.AllRows, 1, headDim);
        return (b.Constant("rope_cos", DataType.F32, shape, Bytes(cos)), b.Constant("rope_sin", DataType.F32, shape, Bytes(sin)));
    }

    private static Value Rotate(GraphBuilder b, Value x, Value cos, Value sinSigned, int headDim)
    {
        int f = headDim / 2;
        int q = f / 2;
        var swapped = b.Concat(2, b.Slice(x, 2, q, q), b.Slice(x, 2, 0, q), b.Slice(x, 2, f + q, q), b.Slice(x, 2, f, q));
        return b.Add(b.Mul(x, cos), b.Mul(swapped, sinSigned));
    }

    // The camera head: the camera tokens of the last layer, normalized, refined over the iterations; each iteration embeds the previous encoding (the learned
    // empty one first), modulates the normalized tokens with it (shift, scale, gate), runs the trunk blocks across views and adds the branch's delta.
    private static Value CameraHead(GraphBuilder b, ModelSource src, Value last, Dims d)
    {
        const string p = "camera_head.";
        int iterations = src.Arch("camera.iterations", 4);
        int depth = src.Arch("camera.trunk_depth", 4);
        int heads = src.Arch("camera.head_count", 16);
        int width = 2 * d.Hidden;
        var rows = new Value[d.Views];
        for (int v = 0; v < d.Views; v++)
        {
            rows[v] = b.Slice(last, 0, (long)v * d.Rows, 1);
        }

        var tokens = LayerNorm(b, d.Views == 1 ? rows[0] : b.Concat(0, rows), p + "token_norm", 1e-5f);
        var ones = b.Constant("adaln_ones", DataType.F32, new Shape(width), Bytes(Enumerable.Repeat(1f, width).ToArray()));
        var zeros = b.Constant("adaln_zeros", DataType.F32, new Shape(width), new byte[width * 4]);
        var normalized = b.Emit1("LayerNorm", [tokens, ones, zeros], Attributes.From(("eps", 1e-6f)));
        var empty = b.Weight(p + "empty_pose_tokens");
        Value? encoding = null;
        float scale = 1f / MathF.Sqrt(width / heads);
        for (int it = 0; it < iterations; it++)
        {
            using var _ = b.Group($"{p}iteration.{it}");
            var input = encoding ?? (d.Views == 1 ? empty : b.Concat(0, [.. Enumerable.Repeat(empty, d.Views)]));
            var embedded = b.Linear(input, p + "embed_pose.weight", p + "embed_pose.bias");
            var modulation = b.Linear(b.Silu(embedded), p + "poseLN_modulation.1.weight", p + "poseLN_modulation.1.bias");
            var shift = b.Slice(modulation, 1, 0, width);
            var scaleShift = b.Scale(b.Slice(modulation, 1, width, width), 1f, 1f);
            var gate = b.Slice(modulation, 1, 2L * width, width);
            var y = b.Add(b.Mul(gate, b.Add(b.Mul(normalized, scaleShift), shift)), tokens);
            for (int i = 0; i < depth; i++)
            {
                y = Block(b, y, $"{p}trunk.{i}.", d.Views, heads, width, scale, 1e-5f, qkNorm: false, null, null, sequenceRows: 0);
            }

            var h = LayerNorm(b, y, p + "trunk_norm", 1e-5f);
            var delta = b.Linear(b.Unary("Gelu", b.Linear(h, p + "pose_branch.fc1.weight", p + "pose_branch.fc1.bias")), p + "pose_branch.fc2.weight",
                p + "pose_branch.fc2.bias");
            encoding = encoding is null ? delta : b.Add(encoding, delta);
        }

        return encoding!;
    }

    // A DPT head on the tapped layers' patch tokens: per level layer norm, 1x1 projection, UV position embedding, resize (4x, 2x, 1x, 1/2x), 3x3 to the feature
    // width; fusion from the coarsest level up; 3x3, resize to the image, position embedding, 3x3 + ReLU + 1x1. Returns [views, channels, H, W].
    private static Value DptHead(GraphBuilder b, string p, Value[] features, Dims d, int height, int width)
        => DptHead(b, p, features, d, height, width, positions: true, featureOnly: false);

    // featureOnly (the track head's feature extractor): output_conv1 keeps the feature width and the result is resized to half the image, without the
    // position embeddings (positions false) and the final convolutions.
    private static Value DptHead(GraphBuilder b, string p, Value[] features, Dims d, int height, int width, bool positions, bool featureOnly)
    {
        int c = 2 * d.Hidden;
        float aspect = (float)width / height;
        var maps = new Value[4];
        var sizes = new (int H, int W)[4];
        for (int s = 0; s < 4; s++)
        {
            using var _ = b.Group($"{p}.reassemble.{s}");
            var patchRows = b.Slice(b.Reshape(features[s], d.Views, d.Rows, c), 1, d.Specials, d.Patches);
            var normed = LayerNorm(b, patchRows, p + ".norm", 1e-5f);
            var map = b.Reshape(b.Contiguous(b.Permute(normed, 0, 2, 1)), d.Views, c, d.GridH, d.GridW);
            map = Conv(b, map, $"{p}.projects.{s}", 1, 0);
            int channels = (int)b.Weight($"{p}.projects.{s}.weight").Shape[0].Fixed;
            if (positions)
            {
                map = AddPositionEmbedding(b, map, channels, d.GridH, d.GridW, aspect);
            }

            switch (s)
            {
                case 0:
                    map = ConvTranspose(b, map, $"{p}.resize_layers.{s}", 4);
                    sizes[s] = (d.GridH * 4, d.GridW * 4);
                    break;
                case 1:
                    map = ConvTranspose(b, map, $"{p}.resize_layers.{s}", 2);
                    sizes[s] = (d.GridH * 2, d.GridW * 2);
                    break;
                case 2:
                    sizes[s] = (d.GridH, d.GridW);
                    break;
                default:
                    map = Conv(b, map, $"{p}.resize_layers.{s}", 2, 1);
                    sizes[s] = (((d.GridH - 1) / 2) + 1, ((d.GridW - 1) / 2) + 1);
                    break;
            }

            maps[s] = b.Emit1("Conv", [map, b.Weight($"{p}.scratch.layer{s + 1}_rn.weight")], Attributes.From(("pads", new long[] { 1, 1, 1, 1 })));
        }

        Value fused;
        using (b.Group($"{p}.fusion"))
        {
            var level = Fusion(b, $"{p}.scratch.refinenet4", maps[3], null, sizes[2]);
            level = Fusion(b, $"{p}.scratch.refinenet3", level, maps[2], sizes[1]);
            level = Fusion(b, $"{p}.scratch.refinenet2", level, maps[1], sizes[0]);
            fused = Fusion(b, $"{p}.scratch.refinenet1", level, maps[0], (sizes[0].H * 2, sizes[0].W * 2));
        }

        using (b.Group($"{p}.output"))
        {
            int half = (int)b.Weight($"{p}.scratch.output_conv1.weight").Shape[0].Fixed;
            var y = Conv(b, fused, $"{p}.scratch.output_conv1", 1, 1);
            if (featureOnly)
            {
                return Resize(b, y, (height / 2, width / 2));
            }

            y = Resize(b, y, (height, width));
            y = AddPositionEmbedding(b, y, half, height, width, aspect);
            y = b.Unary("Relu", Conv(b, y, $"{p}.scratch.output_conv2.0", 1, 1));
            return Conv(b, y, $"{p}.scratch.output_conv2.2", 1, 0);
        }
    }

    // The DPT feature fusion block: lateral residual unit added to the top branch, a residual unit, bilinear resize (corners aligned) and a 1x1 convolution.
    private static Value Fusion(GraphBuilder b, string p, Value top, Value? lateral, (int H, int W) size)
    {
        var y = top;
        if (lateral is not null)
        {
            y = b.Add(y, ResidualUnit(b, lateral, p + ".resConfUnit1."));
        }

        y = ResidualUnit(b, y, p + ".resConfUnit2.");
        return Conv(b, Resize(b, y, size), p + ".out_conv", 1, 0);
    }

    // VGGT's residual unit applies an in-place ReLU to its input first, so the skip connection adds the rectified input.
    private static Value ResidualUnit(GraphBuilder b, Value x, string p)
    {
        var rectified = b.Unary("Relu", x);
        var y = Conv(b, rectified, p + "conv1", 1, 1);
        y = Conv(b, b.Unary("Relu", y), p + "conv2", 1, 1);
        return b.Add(y, rectified);
    }

    // The UV grid embedding of the heads: channels [sin(x·w) | cos(x·w) | sin(y·w) | cos(y·w)] with w = 100^(-j / (C / 4)), scaled by 0.1, on a grid
    // whose corners sit at ±(aspect, 1) / √(aspect² + 1) (times (n − 1) / n).
    private static Value AddPositionEmbedding(GraphBuilder b, Value x, int channels, int height, int width, float aspect)
    {
        const double ratio = 0.1;
        int quarter = channels / 4;
        int half = channels / 2;
        double diagonal = Math.Sqrt((aspect * (double)aspect) + 1);
        double[] Coordinates(int count, double span)
        {
            var values = new double[count];
            double end = span * (count - 1) / count;
            for (int i = 0; i < count; i++)
            {
                values[i] = count == 1 ? 0 : (float)(-end + (2 * end * i / (count - 1)));
            }

            return values;
        }

        var cx = Coordinates(width, aspect / diagonal);
        var cy = Coordinates(height, 1 / diagonal);
        var px = new float[half * width];
        var py = new float[half * height];
        for (int j = 0; j < quarter; j++)
        {
            double omega = 1.0 / Math.Pow(100.0, (double)j / quarter);
            for (int i = 0; i < width; i++)
            {
                double a = cx[i] * omega;
                px[(j * width) + i] = (float)(Math.Sin(a) * ratio);
                px[((quarter + j) * width) + i] = (float)(Math.Cos(a) * ratio);
            }

            for (int i = 0; i < height; i++)
            {
                double a = cy[i] * omega;
                py[(j * height) + i] = (float)(Math.Sin(a) * ratio);
                py[((quarter + j) * height) + i] = (float)(Math.Cos(a) * ratio);
            }
        }

        var xs = b.Constant("pos_x", DataType.F32, new Shape(1, half, 1, width), Bytes(px));
        var ys = b.Constant("pos_y", DataType.F32, new Shape(1, half, height, 1), Bytes(py));
        var first = b.Add(b.Contiguous(b.Slice(x, 1, 0, half)), xs);
        var second = b.Add(b.Contiguous(b.Slice(x, 1, half, half)), ys);
        return b.Concat(1, first, second);
    }

    private static Value Conv(GraphBuilder b, Value x, string name, int stride, int pad)
        => b.Emit1("Conv", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")],
            Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad })));

    private static Value ConvTranspose(GraphBuilder b, Value x, string name, int stride)
        => b.Emit1("ConvTranspose", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")],
            Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { 0, 0, 0, 0 })));

    private static Value Resize(GraphBuilder b, Value x, (int H, int W) size)
        => b.Emit1("Resize", [x], Attributes.From(("size", new long[] { size.H, size.W }), ("mode", "linear"), ("coord", "align_corners")));

    private static byte[] Bytes(float[] values)
    {
        var bytes = new byte[values.Length * 4];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }
}
