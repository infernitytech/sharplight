using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Mask2Former universal segmentation (canonical arch <c>mask2former</c>) as a semantic segmenter: a Swin (<see cref="SwinBackbone"/>), ResNet
/// (<see cref="ResNetBackbone"/>; <c>backbone.type</c> <c>resnet</c>, #790) or DiNAT backbone (<see cref="DinatBackbone"/>, <c>dinat</c>, #971), the pixel decoder
/// (1x1 projections with group norm of the three coarsest stages, a multi-scale deformable-attention encoder with sine positions and level embeddings, one FPN
/// level that adds the upsampled stride-8 map to the stride-4 stage, and the mask projection), and the masked-attention transformer decoder (learned queries;
/// each layer cross-attends to one level in turn, restricted to the pixels where the previous layer's mask is above 0.5, then self-attends and runs its MLP;
/// after every layer the mask head predicts masks as dot products of the queries' mask embeddings with the mask features). Builds
/// <see cref="WellKnown.SemanticSegmentGraph"/> for a fixed square input: the scores are transformers' <c>post_process_semantic_segmentation</c> before its
/// resize (the last layer's mask logits resampled to the input size, sigmoid, weighted by each query's class probabilities without the null class and summed
/// over the queries), so the task client's bilinear resize and arg-max give its label map. <see cref="WellKnown.SegmentQueriesGraph"/> (same input) returns the per-query
/// class logits and mask logits, from which <c>Sharplight.Vision.IUniversalSegmenter</c> does transformers' instance and panoptic post-processing on the host.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>mask2former.*</c>): <c>image_size</c>, <c>backbone.type</c> (<c>swin</c>, the default, <c>resnet</c> or <c>dinat</c>), for Swin <c>backbone.embed_dim</c>,
/// <c>backbone.depths</c>, <c>backbone.head_counts</c>, <c>backbone.window</c>, <c>backbone.norm_eps</c>, for ResNet <c>backbone.depths</c>, <c>backbone.bottleneck</c>,
/// <c>backbone.stride_in_first_conv</c> (transformers' <c>downsample_in_bottleneck</c>), for DiNAT <c>backbone.embed_dim</c>, <c>backbone.depths</c>,
/// <c>backbone.head_counts</c>, <c>backbone.kernel_size</c>, <c>backbone.dilations</c> (as <c>dinat.dilations</c>), <c>backbone.norm_eps</c>, <c>hidden_size</c> (feature size of the pixel decoder and the decoder, equal), <c>mask_feature_size</c>, <c>head_count</c>,
/// <c>pixel.layer_count</c>, <c>pixel.ffn_hidden_size</c>, <c>pixel.point_count</c>, <c>decoder.layer_count</c> (the masked-attention layers, transformers'
/// <c>decoder_layers</c> - 1), <c>decoder.ffn_hidden_size</c>, <c>query_count</c>, optional <c>resize.shortest_edge</c> / <c>resize.longest_edge</c> (an aspect-preserving
/// processor, #1863: with a Swin backbone they become the vision encoder config <c>aspectResize</c> of <c>Sharplight.Vision.AspectResize</c>; its adapter dimensions
/// <c>height</c> / <c>width</c> rebuild the graphs for that input size, the built ones keep the square <c>image_size</c>); canonical keys <see cref="CanonicalKeys.ClassifierLabels"/> (without the null class)
/// and <see cref="CanonicalKeys.ImageProcessor"/>. Weights: the backbone's under <c>backbone.</c>; <c>pixel.input_proj.{l}.{conv,norm}</c> (l = 0 is the coarsest
/// level), <c>pixel.level_embed</c> [3, D], <c>pixel.layers.{i}.{attn.sampling_offsets, attn.attention_weights, attn.value_proj, attn.output_proj, attn_norm, fc1, fc2,
/// ffn_norm}</c>, <c>pixel.lateral.0.{conv,norm}</c>, <c>pixel.output.0.{conv,norm}</c> (convolutions without bias), <c>pixel.mask_proj</c>; <c>decoder.query_embed</c>,
/// <c>decoder.query_feat</c> [Q, D], <c>decoder.level_embed</c> [3, D], <c>decoder.layers.{i}.{cross_attn.{q,k,v,o}, cross_norm, self_attn.{q,k,v,o}, self_norm, fc1, fc2,
/// ffn_norm}</c>, <c>decoder.norm</c>, <c>decoder.mask_embed.{0,1,2}</c>, <c>class_head</c> (K + 1 classes, the last one null).
/// <para>
/// OneFormer (canonical arch <c>oneformer</c>, #970) shares the backbone, the pixel decoder and the masked-attention decoder (keys under <c>oneformer.*</c>) and adds
/// the task token: a two-layer MLP (<c>task.mlp.{0,1}</c>) over the 77 CLIP token ids of "the task is {semantic|instance|panoptic}" (as floats, padding 0), normalized
/// by <c>decoder.norm</c> when <c>task_norm</c> is set. A query transformer (<c>query.layer_count</c> post-norm layers <c>query.layers.{i}.{self_attn, self_norm,
/// cross_attn, cross_norm, fc1, fc2, ffn_norm}</c>, final <c>query.norm</c>) turns the task token, repeated for Q - 1 queries with the first Q - 1 rows of
/// <c>decoder.query_embed</c> as positions, into object queries by cross-attending to the sine positions of the stride-4 map (keys plus the 1x1 projection
/// <c>query.input_proj</c> of the mask features); with the task token appended they are the decoder's initial queries (there is no <c>decoder.query_feat</c>).
/// The semantic graph bakes in the semantic token (<c>task.inputs.semantic</c>, comma-separated ids) and returns transformers' OneFormer
/// <c>post_process_semantic_segmentation</c> scores at the mask resolution (stride 4, no resize to the input size); <see cref="WellKnown.SegmentQueriesGraph"/>
/// takes the token ids as input <c>task</c> f32 [1, 77], the ids of each task are in the vision encoder's component config (<see cref="TaskInputsKey"/>).
/// </para>
/// </remarks>
internal sealed class Mask2FormerAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "mask2former";

    /// <summary>The canonical architecture id of OneFormer, built by this adapter too.</summary>
    public const string OneFormerArchitecture = "oneformer";

    /// <summary>
    /// Vision encoder component config of OneFormer: an object with the task names (<c>semantic</c>, <c>instance</c>, <c>panoptic</c>) as keys and their token
    /// ids (the <c>task</c> input of <see cref="WellKnown.SegmentQueriesGraph"/>) as values.
    /// </summary>
    public const string TaskInputsKey = "taskInputs";

    /// <summary>
    /// Vision encoder component config: how the host post-processes <see cref="WellKnown.SegmentQueriesGraph"/>, <c>mask2former</c> (the default) or
    /// <c>oneformer</c> (transformers' OneFormer processor: no resample to the input size first, instances as non-overlapping segments).
    /// </summary>
    public const string PostProcessingKey = "postProcessing";

    /// <summary>The OneFormer task names, in the order of the token ids stored at import.</summary>
    public static readonly string[] Tasks = ["semantic", "instance", "panoptic"];

    private const int Levels = 3;
    private const float NormEps = 1e-5f;

    /// <inheritdoc/>
    public string Name => "Mask2Former / OneFormer segmenter";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture, OneFormerArchitecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int size = src.Arch<int>("image_size");
        if (size % 32 != 0)
        {
            throw new NotSupportedException($"{src.Architecture}: the input size {size} is not a multiple of 32.");
        }

        int height = options.Dimensions.TryGetValue(Vision.AspectResize.HeightDimension, out long h) ? (int)h : size;
        int width = options.Dimensions.TryGetValue(Vision.AspectResize.WidthDimension, out long w) ? (int)w : size;
        bool swin = src.Arch("backbone.type", "swin") == "swin";
        if (height < 32 || width < 32 || (!swin && (height % 32 != 0 || width % 32 != 0)))
        {
            throw new NotSupportedException($"{src.Architecture}: the input size {height} x {width} is not supported ({(swin ? "at least 32" : "multiples of 32")}).");
        }

        var semantic = new Builder(src, size, height, width, WellKnown.SemanticSegmentGraph).Build();
        var queries = new Builder(src, size, height, width, WellKnown.SegmentQueriesGraph).Build();
        var labels = src.Get(CanonicalKeys.ClassifierLabels, Array.Empty<string>());
        var processor = JsonNode.Parse(src.Get<string>(CanonicalKeys.ImageProcessor))!;
        var encoderConfig = new Dictionary<string, JsonElement>(ComponentConfig.Of(("imageSize", size)), StringComparer.Ordinal);
        if (src.Architecture == OneFormerArchitecture)
        {
            encoderConfig[PostProcessingKey] = ComponentConfig.Element(OneFormerArchitecture);
            encoderConfig[TaskInputsKey] = ComponentConfig.Element(new JsonObject(Tasks.Select(t => KeyValuePair.Create(t, (JsonNode?)new JsonArray([.. TaskIds(src, t).Select(i => (JsonNode?)i)])))));
        }

        if (swin && src.Arch("resize.shortest_edge", 0) is > 0 and int shortest)
        {
            encoderConfig[Vision.AspectResize.Key] = ComponentConfig.Element(new JsonObject
            {
                ["shortestEdge"] = shortest,
                ["longestEdge"] = src.Arch("resize.longest_edge", 0),
            });
        }

        var description = new ModelDescription
        {
            Kind = ModelKinds.SemanticSegmentation,
            Config = new Dictionary<string, JsonElement> { ["labels"] = ComponentConfig.Element(labels) },
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.FeatureExtractor,
                    Config = new Dictionary<string, JsonElement> { [ImageProcessor.ComponentKey] = ComponentConfig.Element(processor) },
                },
                new ModelComponent { Role = ModelComponentRoles.VisionEncoder, Graphs = [WellKnown.SemanticSegmentGraph, WellKnown.SegmentQueriesGraph], Config = encoderConfig },
            ],
        };
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = new Dictionary<string, ComputeGraph> { [WellKnown.SemanticSegmentGraph] = semantic, [WellKnown.SegmentQueriesGraph] = queries },
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }

    // The token ids of a OneFormer task (task.inputs.{task}, comma-separated).
    private static int[] TaskIds(ModelSource src, string task) => [.. src.Arch<string>($"task.inputs.{task}").Split(',').Select(int.Parse)];

    private sealed class Builder
    {
        private readonly ModelSource _src;
        private readonly int _size;
        private readonly int _height;
        private readonly int _width;
        private readonly string _graph;
        private readonly GraphBuilder _b;
        private readonly ConstantCache _k;
        private readonly int _d;
        private readonly int _heads;
        private readonly int _points;
        private readonly int _queries;
        private readonly bool _oneFormer;

        // size: the square image_size (Mask2Former's semantic scores are resampled to it, as transformers' fixed 384 x 384); height x width: the input.
        public Builder(ModelSource src, int size, int height, int width, string graph)
        {
            _src = src;
            _size = size;
            _height = height;
            _width = width;
            _graph = graph;
            _b = new GraphBuilder(graph, src.Weight);
            _k = new ConstantCache(_b);
            _d = src.Arch<int>("hidden_size");
            _heads = src.Arch<int>("head_count");
            _points = src.Arch("pixel.point_count", 4);
            _queries = src.Arch<int>("query_count");
            _oneFormer = src.Architecture == OneFormerArchitecture;
        }

        private static int[] Ints(ModelSource src, string key) => [.. src.Arch<string>(key).Split(',').Select(int.Parse)];

        public ComputeGraph Build()
        {
            var b = _b;
            var pixels = b.Input("pixels", InputRole.Media, DataType.F32, new Shape(1, 3, _height, _width));
            Value[] stages;
            string backboneType = _src.Arch("backbone.type", "swin");
            if (backboneType == "dinat")
            {
                var backbone = new DinatBackbone(b, _k, "backbone.", _src.Arch<int>("backbone.embed_dim"), Ints(_src, "backbone.depths"), Ints(_src, "backbone.head_counts"),
                    _src.Arch("backbone.kernel_size", 7), DinatClassifierAdapter.ParseDilations(_src.Arch<string>("backbone.dilations")), _src.Arch("backbone.norm_eps", 1e-5f));
                stages = backbone.FeatureMaps(pixels);
            }
            else if (backboneType == "resnet")
            {
                stages = ResNetBackbone.Build(b, pixels, new ResNetOptions("backbone.", Ints(_src, "backbone.depths"), _src.Arch("backbone.bottleneck", true), DeepStem: false,
                    AvgDownsample: false, StrideOnFirst1x1: _src.Arch("backbone.stride_in_first_conv", false)));
            }
            else
            {
                var backbone = new SwinBackbone(b, _k, "backbone.", _src.Arch<int>("backbone.embed_dim"), Ints(_src, "backbone.depths"), Ints(_src, "backbone.head_counts"),
                    _src.Arch<int>("backbone.window"), _src.Arch("backbone.norm_eps", 1e-5f));
                stages = backbone.Build(pixels, _height, _width);
            }

            var (maskFeatures, levels, shapes) = PixelDecoder(stages);
            var (masks, classes) = Decoder(maskFeatures, levels, shapes, _oneFormer ? TaskToken() : null);
            int maskHeight = (int)maskFeatures.Shape[2].Fixed;
            int maskWidth = (int)maskFeatures.Shape[3].Fixed;
            if (_graph == WellKnown.SegmentQueriesGraph)
            {
                // transformers' class_queries_logits and masks_queries_logits of the last layer: the host does the instance and panoptic post-processing.
                b.Output(WellKnown.LogitsOutput, classes);
                b.Output(WellKnown.MaskLogitsOutput, b.Reshape(masks, _queries, maskHeight, maskWidth));
                return b.Build();
            }

            using (b.Group("semantic"))
            {
                if (_oneFormer)
                {
                    // OneFormer's processor sums the sigmoid masks weighted by the class probabilities at the mask resolution; the client resizes the scores.
                    var maskProbs = b.Sigmoid(b.Reshape(masks, 1, _queries, (long)maskHeight * maskWidth));
                    int k = (int)classes.Shape[1].Fixed - 1;
                    var classWeights = b.Reshape(b.Contiguous(b.Permute(b.Slice(b.Emit1("Softmax", [classes]), 1, 0, k), 1, 0)), 1, k, _queries);
                    b.Output(WellKnown.SemanticLogitsOutput, b.Reshape(b.Emit1("BatchMatMul", [classWeights, maskProbs]), 1, k, maskHeight, maskWidth));
                    return b.Build();
                }

                // transformers resamples the mask logits to the 384 px processor size, takes their sigmoid and sums them weighted by the class probabilities.
                var full = Resize(b.Reshape(masks, 1, _queries, maskHeight, maskWidth), _size, _size);
                var probs = b.Sigmoid(b.Reshape(full, 1, _queries, (long)_size * _size));
                int labels = (int)classes.Shape[1].Fixed - 1;
                var classProbs = b.Slice(b.Emit1("Softmax", [classes]), 1, 0, labels);
                var weights = b.Reshape(b.Contiguous(b.Permute(classProbs, 1, 0)), 1, labels, _queries);
                var scores = b.Emit1("BatchMatMul", [weights, probs]);
                b.Output(WellKnown.SemanticLogitsOutput, b.Reshape(scores, 1, labels, _size, _size));
            }

            return b.Build();
        }

        // The pixel decoder: mask features [1, M, H/4, W/4] and the three encoder levels as rows [h·w, D] (coarsest first).
        private (Value MaskFeatures, Value[] Levels, (int H, int W)[] Shapes) PixelDecoder(Value[] stages)
        {
            var b = _b;
            var shapes = new (int H, int W)[Levels];
            var rows = new Value[Levels];
            var positions = new Value[Levels];
            using (b.Group("pixel.input"))
            {
                for (int l = 0; l < Levels; l++)
                {
                    var stage = stages[stages.Length - 1 - l];
                    int h = (int)stage.Shape[2].Fixed;
                    int w = (int)stage.Shape[3].Fixed;
                    shapes[l] = (h, w);
                    var projected = GroupNorm(Conv(stage, $"pixel.input_proj.{l}.conv", 1, 0), $"pixel.input_proj.{l}.norm");
                    rows[l] = Rows(projected, h, w);
                    positions[l] = b.Add(SinePositions(h, w), b.Slice(b.Weight("pixel.level_embed"), 0, l, 1));
                }
            }

            int total = shapes.Sum(s => s.H * s.W);
            var source = b.Concat(0, rows);
            var position = b.Concat(0, positions);
            var reference = _k.F32("pixel_reference_points", new Shape(total, 1, 1, 1, 2), () => ReferencePoints(shapes));
            var normalizer = _k.F32("pixel_offset_normalizer", new Shape(1, 1, Levels, 1, 2), () => [.. shapes.SelectMany(s => new[] { (float)s.W, (float)s.H })]);
            int layers = _src.Arch<int>("pixel.layer_count");
            for (int i = 0; i < layers; i++)
            {
                using var _ = b.Group($"pixel.layers.{i}");
                string p = $"pixel.layers.{i}.";
                var attended = Deformable(b.Add(source, position), source, reference, normalizer, p + "attn.", shapes, total);
                source = LayerNorm(b.Add(source, attended), p + "attn_norm");
                var ffn = b.Linear(b.Unary("Relu", b.Linear(source, p + "fc1.weight", p + "fc1.bias")), p + "fc2.weight", p + "fc2.bias");
                source = LayerNorm(b.Add(source, ffn), p + "ffn_norm");
            }

            var levels = new Value[Levels];
            int start = 0;
            for (int l = 0; l < Levels; l++)
            {
                levels[l] = b.Slice(source, 0, start, shapes[l].H * shapes[l].W);
                start += shapes[l].H * shapes[l].W;
            }

            Value maskFeatures;
            using (b.Group("pixel.fpn"))
            {
                var fine = stages[0];
                int h = (int)fine.Shape[2].Fixed;
                int w = (int)fine.Shape[3].Fixed;
                var lateral = GroupNorm(Conv(fine, "pixel.lateral.0.conv", 1, 0), "pixel.lateral.0.norm");
                var coarse = Map(levels[Levels - 1], shapes[Levels - 1].H, shapes[Levels - 1].W);
                var merged = b.Add(lateral, Resize(coarse, h, w));
                merged = b.Unary("Relu", GroupNorm(Conv(merged, "pixel.output.0.conv", 1, 1), "pixel.output.0.norm"));
                maskFeatures = Conv(merged, "pixel.mask_proj", 1, 0);
            }

            return (maskFeatures, levels, shapes);
        }

        // Multi-scale deformable attention with point references (Deformable DETR's encoder form): every query samples its points around its own position on
        // every level, offsets in pixels of the level.
        private Value Deformable(Value query, Value source, Value reference, Value normalizer, string p, (int H, int W)[] shapes, int queries)
        {
            var b = _b;
            int hd = _d / _heads;
            var value = b.Linear(source, p + "value_proj.weight", p + "value_proj.bias");
            var offsets = b.Reshape(b.Linear(query, p + "sampling_offsets.weight", p + "sampling_offsets.bias"), queries, _heads, Levels, _points, 2);
            var weights = b.Emit1("Softmax", [b.Reshape(b.Linear(query, p + "attention_weights.weight", p + "attention_weights.bias"), queries, _heads, Levels * _points)]);
            weights = b.Reshape(b.Contiguous(b.Permute(weights, 1, 0, 2)), _heads, 1, queries, Levels * _points);
            var location = b.Add(reference, b.Binary("Div", offsets, normalizer));
            var grid = b.Scale(location, 2f, -1f);
            var sampled = new Value[Levels];
            int start = 0;
            for (int l = 0; l < Levels; l++)
            {
                var (h, w) = shapes[l];
                var level = b.Slice(value, 0, start, h * w);
                level = b.Reshape(b.Contiguous(b.Permute(b.Reshape(level, h * w, _heads, hd), 1, 2, 0)), _heads, hd, h, w);
                var g = b.Reshape(b.Slice(grid, 2, l, 1), queries, _heads, _points, 2);
                g = b.Contiguous(b.Permute(g, 1, 0, 2, 3));
                sampled[l] = b.Emit1("GridSample", [level, g], Attributes.From(("mode", "linear"), ("padding", "zeros"), ("align_corners", false)));
                start += h * w;
            }

            var all = b.Concat(3, sampled);
            var weighted = b.Emit1("Reduce", [b.Mul(all, weights)], Attributes.From(("mode", "sum"), ("axes", new long[] { 3 }), ("keepdims", false)));
            var merged = b.Reshape(b.Contiguous(b.Permute(weighted, 2, 0, 1)), queries, _d);
            return b.Linear(merged, p + "output_proj.weight", p + "output_proj.bias");
        }

        // The masked-attention decoder: the last layer's mask logits [Q, (H/4)·(W/4)] and class logits [Q, K + 1].
        private (Value Masks, Value Classes) Decoder(Value maskFeatures, Value[] levels, (int H, int W)[] shapes, (Value Start, Value Token)? task)
        {
            var b = _b;
            (int H, int W) mask = ((int)maskFeatures.Shape[2].Fixed, (int)maskFeatures.Shape[3].Fixed);
            var pixelRows = b.Reshape(Rows(maskFeatures, mask.H, mask.W), 1, -1, maskFeatures.Shape[1].Fixed);
            var keys = new Value[Levels];
            var values = new Value[Levels];
            for (int l = 0; l < Levels; l++)
            {
                values[l] = b.Add(levels[l], b.Slice(b.Weight("decoder.level_embed"), 0, l, 1));
                keys[l] = b.Add(values[l], SinePositions(shapes[l].H, shapes[l].W));
            }

            var queryPos = b.Weight("decoder.query_embed");
            var h = task is { } t ? b.Concat(0, QueryTransformer(maskFeatures, t.Start), t.Token) : b.Weight("decoder.query_feat");
            var (masks, bias) = PredictMasks(h, pixelRows, mask, shapes[0]);
            int layers = _src.Arch<int>("decoder.layer_count");
            for (int i = 0; i < layers; i++)
            {
                using var _ = b.Group($"decoder.layers.{i}");
                string p = $"decoder.layers.{i}.";
                int l = i % Levels;
                int keyRows = shapes[l].H * shapes[l].W;
                var cross = Attention(b.Add(h, queryPos), keys[l], values[l], bias, p + "cross_attn.", _queries, keyRows);
                h = LayerNorm(b.Add(h, cross), p + "cross_norm");
                var qk = b.Add(h, queryPos);
                h = LayerNorm(b.Add(h, Attention(qk, qk, h, null, p + "self_attn.", _queries, _queries)), p + "self_norm");
                var ffn = b.Linear(b.Unary("Relu", b.Linear(h, p + "fc1.weight", p + "fc1.bias")), p + "fc2.weight", p + "fc2.bias");
                h = LayerNorm(b.Add(h, ffn), p + "ffn_norm");
                (masks, bias) = PredictMasks(h, pixelRows, mask, i + 1 < layers ? shapes[(i + 1) % Levels] : null);
            }

            var classes = b.Linear(LayerNorm(h, "decoder.norm"), "class_head.weight", "class_head.bias");
            return (masks, classes);
        }

        // The mask head on the normalized queries: mask logits [Q, (H/4)·(W/4)] and, for the next layer's level, the additive attention bias [1, Q, h·w]
        // (a large negative value where the resampled mask's sigmoid is below 0.5, none in rows where it is below 0.5 everywhere).
        private (Value Masks, Value? Bias) PredictMasks(Value h, Value pixelRows, (int H, int W) mask, (int H, int W)? level)
        {
            var b = _b;
            var x = LayerNorm(h, "decoder.norm");
            for (int i = 0; i < 3; i++)
            {
                x = b.Linear(x, $"decoder.mask_embed.{i}.weight", $"decoder.mask_embed.{i}.bias");
                if (i < 2)
                {
                    x = b.Unary("Relu", x);
                }
            }

            var masks = b.Reshape(b.Emit1("BatchMatMul", [b.Reshape(x, 1, _queries, -1), pixelRows], Attributes.From(("trans_b", true))), _queries, (long)mask.H * mask.W);
            if (level is not { } target)
            {
                return (masks, null);
            }

            var resized = b.Sigmoid(b.Reshape(Resize(b.Reshape(masks, 1, _queries, mask.H, mask.W), target.H, target.W), _queries, target.H * target.W));
            var half = _k.F32("half", new Shape(1), () => [0.5f]);
            var masked = b.Binary("Less", resized, half);
            var open = b.Binary("GreaterEqual", b.Emit1("ReduceMax", [resized]), half);
            var bias = b.Scale(b.Mul(masked, open), -1e9f);
            return (masks, b.Reshape(bias, 1, _queries, target.H * target.W));
        }

        // OneFormer's task token from the task's token ids: the start of the query transformer's queries (the normalized token, or zeros without task_norm)
        // and the token appended to its object queries [1, D].
        private (Value Start, Value Token) TaskToken()
        {
            var b = _b;
            using var _ = b.Group("task");
            var ids = TaskIds(_src, "semantic");
            var input = _graph == WellKnown.SegmentQueriesGraph
                ? b.Input("task", InputRole.Other, DataType.F32, new Shape(1, ids.Length))
                : _k.F32("task_semantic", new Shape(1, ids.Length), () => [.. ids.Select(i => (float)i)]);
            var token = b.Linear(b.Unary("Relu", b.Linear(input, "task.mlp.0.weight", "task.mlp.0.bias")), "task.mlp.1.weight", "task.mlp.1.bias");
            if (!_src.Arch("task_norm", true))
            {
                return (_k.F32("task_zero", new Shape(1, _d), () => new float[_d]), token);
            }

            token = LayerNorm(token, "decoder.norm");
            return (token, token);
        }

        // OneFormer's query transformer: Q - 1 queries (all starting as the task token, positions decoder.query_embed[:-1]) attend to the sine positions of the
        // stride-4 map, whose keys add the projected mask features; post-norm layers (self-attention, cross-attention, ReLU MLP), a final norm. [Q - 1, D].
        private Value QueryTransformer(Value maskFeatures, Value start)
        {
            var b = _b;
            using var _ = b.Group("query");
            int h = (int)maskFeatures.Shape[2].Fixed;
            int w = (int)maskFeatures.Shape[3].Fixed;
            int rows = _queries - 1;
            var memory = SinePositions(h, w);
            var keys = b.Add(memory, Rows(Conv(maskFeatures, "query.input_proj", 1, 0), h, w));
            var pos = b.Slice(b.Weight("decoder.query_embed"), 0, 0, rows);
            var x = b.Add(_k.F32($"zeros_{rows}", new Shape(rows, _d), () => new float[rows * _d]), start);
            int layers = _src.Arch<int>("query.layer_count");
            for (int i = 0; i < layers; i++)
            {
                string p = $"query.layers.{i}.";
                var qk = b.Add(x, pos);
                x = LayerNorm(b.Add(x, Attention(qk, qk, x, null, p + "self_attn.", rows, rows)), p + "self_norm");
                x = LayerNorm(b.Add(x, Attention(b.Add(x, pos), keys, memory, null, p + "cross_attn.", rows, h * w)), p + "cross_norm");
                var ffn = b.Linear(b.Unary("Relu", b.Linear(x, p + "fc1.weight", p + "fc1.bias")), p + "fc2.weight", p + "fc2.bias");
                x = LayerNorm(b.Add(x, ffn), p + "ffn_norm");
            }

            return LayerNorm(x, "query.norm");
        }

        // Multi-head attention of the queries [Q, D] over keys / values [K, D] (separate projections), with an optional additive bias [1, Q, K].
        private Value Attention(Value query, Value key, Value value, Value? bias, string p, int queryRows, int keyRows)
        {
            var b = _b;
            int hd = _d / _heads;
            Value Heads(Value x, string name, int rows) => b.Contiguous(b.Permute(b.Reshape(b.Linear(x, p + name + ".weight", p + name + ".bias"), rows, _heads, hd), 1, 0, 2));
            var scores = b.Emit1("BatchMatMul", [Heads(query, "q", queryRows), Heads(key, "k", keyRows)], Attributes.From(("trans_b", true), ("alpha", 1f / MathF.Sqrt(hd))));
            if (bias is not null)
            {
                scores = b.Add(scores, bias);
            }

            var o = b.Emit1("BatchMatMul", [b.Emit1("Softmax", [scores]), Heads(value, "v", keyRows)]);
            o = b.Reshape(b.Contiguous(b.Permute(o, 1, 0, 2)), queryRows, _d);
            return b.Linear(o, p + "o.weight", p + "o.bias");
        }

        // Mask2FormerSinePositionEmbedding (normalized, 2π scale, temperature 10000) of a level as rows [h·w, D]: D / 2 y channels, then D / 2 x channels.
        private Value SinePositions(int height, int width)
            => _k.F32($"sine_{height}_{width}", new Shape(height * width, _d), () =>
            {
                int half = _d / 2;
                var result = new float[height * width * _d];
                var dims = new float[half];
                for (int i = 0; i < half; i++)
                {
                    dims[i] = MathF.Pow(10000f, 2f * (i / 2) / half);
                }

                for (int y = 0; y < height; y++)
                {
                    float ey = (y + 1) / (height + 1e-6f) * 2f * MathF.PI;
                    for (int x = 0; x < width; x++)
                    {
                        float ex = (x + 1) / (width + 1e-6f) * 2f * MathF.PI;
                        int row = ((y * width) + x) * _d;
                        for (int i = 0; i < half; i++)
                        {
                            result[row + i] = i % 2 == 0 ? MathF.Sin(ey / dims[i]) : MathF.Cos(ey / dims[i]);
                            result[row + half + i] = i % 2 == 0 ? MathF.Sin(ex / dims[i]) : MathF.Cos(ex / dims[i]);
                        }
                    }
                }

                return result;
            });

        // The (x, y) pixel centers of every level's positions, normalized to [0, 1] (all positions valid).
        private static float[] ReferencePoints((int H, int W)[] shapes)
        {
            var result = new List<float>();
            foreach (var (h, w) in shapes)
            {
                for (int y = 0; y < h; y++)
                {
                    for (int x = 0; x < w; x++)
                    {
                        result.Add((x + 0.5f) / w);
                        result.Add((y + 0.5f) / h);
                    }
                }
            }

            return [.. result];
        }

        private Value Conv(Value x, string name, int stride, int pad)
        {
            var inputs = _b.HasWeight(name + ".bias") ? new[] { x, _b.Weight(name + ".weight"), _b.Weight(name + ".bias") } : [x, _b.Weight(name + ".weight")];
            return _b.Emit1("Conv", inputs, Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad })));
        }

        private Value GroupNorm(Value x, string name)
            => _b.Emit1("GroupNorm", [x, _b.Weight(name + ".weight"), _b.Weight(name + ".bias")], Attributes.From(("groups", 32L), ("eps", NormEps)));

        private Value LayerNorm(Value x, string name) => _b.LayerNormModule(x, name, NormEps);

        private Value Resize(Value x, int height, int width)
            => _b.Emit1("Resize", [x], Attributes.From(("size", new long[] { height, width }), ("mode", "linear"), ("coord", "half_pixel")));

        private Value Rows(Value map, int height, int width)
            => _b.Reshape(_b.Contiguous(_b.Permute(map, 0, 2, 3, 1)), (long)height * width, map.Shape[1].Fixed);

        private Value Map(Value rows, int height, int width)
            => _b.Contiguous(_b.Permute(_b.Reshape(rows, 1, height, width, _d), 0, 3, 1, 2));
    }
}
