using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// PaddleOCR PP-OCRv5 (canonical architectures <c>pp_ocr_det</c> and <c>pp_ocr_rec</c>, #725): a DB text detector and an SVTR / CTC text-line recognizer,
/// together a page OCR model (kind <see cref="ModelKinds.Ocr"/>). A recognizer alone reads one line of text; a detector needs its recognizer, given as the
/// <see cref="AuxiliaryRoles.TextRecognizer"/> source (<see cref="PpOcrPairAdapter"/> merges both into one source, so rebuilds and packages need no auxiliary).
/// </summary>
/// <remarks>
/// <para>Detector (weights <c>det.*</c>, metadata <c>pp_ocr_det.*</c>): a PP-LCNetV3 backbone (<see cref="PpLcNetV3Backbone"/>, layout <c>backbone.layers</c>, the
/// blocks <c>backbone.feature_blocks</c> feed the neck), 1 x 1 <c>det.layer.{i}</c>, the RSE-FPN neck (<c>det.neck.insert.{i}</c> 1 x 1 and <c>det.neck.input.{i}</c>
/// 3 x 3 convolutions, each with a squeeze-and-excitation <c>.se.{1,2}</c> added to its output; nearest 2x top-down sums, the four levels upsampled to stride 4 and
/// concatenated deepest first) and the DB head (<c>det.head.down</c> 3 x 3 with ReLU, <c>det.head.up</c> 2 x 2 stride-2 transposed with ReLU, <c>det.head.final</c>
/// transposed, sigmoid). Graph <see cref="DetectGraph"/> takes <c>pixels</c> [1, 3, H, W] (adapter dimensions <c>det_height</c> / <c>det_width</c>, multiples of 32)
/// in the checkpoint's channel order (the importer reverses the stem's input channels where the model was trained on BGR) and returns
/// <see cref="ProbabilitiesOutput"/> [1, 1, H, W].</para>
/// <para>Recognizer (weights <c>rec.*</c>, metadata <c>pp_ocr_rec.*</c>): a PP-LCNetV3 (<c>backbone</c> <c>pp_lcnet_v3</c>) or HGNetV2 (<c>hgnet_v2</c>, the
/// <see cref="HgNetV2Options"/> tables as <c>backbone.*</c> comma lists, <c>backbone.stem_strides</c> / <c>backbone.downsample_strides</c> as <c>HxW</c> lists)
/// backbone, average pooling by <c>pool</c> (3 x 2), the SVTR neck (<c>rec.svtr.conv.{0..4}</c> with SiLU, <c>svtr.depth</c> pre-norm blocks
/// <c>rec.svtr.blocks.{d}.{norm1,qkv,proj,norm2,fc1,fc2}</c>, <c>rec.svtr.norm</c>) and the CTC head <c>rec.head</c>. Graph <see cref="RecognizeGraph"/> takes
/// <c>pixels</c> [1, 3, height, W] (dimension <c>rec_width</c>) and returns <see cref="LogitsOutput"/> [W / 8, characters].</para>
/// <para>Text-line orientation (optional, #806; weights <c>cls.*</c>, metadata <c>pp_lcnet_cls.*</c>): a detector merged with a PP-LCNet classifier
/// (<see cref="PpLcNetClassifierAdapter"/>, the <see cref="AuxiliaryRoles.TextLineOrientation"/> source) gets the component <see cref="OrientationRole"/>; graph
/// <see cref="OrientGraph"/> takes <c>pixels</c> [1, 3, 80, 160] and returns <see cref="OrientationLogitsOutput"/> [1, classes] (class 1: 180 degrees).</para>
/// </remarks>
public sealed class PpOcrAdapter : IModelAdapter
{
    /// <summary>The detector's canonical architecture.</summary>
    public const string DetectorArchitecture = "pp_ocr_det";

    /// <summary>The recognizer's canonical architecture.</summary>
    public const string RecognizerArchitecture = "pp_ocr_rec";

    /// <summary>Component role of the text detector.</summary>
    public const string DetectorRole = "text-detector";

    /// <summary>Component role of the text-line recognizer.</summary>
    public const string RecognizerRole = "text-recognizer";

    /// <summary>Component role of the optional text-line orientation classifier.</summary>
    public const string OrientationRole = "text-line-orientation";

    /// <summary>The orientation classifier's graph.</summary>
    public const string OrientGraph = "classify_orientation";

    /// <summary>The orientation classifier's output: the class logits.</summary>
    public const string OrientationLogitsOutput = "orientation_logits";

    /// <summary>The detector's graph.</summary>
    public const string DetectGraph = "detect_text";

    /// <summary>The recognizer's graph.</summary>
    public const string RecognizeGraph = "recognize_text";

    /// <summary>The detector's output: the text probability per pixel.</summary>
    public const string ProbabilitiesOutput = "probabilities";

    /// <summary>The recognizer's output: CTC logits per step.</summary>
    public const string LogitsOutput = "logits";

    /// <summary>Adapter dimension: the detector input's height.</summary>
    public const string DetectHeightDimension = "det_height";

    /// <summary>Adapter dimension: the detector input's width.</summary>
    public const string DetectWidthDimension = "det_width";

    /// <summary>Adapter dimension: the recognizer input's width.</summary>
    public const string RecognizeWidthDimension = "rec_width";

    /// <summary>Metadata key of the recognizer's character list (CTC class 0 is the blank).</summary>
    public const string CharactersKey = RecognizerArchitecture + ".characters";

    /// <summary>Metadata key of the detector's image processor (JSON, <see cref="ImageProcessorConfig"/>).</summary>
    public const string DetectorProcessorKey = DetectorArchitecture + ".image_processor";

    /// <summary>Metadata key of the recognizer's image processor (JSON, <see cref="ImageProcessorConfig"/>).</summary>
    public const string RecognizerProcessorKey = RecognizerArchitecture + ".image_processor";

    private const int DefaultDetectSide = 960;

    /// <inheritdoc/>
    public string Name => "PaddleOCR PP-OCRv5 text detection and recognition";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [DetectorArchitecture, RecognizerArchitecture];

    /// <inheritdoc/>
    public bool CanLoad(ModelSource source)
        => source.Architecture == RecognizerArchitecture || source.Architecture == DetectorArchitecture && HasRecognizer(source);

    /// <summary>Whether a source carries a recognizer (a recognizer itself, or a detector merged with one).</summary>
    internal static bool HasRecognizer(ModelSource source) => source.Has(RecognizerArchitecture + ".backbone");

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        if (!HasRecognizer(src))
        {
            throw new NotSupportedException("A PP-OCR text detector needs its text recognizer (auxiliary source 'text-recognizer').");
        }

        long Dimension(string name, long fallback) => options.Dimensions.TryGetValue(name, out long value) ? value : fallback;
        var graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal);
        var components = new List<ModelComponent>();
        bool detects = src.Architecture == DetectorArchitecture;
        if (detects)
        {
            int height = (int)Dimension(DetectHeightDimension, DefaultDetectSide);
            int width = (int)Dimension(DetectWidthDimension, DefaultDetectSide);
            graphs[DetectGraph] = new DetectorBuilder(src, height, width).Build();
            components.Add(new ModelComponent
            {
                Role = DetectorRole,
                Graphs = [DetectGraph],
                WeightPrefixes = ["det."],
                Config = new Dictionary<string, JsonElement>(StringComparer.Ordinal)
                {
                    [ImageProcessor.ComponentKey] = ComponentConfig.Element(JsonNode.Parse(src.Get<string>(DetectorProcessorKey))),
                    ["limitSideLength"] = ComponentConfig.Element(src.Get(DetectorArchitecture + ".limit_side_len", 64)),
                    ["limitType"] = ComponentConfig.Element(src.Get(DetectorArchitecture + ".limit_type", "min")),
                    ["maxSideLimit"] = ComponentConfig.Element(src.Get(DetectorArchitecture + ".max_side_limit", 4000)),
                },
            });
            if (PpLcNetClassifierAdapter.HasClassifier(src))
            {
                var (clsHeight, clsWidth) = PpLcNetClassifierAdapter.InputSize(src);
                var b = new GraphBuilder(OrientGraph, src.Weight);
                var pixels = b.Input("pixels", InputRole.Media, DataType.F32, new Shape(1, 3, clsHeight, clsWidth));
                b.Output(OrientationLogitsOutput, PpLcNetClassifierAdapter.Classify(b, src, pixels).Logits);
                graphs[OrientGraph] = b.Build();
                components.Add(new ModelComponent
                {
                    Role = OrientationRole,
                    Graphs = [OrientGraph],
                    WeightPrefixes = ["cls."],
                    Config = new Dictionary<string, JsonElement>(StringComparer.Ordinal)
                    {
                        [ImageProcessor.ComponentKey] = ComponentConfig.Element(JsonNode.Parse(src.Get<string>(PpLcNetClassifierAdapter.ProcessorKey))),
                        ["height"] = ComponentConfig.Element(clsHeight),
                        ["width"] = ComponentConfig.Element(clsWidth),
                        ["labels"] = ComponentConfig.Element(src.Get(PpLcNetClassifierAdapter.LabelsKey, Array.Empty<string>())),
                    },
                });
            }
        }

        int recHeight = src.Get(RecognizerArchitecture + ".height", 48);
        int recWidth = (int)Dimension(RecognizeWidthDimension, src.Get(RecognizerArchitecture + ".width", 320));
        graphs[RecognizeGraph] = new RecognizerBuilder(src, recHeight, recWidth).Build();
        components.Add(new ModelComponent
        {
            Role = RecognizerRole,
            Graphs = [RecognizeGraph],
            WeightPrefixes = ["rec."],
            Config = new Dictionary<string, JsonElement>(StringComparer.Ordinal)
            {
                [ImageProcessor.ComponentKey] = ComponentConfig.Element(JsonNode.Parse(src.Get<string>(RecognizerProcessorKey))),
                ["height"] = ComponentConfig.Element(recHeight),
                ["width"] = ComponentConfig.Element(src.Get(RecognizerArchitecture + ".width", 320)),
                ["maxWidth"] = ComponentConfig.Element(src.Get(RecognizerArchitecture + ".max_width", 3200)),
                ["characters"] = ComponentConfig.Element(src.Get<string[]>(CharactersKey)),
            },
        });
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = graphs,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = new ModelDescription { Kind = ModelKinds.Ocr, Components = components },
        };
    }

    private static Value Conv(GraphBuilder b, Value x, string name, int stride = 1, int groups = 1) => PpLcNetV3Backbone.Conv(b, x, name, (stride, stride), groups);

    private static Value Resize(GraphBuilder b, Value x, int factor, string mode)
        => factor == 1 ? x : b.Emit1("Resize", [x], Attributes.From(("size", new long[] { x.Shape[2].Fixed * factor, x.Shape[3].Fixed * factor }),
            ("mode", mode), ("coord", "asymmetric"), ("nearest_mode", "floor")));

    private static Value Transposed(GraphBuilder b, Value x, string name)
    {
        var weight = b.Weight(name + ".weight");
        long k = weight.Shape[2].Fixed;
        return b.Emit1("ConvTranspose", [x, weight, b.Weight(name + ".bias")], Attributes.From(("strides", new long[] { k, k })));
    }

    private sealed class DetectorBuilder(ModelSource src, int height, int width)
    {
        private readonly GraphBuilder _b = new(DetectGraph, src.Weight);

        public ComputeGraph Build()
        {
            var b = _b;
            if (height % 32 != 0 || width % 32 != 0)
            {
                throw new ArgumentException($"The text detector's input must be a multiple of 32 on both sides, not {width} x {height}.");
            }

            string a = DetectorArchitecture + ".";
            var pixels = b.Input("pixels", InputRole.Media, DataType.F32, new Shape(1, 3, height, width));
            var blocks = PpLcNetV3Backbone.Build(b, pixels, "det.backbone.", PpLcNetV3Backbone.Parse(src.Get<string>(a + "backbone.layers")));
            int[] feeds = [.. src.Get(a + "backbone.feature_blocks", "1,2,3,4").Split(',').Select(v => int.Parse(v, CultureInfo.InvariantCulture))];
            string mode = src.Get(a + "neck.upsample", "nearest");
            var fused = new Value[feeds.Length];
            for (int i = 0; i < feeds.Length; i++)
            {
                fused[i] = Rse(Conv(b, blocks[feeds[i]], $"det.layer.{i}"), $"det.neck.insert.{i}");
            }

            for (int i = feeds.Length - 2; i >= 0; i--)
            {
                fused[i] = b.Add(fused[i], Resize(b, fused[i + 1], 2, mode));
            }

            var levels = new Value[feeds.Length];
            for (int i = 0; i < feeds.Length; i++)
            {
                levels[feeds.Length - 1 - i] = Resize(b, Rse(fused[i], $"det.neck.input.{i}"), 1 << i, mode);
            }

            var x = b.Unary("Relu", Conv(b, b.Concat(1, levels), "det.head.down"));
            x = b.Unary("Relu", Transposed(b, x, "det.head.up"));
            b.Output(ProbabilitiesOutput, b.Sigmoid(Transposed(b, x, "det.head.final")));
            return b.Build();
        }

        // A convolution plus its own squeeze-and-excitation of the result: y + y · hard_sigmoid(0.2 conv2(relu(conv1(mean y))) + 0.5).
        private Value Rse(Value x, string name)
        {
            var b = _b;
            var y = Conv(b, x, name);
            var pooled = b.Emit1("Reduce", [y], Attributes.From(("mode", "mean"), ("axes", new long[] { 2, 3 }), ("keepdims", true)));
            var gate = b.Emit1("HardSigmoid", [Conv(b, b.Unary("Relu", Conv(b, pooled, name + ".se.1")), name + ".se.2")],
                Attributes.From(("alpha", 0.2f), ("beta", 0.5f)));
            return b.Add(y, b.Mul(y, gate));
        }
    }

    private sealed class RecognizerBuilder(ModelSource src, int height, int width)
    {
        private const string A = RecognizerArchitecture + ".";
        private readonly GraphBuilder _b = new(RecognizeGraph, src.Weight);

        public ComputeGraph Build()
        {
            var b = _b;
            var pixels = b.Input("pixels", InputRole.Media, DataType.F32, new Shape(1, 3, height, width));
            var features = src.Get<string>(A + "backbone") switch
            {
                "pp_lcnet_v3" => PpLcNetV3Backbone.Build(b, pixels, "rec.backbone.", PpLcNetV3Backbone.Parse(src.Get<string>(A + "backbone.layers")))[^1],
                "hgnet_v2" => HgNetV2Backbone.Build(b, pixels, "rec.backbone.", HgNetTables())[^1],
                var other => throw new NotSupportedException($"PP-OCR recognizer backbone '{other}' is not supported."),
            };
            int[] pool = Ints(src.Get(A + "pool", "3,2"));
            var x = b.Emit1("Pool", [features], Attributes.From(("mode", "avg"), ("kernel", new long[] { pool[0], pool[1] }), ("strides", new long[] { pool[0], pool[1] })));
            var tokens = Svtr(x);
            b.Output(LogitsOutput, b.Linear(tokens, "rec.head.weight", "rec.head.bias"));
            return b.Build();
        }

        private HgNetV2Options HgNetTables()
        {
            int[] I(string key, string fallback) => Ints(src.Get(A + "backbone." + key, fallback));
            bool[] B(string key, string fallback) => [.. I(key, fallback).Select(v => v != 0)];
            (int, int)[]? Strides(string key) => src.Has(A + "backbone." + key)
                ? [.. src.Get<string>(A + "backbone." + key).Split(',').Select(s => s.Split('x')).Select(p => (int.Parse(p[0], CultureInfo.InvariantCulture), int.Parse(p[1], CultureInfo.InvariantCulture)))]
                : null;
            return new HgNetV2Options(I("stem_channels", "3,32,48"), I("stage_in_channels", "48,128,512,1024"), I("stage_mid_channels", "48,96,192,384"),
                I("stage_out_channels", "128,512,1024,2048"), I("stage_blocks", "1,1,3,1"), I("stage_layers", "6,6,6,6"), B("stage_downsample", "0,1,1,1"),
                B("stage_light", "0,0,1,1"), I("stage_kernels", "3,3,5,5"))
            {
                StemStrides = Strides("stem_strides"),
                DownsampleStrides = Strides("downsample_strides"),
            };
        }

        // The SVTR neck over [1, C, h, w]; returns the h·w step rows [h·w, hidden] after the last convolutions.
        private Value Svtr(Value x)
        {
            var b = _b;
            int heads = src.Get(A + "svtr.heads", 8);
            int depth = src.Get(A + "svtr.depth", 2);
            float eps = src.Get(A + "svtr.eps", 1e-6f);
            string act = src.Get(A + "svtr.activation", "silu");
            long h = x.Shape[2].Fixed;
            long w = x.Shape[3].Fixed;
            var residual = x;
            var y = b.Silu(Conv(b, x, "rec.svtr.conv.0"));
            y = b.Silu(Conv(b, y, "rec.svtr.conv.1"));
            long hidden = y.Shape[1].Fixed;
            long rows = h * w;
            long headSize = hidden / heads;
            var t = b.Contiguous(b.Permute(b.Reshape(y, hidden, rows), 1, 0));
            for (int d = 0; d < depth; d++)
            {
                string p = $"rec.svtr.blocks.{d}.";
                var normed = TowerBlocks.LayerNorm(b, t, p + "norm1", eps);
                var qkv = b.Linear(normed, p + "qkv.weight", p + "qkv.bias");
                Value Part(int i) => b.Reshape(b.Contiguous(b.Slice(qkv, 1, i * hidden, hidden)), rows, heads, headSize);
                var attention = b.Emit1("Attention", [Part(0), Part(1), Part(2)], Attributes.From(("scale", 1f / MathF.Sqrt(headSize)), ("causal", false)));
                t = b.Add(t, b.Linear(b.Reshape(attention, rows, hidden), p + "proj.weight", p + "proj.bias"));
                var mlp = TowerBlocks.Activation(b, b.Linear(TowerBlocks.LayerNorm(b, t, p + "norm2", eps), p + "fc1.weight", p + "fc1.bias"), act);
                t = b.Add(t, b.Linear(mlp, p + "fc2.weight", p + "fc2.bias"));
            }

            t = TowerBlocks.LayerNorm(b, t, "rec.svtr.norm", eps);
            y = b.Reshape(b.Contiguous(b.Permute(t, 1, 0)), 1, hidden, h, w);
            y = b.Silu(Conv(b, y, "rec.svtr.conv.2"));
            y = b.Silu(Conv(b, b.Concat(1, residual, y), "rec.svtr.conv.3"));
            y = b.Silu(Conv(b, y, "rec.svtr.conv.4"));
            long channels = y.Shape[1].Fixed;
            return b.Contiguous(b.Permute(b.Reshape(y, channels, rows), 1, 0));
        }

        private static int[] Ints(string list) => [.. list.Split(',').Select(v => int.Parse(v, CultureInfo.InvariantCulture))];
    }
}
