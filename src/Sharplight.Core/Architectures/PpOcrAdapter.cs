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
/// transposed, sigmoid). PP-OCRv6 small / tiny (#860): <c>backbone</c> <c>pp_lcnet_v4</c> (the recognizer's <c>backbone.*</c> keys) with <c>neck</c>
/// <c>rse_fpn_dw</c>: the blocks feed <c>det.neck.insert.{i}</c> directly (no <c>det.layer</c>), and each <c>det.neck.input.{i}</c> is a depthwise k x k
/// <c>.dw</c> (with bias), a 1 x 1 <c>.pw</c> to a quarter of the channels and the same SE. With <c>backbone</c> <c>hgnet_v2</c> (server, #804; tables as for the recognizer) the stages feed the LKPAN neck: <c>det.neck.adjust.{i}</c>
/// 1 x 1, nearest 2x top-down sums, <c>det.neck.project.{i}</c> 9 x 9, bottom-up sums through <c>det.neck.down.{i}</c> (3 x 3, stride 2),
/// <c>det.neck.lateral.{i}</c> 9 x 9, an intraclass block per level (<c>det.neck.intra.{i}.reduce</c> 1 x 1, <c>.conv.{0,1,2}</c> 7 / 5 / 3, <c>.final</c> 1 x 1 with ReLU,
/// residual) upsampled by <c>neck.scale_factors</c> and concatenated deepest first; then the PFHead: the DB head above, whose <c>det.head.up</c> features,
/// upsampled by <c>head.scale_factor</c> and concatenated after its probabilities, give <c>det.head.refine</c> (3 x 3, ReLU) and <c>det.head.refine_final</c>
/// (1 x 1, sigmoid); the output is the mean of both maps. PP-OCRv6 medium (#861): <c>backbone</c> <c>pp_lcnet_v4</c> with <c>neck</c> <c>lkpan</c>, the
/// <c>backbone.feature_blocks</c> as the stages (the projection and lateral convolutions may carry a bias), and <c>head</c> <c>db</c>: the DB head alone
/// (default <c>pf</c>, the PFHead). Graph <see cref="DetectGraph"/> takes <c>pixels</c> [1, 3, H, W] (adapter dimensions <c>det_height</c> / <c>det_width</c>, multiples of 32)
/// in the checkpoint's channel order (the importer reverses the stem's input channels where the model was trained on BGR) and returns
/// <see cref="ProbabilitiesOutput"/> [1, 1, H, W].</para>
/// <para>Recognizer (weights <c>rec.*</c>, metadata <c>pp_ocr_rec.*</c>): a PP-LCNetV3 (<c>backbone</c> <c>pp_lcnet_v3</c>) or HGNetV2 (<c>hgnet_v2</c>, the
/// <see cref="HgNetV2Options"/> tables as <c>backbone.*</c> comma lists, <c>backbone.stem_strides</c> / <c>backbone.downsample_strides</c> as <c>HxW</c> lists)
/// backbone, average pooling by <c>pool</c> (3 x 2), the SVTR neck (<c>rec.svtr.conv.{0..4}</c> with SiLU, <c>svtr.depth</c> pre-norm blocks
/// <c>rec.svtr.blocks.{d}.{norm1,qkv,proj,norm2,fc1,fc2}</c>, <c>rec.svtr.norm</c>) and the CTC head <c>rec.head</c>. Graph <see cref="RecognizeGraph"/> takes
/// <c>pixels</c> [1, 3, height, W] (dimension <c>rec_width</c>) and returns <see cref="LogitsOutput"/> [W / 8, characters].
/// PP-OCRv6 (#859): backbone <c>pp_lcnet_v4</c> (<see cref="PpLcNetV4Backbone"/>; <c>backbone.stem</c> <c>large</c> / <c>small</c>, <c>backbone.stem_strides</c>,
/// <c>backbone.layers</c>) with <c>head</c> <c>svtr_v6</c> (<c>rec.svtr.conv.0</c> residual and <c>.conv.1</c> main 1 x 1 branches, the depthwise <c>.conv.2</c> added to the
/// main one, the SVTR blocks and norm, plus the residual, then <c>rec.head</c>) or <c>conv</c> (<c>rec.head.conv1</c> depthwise 1 x 5 and <c>rec.head.conv2</c> 1 x 1,
/// each with hard-swish, then <c>rec.head.fc1</c>, <c>rec.head.fc2</c>); the pooled map must be one row high there. The default <c>head</c> is v5's <c>svtr</c>.</para>
/// <para>Text-line orientation (optional, #806; weights <c>cls.*</c>, metadata <c>pp_lcnet_cls.*</c>): a detector merged with a PP-LCNet classifier
/// (<see cref="PpLcNetClassifierAdapter"/>, the <see cref="AuxiliaryRoles.TextLineOrientation"/> source) gets the component <see cref="OrientationRole"/>; graph
/// <see cref="OrientGraph"/> takes <c>pixels</c> [1, 3, 80, 160] and returns <see cref="OrientationLogitsOutput"/> [1, classes] (class 1: 180 degrees).</para>
/// </remarks>
internal sealed class PpOcrAdapter : IModelAdapter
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

    private static int[] Ints(string list) => [.. list.Split(',').Select(v => int.Parse(v, CultureInfo.InvariantCulture))];

    // The HGNetV2 tables of {a}backbone.* (defaults: transformers' HGNetV2 L layout as PP-OCRv5 uses it).
    private static HgNetV2Options HgNetTables(ModelSource src, string a)
    {
        int[] I(string key, string fallback) => Ints(src.Get(a + "backbone." + key, fallback));
        bool[] B(string key, string fallback) => [.. I(key, fallback).Select(v => v != 0)];
        (int, int)[]? Strides(string key) => src.Has(a + "backbone." + key)
            ? [.. src.Get<string>(a + "backbone." + key).Split(',').Select(s => s.Split('x')).Select(p => (int.Parse(p[0], CultureInfo.InvariantCulture), int.Parse(p[1], CultureInfo.InvariantCulture)))]
            : null;
        return new HgNetV2Options(I("stem_channels", "3,32,48"), I("stage_in_channels", "48,128,512,1024"), I("stage_mid_channels", "48,96,192,384"),
            I("stage_out_channels", "128,512,1024,2048"), I("stage_blocks", "1,1,3,1"), I("stage_layers", "6,6,6,6"), B("stage_downsample", "0,1,1,1"),
            B("stage_light", "0,0,1,1"), I("stage_kernels", "3,3,5,5"))
        {
            StemStrides = Strides("stem_strides"),
            DownsampleStrides = Strides("downsample_strides"),
        };
    }

    // The large PP-LCNetV4 stem's strides ({a}backbone.stem_strides, HxW list), null for HGNetV2's default.
    private static (int, int)[]? StemStrides(ModelSource src, string a)
        => src.Has(a + "backbone.stem_strides")
            ? [.. src.Get<string>(a + "backbone.stem_strides").Split(',').Select(s => s.Split('x')).Select(p => (int.Parse(p[0], CultureInfo.InvariantCulture), int.Parse(p[1], CultureInfo.InvariantCulture)))]
            : null;

    private static Value Conv(GraphBuilder b, Value x, string name, int stride = 1, int groups = 1) => PpLcNetV3Backbone.Conv(b, x, name, (stride, stride), groups);

    private static Value Resize(GraphBuilder b, Value x, int factor, string mode)
        => factor == 1 ? x : b.Emit1("Resize", [x], Attributes.From(("size", new long[] { x.Shape[2].Fixed * factor, x.Shape[3].Fixed * factor }),
            ("mode", mode), ("coord", "asymmetric"), ("nearest_mode", "floor")));

    /// <summary>
    /// The stride-k transposed convolution <c>{name}</c> (kernel k x k) with its optional bias and batch normalization
    /// (<see cref="ConvNormalization.Normalize"/>).
    /// </summary>
    internal static Value Transposed(GraphBuilder b, Value x, string name)
    {
        var weight = b.Weight(name + ".weight");
        long k = weight.Shape[2].Fixed;
        Value[] inputs = b.TryWeight(name + ".bias") is { } bias ? [x, weight, bias] : [x, weight];
        return ConvNormalization.Normalize(b, b.Emit1("ConvTranspose", inputs, Attributes.From(("strides", new long[] { k, k }))), name);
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
            string mode = src.Get(a + "neck.upsample", "nearest");
            switch (src.Get(a + "backbone", "pp_lcnet_v3"))
            {
                case "pp_lcnet_v3":
                    RseFpn(PpLcNetV3Backbone.Build(b, pixels, "det.backbone.", PpLcNetV3Backbone.Parse(src.Get<string>(a + "backbone.layers"))), mode);
                    break;
                case "pp_lcnet_v4":
                    var blocks = PpLcNetV4Backbone.Build(b, pixels, "det.backbone.", src.Get(a + "backbone.stem", "large"), StemStrides(src, a),
                        PpLcNetV4Backbone.Parse(src.Get<string>(a + "backbone.layers")));
                    if (src.Get(a + "neck", "rse_fpn") == "lkpan")
                    {
                        // PP-OCRv6 medium (#861): the feature blocks are the LKPAN's stages.
                        Lkpan([.. Ints(src.Get(a + "backbone.feature_blocks", "0,1,2,3")).Select(i => blocks[i])], mode);
                    }
                    else
                    {
                        RseFpn(blocks, mode);
                    }

                    break;
                case "hgnet_v2":
                    Lkpan(HgNetV2Backbone.Build(b, pixels, "det.backbone.", HgNetTables(src, a)), mode);
                    break;
                case var other:
                    throw new NotSupportedException($"PP-OCR detector backbone '{other}' is not supported.");
            }

            return b.Build();
        }

        // The RSE-FPN neck over the backbone blocks and the DB head (PP-OCRv5 mobile on PP-LCNetV3; PP-OCRv6 small / tiny on PP-LCNetV4, #860, with neck
        // rse_fpn_dw: no det.layer convolutions, depthwise-separable input convolutions).
        private void RseFpn(Value[] blocks, string mode)
        {
            var b = _b;
            string a = DetectorArchitecture + ".";
            bool depthwise = src.Get(a + "neck", "rse_fpn") switch
            {
                "rse_fpn" => false,
                "rse_fpn_dw" => true,
                var other => throw new NotSupportedException($"PP-OCR detector neck '{other}' is not supported on PP-LCNet backbones."),
            };
            int[] feeds = Ints(src.Get(a + "backbone.feature_blocks", "1,2,3,4"));
            var fused = new Value[feeds.Length];
            for (int i = 0; i < feeds.Length; i++)
            {
                var feature = b.TryWeight($"det.layer.{i}.weight") is null ? blocks[feeds[i]] : Conv(b, blocks[feeds[i]], $"det.layer.{i}");
                fused[i] = Rse(feature, $"det.neck.insert.{i}");
            }

            for (int i = feeds.Length - 2; i >= 0; i--)
            {
                fused[i] = b.Add(fused[i], Resize(b, fused[i + 1], 2, mode));
            }

            var levels = new Value[feeds.Length];
            for (int i = 0; i < feeds.Length; i++)
            {
                var level = depthwise ? DepthwiseRse(fused[i], $"det.neck.input.{i}") : Rse(fused[i], $"det.neck.input.{i}");
                levels[feeds.Length - 1 - i] = Resize(b, level, 1 << i, mode);
            }

            var x = b.Unary("Relu", Conv(b, b.Concat(1, levels), "det.head.down"));
            x = b.Unary("Relu", Transposed(b, x, "det.head.up"));
            b.Output(ProbabilitiesOutput, b.Sigmoid(Transposed(b, x, "det.head.final")));
        }

        // The LKPAN neck over the backbone stages (strides 4 .. 32) and the PFHead (server) or, with head "db", the DB head alone (v6 medium): 1 x 1 channel adjustment, nearest 2x top-down sums, 9 x 9
        // projections, stride-2 3 x 3 bottom-up sums, 9 x 9 lateral convolutions, an intraclass block per level, the levels upsampled to stride 4 and
        // concatenated deepest first; then the DB head whose stride-2 feature map, upsampled, refines its probabilities: (p + sigmoid(refine(p | f))) / 2.
        private void Lkpan(Value[] stages, string mode)
        {
            var b = _b;
            string a = DetectorArchitecture + ".";
            int n = stages.Length;
            int[] scales = Ints(src.Get(a + "neck.scale_factors", "1,2,4,8"));
            var adjusted = new Value[n];
            for (int i = 0; i < n; i++)
            {
                adjusted[i] = Conv(b, stages[i], $"det.neck.adjust.{i}");
            }

            var topDown = new Value[n];
            topDown[n - 1] = adjusted[n - 1];
            for (int i = n - 2; i >= 0; i--)
            {
                topDown[i] = b.Add(adjusted[i], Resize(b, topDown[i + 1], 2, mode));
            }

            var projected = new Value[n];
            for (int i = 0; i < n; i++)
            {
                projected[i] = Conv(b, topDown[i], $"det.neck.project.{i}");
            }

            var bottomUp = projected[0];
            var levels = new Value[n];
            for (int i = 0; i < n; i++)
            {
                if (i > 0)
                {
                    bottomUp = b.Add(projected[i], Conv(b, bottomUp, $"det.neck.down.{i - 1}", stride: 2));
                }

                var lateral = Conv(b, bottomUp, $"det.neck.lateral.{i}");
                levels[n - 1 - i] = Resize(b, Intraclass(lateral, $"det.neck.intra.{i}."), scales[i], mode);
            }

            var x = b.Unary("Relu", Conv(b, b.Concat(1, levels), "det.head.down"));
            var feature = b.Unary("Relu", Transposed(b, x, "det.head.up"));
            var initial = b.Sigmoid(Transposed(b, feature, "det.head.final"));
            switch (src.Get(a + "head", "pf"))
            {
                case "db":
                    // The mobile DB head alone (PP-OCRv6 medium, #861).
                    b.Output(ProbabilitiesOutput, initial);
                    return;
                case "pf":
                    break;
                case var other:
                    throw new NotSupportedException($"PP-OCR detector head '{other}' is not supported after the LKPAN neck.");
            }

            var upsampled = Resize(b, feature, src.Get(a + "head.scale_factor", 2), mode);
            var refined = b.Unary("Relu", Conv(b, b.Concat(1, initial, upsampled), "det.head.refine"));
            refined = b.Sigmoid(Conv(b, refined, "det.head.refine_final"));
            b.Output(ProbabilitiesOutput, b.Scale(b.Add(initial, refined), 0.5f));
        }

        // x + relu(final(conv.2(conv.1(conv.0(reduce(x)))))): each conv.r is the sum of the block's square, vertical and horizontal kernels of one ratio.
        private Value Intraclass(Value x, string name)
        {
            var b = _b;
            var y = Conv(b, x, name + "reduce");
            for (int r = 0; r < 3; r++)
            {
                y = Conv(b, y, name + "conv." + r);
            }

            return b.Add(x, b.Unary("Relu", Conv(b, y, name + "final")));
        }

        // A convolution plus its own squeeze-and-excitation of the result: y + y · hard_sigmoid(0.2 conv2(relu(conv1(mean y))) + 0.5).
        private Value Rse(Value x, string name) => SqueezeExcite(Conv(_b, x, name), name);

        // PP-OCRv6's input convolution (#860): the depthwise k x k name.dw (with bias), the pointwise name.pw to a quarter of the channels, then the residual SE.
        private Value DepthwiseRse(Value x, string name)
        {
            var b = _b;
            var y = Conv(b, Conv(b, x, name + ".dw", groups: (int)x.Shape[1].Fixed), name + ".pw");
            return SqueezeExcite(y, name);
        }

        // y + y · hard_sigmoid(0.2 name.se.2(relu(name.se.1(mean y))) + 0.5).
        private Value SqueezeExcite(Value y, string name)
        {
            var b = _b;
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
                "hgnet_v2" => HgNetV2Backbone.Build(b, pixels, "rec.backbone.", HgNetTables(src, A))[^1],
                "pp_lcnet_v4" => PpLcNetV4Backbone.Build(b, pixels, "rec.backbone.", src.Get(A + "backbone.stem", "large"), StemStrides(src, A),
                    PpLcNetV4Backbone.Parse(src.Get<string>(A + "backbone.layers")))[^1],
                var other => throw new NotSupportedException($"PP-OCR recognizer backbone '{other}' is not supported."),
            };
            int[] pool = Ints(src.Get(A + "pool", "3,2"));
            var x = b.Emit1("Pool", [features], Attributes.From(("mode", "avg"), ("kernel", new long[] { pool[0], pool[1] }), ("strides", new long[] { pool[0], pool[1] })));
            switch (src.Get(A + "head", "svtr"))
            {
                case "svtr":
                    b.Output(LogitsOutput, b.Linear(Svtr(x), "rec.head.weight", "rec.head.bias"));
                    break;
                case "svtr_v6":
                    b.Output(LogitsOutput, b.Linear(SvtrV6(x), "rec.head.weight", "rec.head.bias"));
                    break;
                case "conv":
                    b.Output(LogitsOutput, ConvHead(x));
                    break;
                case var other:
                    throw new NotSupportedException($"PP-OCR recognizer head '{other}' is not supported.");
            }

            return b.Build();
        }

        // [1, C, 1, w] as the step rows [w, C]; the pooled map must be one row high.
        private Value Rows(Value x)
        {
            if (x.Shape[2].Fixed != 1)
            {
                throw new NotSupportedException($"The PP-OCR recognizer's pooled feature map must be one row high, not {x.Shape[2].Fixed} (input height {height}).");
            }

            return _b.Contiguous(_b.Permute(_b.Reshape(x, x.Shape[1].Fixed, x.Shape[3].Fixed), 1, 0));
        }

        // The PP-OCRv6 tiny head (#859): depthwise 1 x 5 and 1 x 1 convolutions (with their batch norms) each with hard-swish, then fc1 and fc2 to the CTC logits
        // (transformers' final softmax is left to the client).
        private Value ConvHead(Value x)
        {
            var b = _b;
            var y = b.Unary("HardSwish", Conv(b, x, "rec.head.conv1", groups: (int)x.Shape[1].Fixed));
            y = b.Unary("HardSwish", Conv(b, y, "rec.head.conv2"));
            var t = b.Linear(Rows(y), "rec.head.fc1.weight", "rec.head.fc1.bias");
            return b.Linear(t, "rec.head.fc2.weight", "rec.head.fc2.bias");
        }

        // The PP-OCRv6 small / medium SVTR neck (#859) over [1, C, 1, w]: r = conv.0(x), y = conv.1(x), y + conv.2(y) (depthwise), the SVTR blocks and norm,
        // plus r; every convolution followed by the SVTR activation (SiLU). Returns the step rows [w, hidden].
        private Value SvtrV6(Value x)
        {
            var b = _b;
            string act = src.Get(A + "svtr.activation", "silu");
            var residual = TowerBlocks.Activation(b, Conv(b, x, "rec.svtr.conv.0"), act);
            var y = TowerBlocks.Activation(b, Conv(b, x, "rec.svtr.conv.1"), act);
            y = b.Add(y, TowerBlocks.Activation(b, Conv(b, y, "rec.svtr.conv.2", groups: (int)y.Shape[1].Fixed), act));
            var t = SvtrBlocks(Rows(y));
            return b.Add(t, Rows(residual));
        }

        // The SVTR neck over [1, C, h, w]; returns the h·w step rows [h·w, hidden] after the last convolutions.
        private Value Svtr(Value x)
        {
            var b = _b;
            long h = x.Shape[2].Fixed;
            long w = x.Shape[3].Fixed;
            var residual = x;
            var y = b.Silu(Conv(b, x, "rec.svtr.conv.0"));
            y = b.Silu(Conv(b, y, "rec.svtr.conv.1"));
            long hidden = y.Shape[1].Fixed;
            long rows = h * w;
            var t = SvtrBlocks(b.Contiguous(b.Permute(b.Reshape(y, hidden, rows), 1, 0)));
            y = b.Reshape(b.Contiguous(b.Permute(t, 1, 0)), 1, hidden, h, w);
            y = b.Silu(Conv(b, y, "rec.svtr.conv.2"));
            y = b.Silu(Conv(b, b.Concat(1, residual, y), "rec.svtr.conv.3"));
            y = b.Silu(Conv(b, y, "rec.svtr.conv.4"));
            long channels = y.Shape[1].Fixed;
            return b.Contiguous(b.Permute(b.Reshape(y, channels, rows), 1, 0));
        }

        // The SVTR pre-norm blocks and the final norm over the rows [n, hidden].
        private Value SvtrBlocks(Value t)
        {
            var b = _b;
            int heads = src.Get(A + "svtr.heads", 8);
            int depth = src.Get(A + "svtr.depth", 2);
            float eps = src.Get(A + "svtr.eps", 1e-6f);
            string act = src.Get(A + "svtr.activation", "silu");
            long rows = t.Shape[0].Fixed;
            long hidden = t.Shape[1].Fixed;
            long headSize = hidden / heads;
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

            return TowerBlocks.LayerNorm(b, t, "rec.svtr.norm", eps);
        }

    }
}
