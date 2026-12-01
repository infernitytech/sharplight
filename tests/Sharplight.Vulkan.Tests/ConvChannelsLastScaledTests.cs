using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Fast matrix precision (<see cref="MatrixPrecision.Fast"/>) convolutions over channels-last f16 activations with per-item exponents
/// (conv_cl's scaled form): every 8-channel item is staged scaled by its own power of two, and the kernel rescales them per K step
/// and 16-pixel block, so the products keep TF32's range and about its precision (11 significant bits per input). Against the f32 CPU
/// oracle at TF32-class tolerances: tiles with one to four blocks per subgroup, partial tiles, groups, strides, dilation, no padding,
/// K splits, a symbolic batch, magnitudes far outside f16's range, channels whose magnitudes grow and shrink along K (the block scale
/// moves and converts the accumulators), all-zero channels and a fused residual epilogue. Each case checks that the scaled kernel ran
/// where it is on (by default on CUDA; with <c>SHARPLIGHT_CONV_CL_SCALED=1</c> on Vulkan too, where the default runs conv_cm's scaled
/// form, #468) and the device has f16 matrices.
/// </summary>
public sealed class ConvChannelsLastScaledTests
{
    /// <summary>Whether the test device's fast-precision convolutions may take the scaled form (the lowering's default, or the toggle).</summary>
    internal static bool Enabled => FeatureToggles.Read("SHARPLIGHT_CONV_CL_SCALED") is { } toggle
        ? toggle != "0"
        : Gpu.Device!.Info.Provider == CudaProvider.ProviderName;

    private static Value Conv(TG tg, Value x, int c, int o, int k, int stride, int pad, int groups, int dilation = 1, string? name = null)
    {
        var w = tg.RandW("w" + tg.Weights.Count, DataType.F32, 0.5f / MathF.Sqrt(c / groups * k * k), o, c / groups, k, k);
        var attrs = Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }),
            ("dilations", new long[] { dilation, dilation }), ("groups", (long)groups));
        return tg.B.Emit1("Conv", [x, w, tg.RandW("b" + tg.Weights.Count, DataType.F32, 0.5f, o)], attrs, name);
    }

    /// <summary>
    /// The activations of a case: uniform in [-scale, scale), with <paramref name="spread"/> "ramp" multiplying channel c by
    /// 2^(c mod 64 / 4 - 8) (item exponents rise along each tap's channels and fall at the next tap), "zero" clearing every
    /// other 8-channel item and the first 16 channels, "wide" a random power of two in [2^-12, 2^12] per value.
    /// </summary>
    private static float[] Data(int n, int c, int hw, int seed, string spread, float scale)
    {
        var data = Rnd.F((long)n * c * hw * hw, seed, scale);
        var rng = new Random(seed + 1);
        for (int i = 0; i < data.Length; i++)
        {
            int channel = i / (hw * hw) % c;
            data[i] = spread switch
            {
                "ramp" => MathF.ScaleB(data[i], channel % 64 / 4 - 8),
                "zero" => channel < 16 || channel / 8 % 2 == 1 ? 0f : data[i],
                "wide" => MathF.ScaleB(data[i], rng.Next(-12, 13)),
                _ => data[i],
            };
        }

        return data;
    }

    private static void Check(string op, ComputeGraph g, IReadOnlyList<Step> steps, double atol, double rtol, string what, string? alsoLaunched = null,
        int? maxStages = null, bool exactStages = false)
    {
        ICompiledSegment? segment = null;
        Diff.Check(op, g, steps, atol: atol, rtol: rtol, maxTokens: 2, precision: MatrixPrecision.Fast, what: what, inspect: m =>
        {
            segment = m.Segments[0];
            ConvChannelsLastTests.SetProfile(segment);
        });
        var features = Gpu.Device!.Info.Features;
        if (Enabled && features.Contains(DeviceFeatures.MatrixF16) && features.Contains(DeviceFeatures.Float16) && segment is not null
            && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            Assert.True(names.Any(n => n.Contains("scaled-f16 channels-last", StringComparison.Ordinal)), $"no scaled conv_cl among: {string.Join("; ", names)}");
            if (FeatureToggles.Read("SHARPLIGHT_CONV_CL_SCALED_SHARED") is null)
            {
                if (alsoLaunched is not null)
                {
                    Assert.True(names.Any(n => n.Contains(alsoLaunched, StringComparison.Ordinal)), $"no {alsoLaunched} among: {string.Join("; ", names)}");
                }

                if (maxStages is { } most)
                {
                    // Launch labels "conv <output> stage channels-last scaled[ part]": one per staging (the profile keys drop the output).
                    var stages = (ConvChannelsLastTests.LaunchLabels(segment) ?? []).Where(n => n.Contains("stage channels-last scaled", StringComparison.Ordinal)).ToList();
                    Assert.True(exactStages ? stages.Count == most : stages.Count <= most, $"{stages.Count} stagings: {string.Join("; ", stages)}");
                }
            }
        }
    }

    [Theory]
    [InlineData(64, 20, 96, 3, 1, 1, 1, 1, "none", 1f)]       // partial channel and pixel tiles, split-K
    [InlineData(64, 64, 64, 3, 1, 1, 1, 1, "none", 1f)]       // 128-pixel tiles: four blocks per subgroup
    [InlineData(128, 24, 256, 1, 1, 0, 1, 1, "none", 1f)]     // 1x1, no padding, two 128-row tiles
    [InlineData(64, 17, 64, 3, 2, 1, 2, 1, "none", 1f)]       // groups of 32 channels, stride 2
    [InlineData(24, 30, 64, 5, 1, 2, 1, 1, "none", 1f)]       // 24 channels: k groups cross taps within a step
    [InlineData(64, 28, 128, 3, 1, 2, 1, 2, "none", 1f)]      // dilation 2
    [InlineData(256, 7, 128, 3, 1, 1, 1, 1, "none", 1f)]      // 49 pixels, less than one tile
    [InlineData(384, 40, 128, 3, 1, 0, 1, 1, "none", 1f)]     // no padding, long K
    [InlineData(32, 20, 64, 1, 1, 0, 1, 1, "none", 1f)]       // K 32: 32-value steps (64 from 64-value reductions)
    [InlineData(64, 20, 96, 3, 1, 1, 1, 1, "none", 1e6f)]     // beyond f16's range
    [InlineData(64, 20, 96, 3, 1, 1, 1, 1, "none", 1e-6f)]    // below f16's normal range
    [InlineData(128, 24, 128, 3, 1, 1, 1, 1, "ramp", 1f)]     // the block scale moves along K
    [InlineData(64, 64, 64, 3, 1, 1, 1, 1, "zero", 1f)]       // all-zero items and leading all-zero steps
    [InlineData(64, 16, 64, 3, 1, 1, 1, 1, "wide", 1f)]       // magnitudes spread over 24 binades
    public void MatchesF32(int c, int hw, int o, int k, int stride, int pad, int groups, int dilation, string spread, float scale)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        tg.B.Output("y", Conv(tg, x, c, o, k, stride, pad, groups, dilation));
        int[] batches = [1, 2];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Data(n, c, hw, 110 + i, spread, scale)))).ToArray();
        // TF32-class error: ~1e-3 of the summed term magnitudes (the "wide" terms reach 2^12).
        double magnitude = spread switch { "ramp" => 256, "wide" => 4096, _ => 1 } * scale;
        Check("Conv.channels-last.scaled", tg.B.Build(), steps, 2e-3 * magnitude, 1e-3,
            $"C={c} {hw}x{hw} O={o} k{k} s{stride} p{pad} g{groups} d{dilation} {spread} x{scale}");
    }

    /// <summary>A residual add and ReLU fused into the scaled convolution's store (the bottleneck blocks of ResNets).</summary>
    [Fact]
    public void FusedResidual()
    {
        const int c = 64;
        const int hw = 18;
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        var r = tg.InF("r", TG.T, 128, hw, hw);
        tg.B.Output("y", tg.B.Unary("Relu", tg.B.Add(Conv(tg, x, c, 128, 1, 1, 0, 1), r)));
        var step = new Step(1, 0, (x, Data(1, c, hw, 120, "ramp", 1f)), (r, Rnd.F(128L * hw * hw, 121)));
        Check("Conv.channels-last.scaled.residual", tg.B.Build(), [step], 1e-2 * 256, 5e-3, "residual");
    }

    /// <summary>
    /// Convolutions reading another scaled convolution's output (#542): the producer's store, or its split-K reduce, writes the
    /// readers' scaled channels-last input itself (" scaled out only" when nothing else reads the f32 output, " +scaled out" when
    /// something does), and several scaled readers of one value share one staging. Chains: "one" conv1 → conv2; "two" conv1 → conv2
    /// and conv3; "add" conv2(y1) + y1 (the f32 output is read too); "output" y1 is also a graph output; "input" the graph input read
    /// by two convs (one shared stage, no producer). The split-K case is the 512-channel 7x7 map. Depthwise producers (groups ==
    /// channels, conv_dw) and pooling producers (<paramref name="producer"/> "maxpool" / "avgpool": 3x3, stride 2) write the form in
    /// tiles of 16 or 8 channels (#566), and so do Resize producers ("resize" nearest / "linear-resize" bilinear 2x upsampling, #573).
    /// "residual" (#573): the value is Add(shortcut conv, project conv) with the shortcut first and read by another conv too
    /// (mobilenetv2's first residual of a stage), which must still become the project conv's store epilogue and write the form.
    /// "stem" (#587): a conv on conv_cm (input channels that are not whole 8-channel items, as an RGB stem) with a fused SiLU, whose
    /// store writes the form too.
    /// One staging at most: the scaled producer's own input (the graph input); none where the producer is depthwise, a pool, a Resize
    /// or a conv_cm stem.
    /// </summary>
    [Theory]
    [InlineData(64, 20, 64, 1, "one")]       // conv_cl store, both 8-channel items of a pixel per lane
    [InlineData(64, 20, 24, 1, "one")]       // 24 outputs: partial tile rows; reduce with 8 channels per workgroup row
    [InlineData(512, 7, 512, 1, "one")]      // small map: split-K, the reduce writes the form
    [InlineData(512, 7, 64, 1, "two")]       // two readers of one producer
    [InlineData(64, 20, 64, 2, "one")]       // producer in groups of 32 channels
    [InlineData(64, 20, 64, 1, "add")]       // the f32 output is read by the Add too
    [InlineData(64, 20, 64, 1, "output")]    // and is a segment output
    [InlineData(64, 20, 64, 1, "input")]     // two readers of the graph input
    [InlineData(64, 17, 64, 64, "one")]      // depthwise producer: 16-channel tiles, a partial pixel tile
    [InlineData(24, 20, 24, 24, "two")]      // depthwise, 24 channels: 8-channel tiles of 32 pixels
    [InlineData(64, 17, 64, 64, "add")]      // depthwise, the f32 output read too
    [InlineData(32, 20, 32, 32, "output")]   // depthwise, and a segment output
    [InlineData(64, 20, 64, 1, "one", "maxpool")]
    [InlineData(24, 17, 24, 1, "two", "avgpool")]
    [InlineData(64, 17, 64, 1, "output", "maxpool")]
    [InlineData(64, 10, 64, 1, "one", "resize")]         // nearest 2x upsample (yolov10n's FPN): 16-channel tiles
    [InlineData(24, 9, 24, 1, "two", "linear-resize")]   // bilinear, 24 channels: 8-channel tiles, partial pixel tile
    [InlineData(64, 10, 64, 1, "output", "resize")]
    [InlineData(64, 20, 64, 1, "one", "residual")]       // shortcut conv + project conv: the Add is the project conv's epilogue
    [InlineData(32, 20, 32, 1, "two", "residual")]
    [InlineData(3, 40, 16, 1, "one", "stem")]            // conv_cm producer (#587): RGB stem, 3x3 s2 + SiLU, as yolov10n's /model.0
    [InlineData(3, 20, 24, 1, "two", "stem")]            // 24 outputs: one 8-channel item in the second 16-row block
    [InlineData(3, 21, 32, 1, "output", "stem")]         // a partial pixel tile, and a segment output
    [InlineData(12, 7, 64, 1, "add", "stem")]            // small map (49 pixels per image), the f32 output read too
    public void ScaledInputWrittenOnce(int c, int hw, int o, int groups, string readers, string producer = "conv")
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        if (readers == "input")
        {
            tg.B.Output("y", Conv(tg, x, c, o, 3, 1, 1, 1, name: "c2"));
            tg.B.Output("z", Conv(tg, x, c, 32, 1, 1, 0, 1, name: "c3"));
        }
        else
        {
            var pool = Attributes.From(("mode", producer == "avgpool" ? "avg" : "max"), ("kernel", new long[] { 3, 3 }), ("strides", new long[] { 2, 2 }),
                ("pads", new long[] { 1, 1, 1, 1 }));
            var resize = Attributes.From(("size", new long[] { 2 * hw, 2 * hw }), ("mode", producer == "linear-resize" ? "linear" : "nearest"),
                ("coord", producer == "linear-resize" ? "half_pixel" : "asymmetric"), ("nearest_mode", "floor"));
            Value Residual()
            {
                // mobilenetv2's first residual of a stage (#573): Add(shortcut, project) where the shortcut is a conv output read
                // elsewhere too and comes first, so the epilogue fold must pick the project conv.
                var shortcut = Conv(tg, x, c, o, 1, 1, 0, 1, name: "c0");
                return tg.B.Add(shortcut, Conv(tg, tg.B.Unary("Relu", Conv(tg, shortcut, o, o, 3, 1, 1, 1, name: "c1a")), o, o, 1, 1, 0, 1, name: "c1b"));
            }

            Value Stem()
            {
                // yolov10n's /model.0 (#587): 3x3 conv (stride 2 on the larger maps) and SiLU, on conv_cm.
                var stem = Conv(tg, x, c, o, 3, hw > 30 ? 2 : 1, 1, 1, name: "c1");
                return tg.B.Mul(stem, tg.B.Unary("Sigmoid", stem));
            }

            var y1 = producer switch
            {
                "conv" => tg.B.Unary("Relu", Conv(tg, x, c, o, 3, 1, 1, groups, name: "c1")),
                "resize" or "linear-resize" => tg.B.Emit1("Resize", [x], resize),
                "residual" => Residual(),
                "stem" => Stem(),
                _ => tg.B.Emit1("Pool", [x], pool),
            };
            var y2 = Conv(tg, y1, o, readers == "add" ? o : 128, 3, 1, 1, 1, name: "c2");
            tg.B.Output("y", readers == "add" ? tg.B.Add(y2, y1) : y2);
            if (readers == "two")
            {
                tg.B.Output("z", Conv(tg, y1, o, 32, 1, 1, 0, 1, name: "c3"));
            }
            else if (readers == "output")
            {
                tg.B.Output("y1", y1);
            }
        }

        int[] batches = [1, 2];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Data(n, c, hw, 130 + i, "none", 1f)))).ToArray();
        string? launched = readers switch
        {
            "input" => null,
            "add" or "output" => "+scaled out",
            _ => "scaled out only",
        };
        // Two convolutions in a row: twice the single conv's TF32-class error.
        Check("Conv.channels-last.scaled.chain", tg.B.Build(), steps, 4e-3, 2e-3, $"C={c} {hw}x{hw} O={o} g{groups} {readers} {producer}", launched,
            maxStages: readers == "input" || producer == "residual" || (producer == "conv" && groups != c) ? 1 : 0);
    }

    /// <summary>
    /// Channel concatenations of conv outputs read by scaled convolutions (#567): the parts' producers (conv_cl's store or split-K
    /// reduce, conv_dw, pool) write their channel ranges of the concatenation's scaled form, so neither the parts nor the
    /// concatenation are staged, and readers of a part read its range. Shapes: "c2f" as yolov10n's C2f blocks (a conv's output sliced
    /// into halves that are the first two parts, the second half read by a conv whose residual output is the third part and by the
    /// fourth part's conv; the concatenation read by two convs); "sppf" a conv and two 5x5 max pools of it; "mixed" a conv part, a
    /// Sigmoid part (staged into its range) and a depthwise conv part; "add" two conv parts, the first also read by an Add (its f32
    /// output stored too); "output" two conv parts, the second a segment output; "split" a 512-channel 7x7 map (split-K: the reduce
    /// writes the range) and a 64-channel part; "upsample" a Resize of a strided conv's map and a conv part (#573); "psa" as yolov10n's
    /// PSA block (#574): a conv's output split into halves, the first a part, the second read by a conv and two residual Adds whose
    /// result is the second part, so the conv writes all its channels and the second part's producer writes over the second half
    /// after its reads; "psa-side" the same with the second half also read by a conv the second part does not depend on, so the halves
    /// are staged (the second once for both readers). Stagings: the graph input's (shared) and the Sigmoid part's.
    /// </summary>
    [Theory]
    [InlineData("c2f", 64, 20)]
    [InlineData("c2f", 32, 17)]
    [InlineData("sppf", 64, 20)]
    [InlineData("mixed", 64, 17)]
    [InlineData("add", 64, 20)]
    [InlineData("output", 64, 20)]
    [InlineData("split", 512, 7)]
    [InlineData("upsample", 64, 20)]
    [InlineData("psa", 64, 20)]
    [InlineData("psa-side", 64, 20)]
    public void ConcatPartsWrittenInPlace(string shape, int c, int hw)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        Value Silu(Value v) => tg.B.Mul(v, tg.B.Unary("Sigmoid", v));
        Value concat;
        int channels;
        int stages = 1;
        string launched = "scaled out only";
        switch (shape)
        {
            case "c2f":
            {
                var y = Silu(Conv(tg, x, c, c, 1, 1, 0, 1, name: "cv1"));
                var a = tg.B.Slice(y, 1, 0, c / 2);
                var b = tg.B.Slice(y, 1, c / 2, c / 2);
                var m = tg.B.Add(b, Silu(Conv(tg, Silu(Conv(tg, b, c / 2, c / 2, 3, 1, 1, 1, name: "m1")), c / 2, c / 2, 3, 1, 1, 1, name: "m2")));
                var d = Silu(Conv(tg, m, c / 2, 16, 3, 1, 1, 1, name: "m3"));
                concat = tg.B.Concat(1, a, b, m, d);
                channels = c / 2 * 3 + 16;
                tg.B.Output("z", Conv(tg, concat, channels, 32, 3, 1, 1, 1, name: "cv3"));
                break;
            }

            case "sppf":
            {
                var pool = Attributes.From(("mode", "max"), ("kernel", new long[] { 5, 5 }), ("strides", new long[] { 1, 1 }), ("pads", new long[] { 2, 2, 2, 2 }));
                var y = Silu(Conv(tg, x, c, 32, 1, 1, 0, 1, name: "cv1"));
                var p1 = tg.B.Emit1("Pool", [y], pool);
                var p2 = tg.B.Emit1("Pool", [p1], pool);
                concat = tg.B.Concat(1, y, p1, p2);
                channels = 96;
                launched = "+scaled out";
                break;
            }

            case "mixed":
                concat = tg.B.Concat(1, Silu(Conv(tg, x, c, 24, 3, 1, 1, 1, name: "c1")), tg.B.Unary("Sigmoid", x),
                    tg.B.Unary("Relu", Conv(tg, x, c, c, 3, 1, 1, c, name: "dw")));
                channels = 24 + 2 * c;
                stages = 2;
                break;
            case "add":
            {
                var y1 = Silu(Conv(tg, x, c, 32, 3, 1, 1, 1, name: "c1"));
                concat = tg.B.Concat(1, y1, Silu(Conv(tg, x, c, 32, 1, 1, 0, 1, name: "c2")));
                tg.B.Output("sum", tg.B.Add(y1, tg.B.Unary("Tanh", y1)));
                channels = 64;
                launched = "+scaled out";
                break;
            }

            case "output":
            {
                var y2 = Silu(Conv(tg, x, c, 32, 1, 1, 0, 1, name: "c2"));
                concat = tg.B.Concat(1, Silu(Conv(tg, x, c, 32, 3, 1, 1, 1, name: "c1")), y2);
                tg.B.Output("y2", y2);
                channels = 64;
                stages = 2;
                break;
            }

            case "upsample":
            {
                // yolov10n's FPN (#573): a nearest 2x upsample of a strided conv's map and a conv part; the Resize writes its range.
                var up = tg.B.Emit1("Resize", [Silu(Conv(tg, x, c, 64, 3, 2, 1, 1, name: "c1"))],
                    Attributes.From(("size", new long[] { hw, hw }), ("mode", "nearest"), ("coord", "asymmetric"), ("nearest_mode", "floor")));
                concat = tg.B.Concat(1, up, Silu(Conv(tg, x, c, 32, 1, 1, 0, 1, name: "c2")));
                channels = 96;
                break;
            }

            case "psa":
            case "psa-side":
            {
                var y = Silu(Conv(tg, x, c, c, 1, 1, 0, 1, name: "cv1"));
                var a = tg.B.Slice(y, 1, 0, c / 2);
                var b = tg.B.Slice(y, 1, c / 2, c / 2);
                var b1 = tg.B.Add(b, Conv(tg, tg.B.Unary("Relu", Conv(tg, b, c / 2, c, 1, 1, 0, 1, name: "qkv")), c, c / 2, 1, 1, 0, 1, name: "proj"));
                var b2 = tg.B.Add(b1, Conv(tg, Silu(Conv(tg, b1, c / 2, c, 1, 1, 0, 1, name: "ffn0")), c, c / 2, 1, 1, 0, 1, name: "ffn1"));
                concat = tg.B.Concat(1, a, b2);
                channels = c;
                launched = "+scaled out";
                if (shape == "psa-side")
                {
                    // Not an ancestor of b2: the second part's producer may run before it, so cv1 must not write over that range.
                    tg.B.Output("side", Conv(tg, b, c / 2, 16, 3, 1, 1, 1, name: "side"));
                    launched = "scaled out only";
                    stages = 3;
                }

                break;
            }

            default:
                concat = tg.B.Concat(1, Silu(Conv(tg, x, c, 512, 3, 1, 1, 1, name: "c1")), Silu(Conv(tg, x, c, 64, 1, 1, 0, 1, name: "c2")));
                channels = 576;
                break;
        }

        tg.B.Output("y", Conv(tg, concat, channels, 64, 3, 1, 1, 1, name: "reader"));
        int[] batches = [1, 2];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Data(n, c, hw, 140 + i, "none", 1f)))).ToArray();
        // Two or three convolutions in a row: about twice the single conv's TF32-class error.
        Check("Conv.channels-last.scaled.concat", tg.B.Build(), steps, 6e-3, 3e-3, $"{shape} C={c} {hw}x{hw}",
            FeatureToggles.Read("SHARPLIGHT_CONV_CL_SCALED_CONCAT") is null ? launched : null,
            maxStages: FeatureToggles.Read("SHARPLIGHT_CONV_CL_SCALED_CONCAT") is null ? stages : null, exactStages: true);
    }
}
