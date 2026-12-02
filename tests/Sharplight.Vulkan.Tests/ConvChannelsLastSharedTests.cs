using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The plain channels-last 16-bit inputs of reduced precision's conv_cl convolutions written once per value (#575, benchmarks §311):
/// producers (conv_cl's store or split-K reduce, a conv_cm stem, conv_dw, pool, Resize) store the readers' f16 (bf16) items themselves
/// (<c>YS_PLAIN</c>: " cl out only" when nothing else reads the f32 output, " +cl out" when something does), several readers share one
/// staging, and the parts of channel concatenations read by conv_cl (C2f / SPPF blocks) are written into their channel ranges by
/// their producers, so neither the parts nor the concatenation are staged; readers of a part read its range. Against the f32 CPU
/// oracle at f16 tolerances (twice the single conv's for two convolutions in a row); with <c>SHARPLIGHT_CONV_CL_SHARED</c> set the
/// launch checks are skipped (every conv stages its own input with <c>=0</c>).
/// </summary>
public sealed class ConvChannelsLastSharedTests
{
    private static Value Conv(TG tg, Value x, int c, int o, int k, int stride, int pad, int groups, string? name = null)
    {
        var w = tg.RandW("w" + tg.Weights.Count, DataType.F32, 0.5f / MathF.Sqrt(c / groups * k * k), o, c / groups, k, k);
        var attrs = Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }),
            ("dilations", new long[] { 1, 1 }), ("groups", (long)groups));
        return tg.B.Emit1("Conv", [x, w, tg.RandW("b" + tg.Weights.Count, DataType.F32, 0.5f, o)], attrs, name);
    }

    /// <summary>
    /// A staging launch of conv_cl's input: a conv's own stage, a concatenation's (or its part's) stage or a source's channels-last copy.
    /// </summary>
    private static bool IsStaging(string label)
        => label.Contains(" stage channels-last", StringComparison.Ordinal) || label.EndsWith(" channels-last copy", StringComparison.Ordinal)
           || label.StartsWith("concat ", StringComparison.Ordinal) && label.Contains("channels-last", StringComparison.Ordinal);

    private static void Check(string op, ComputeGraph g, IReadOnlyList<Step> steps, double atol, double rtol, string what, string? launched, int stages,
        bool bf16 = false)
    {
        ICompiledSegment? segment = null;
        IReadOnlySet<string>? disabled = bf16 ? new HashSet<string> { DeviceFeatures.MatrixF16 } : null;
        Diff.Check(op, g, steps, atol: atol, rtol: rtol, maxTokens: 2, allowReducedPrecision: true, disabledFeatures: disabled, what: what, inspect: m =>
        {
            segment = m.Segments[0];
            ConvChannelsLastTests.SetProfile(segment);
        });
        var features = Gpu.Device!.Info.Features;
        bool supported = bf16 ? features.Contains(DeviceFeatures.MatrixBF16) && features.Contains(DeviceFeatures.BFloat16)
            : features.Contains(DeviceFeatures.MatrixF16) && features.Contains(DeviceFeatures.Float16);
        if (!supported || segment is null || FeatureToggles.Read("SHARPLIGHT_CONV_CL_SHARED") is not null || ConvChannelsLastTests.LaunchLabels(segment) is not { } labels)
        {
            return;
        }

        var all = labels.ToList();
        Assert.True(all.Any(l => l.Contains("channels-last", StringComparison.Ordinal) && l.StartsWith("conv ", StringComparison.Ordinal)),
            $"no conv_cl among: {string.Join("; ", all)}");
        if (launched is not null)
        {
            Assert.True(all.Any(l => l.Contains(launched, StringComparison.Ordinal)), $"no {launched} among: {string.Join("; ", all)}");
        }

        var staged = all.Where(IsStaging).ToList();
        Assert.True(staged.Count == stages, $"{staged.Count} stagings (expected {stages}): {string.Join("; ", staged)}");
    }

    /// <summary>
    /// A convolution reading another producer's output. Readers: "one" y1 → c2; "two" y1 → c2 and c3 (one write for both); "add" c2(y1)
    /// + y1 (the f32 output is read too); "output" y1 is also a graph output; "input" the graph input read by two convs (one shared
    /// staging, no producer). Producers: "conv" (conv_cl; the 512-channel 7x7 map splits K: the reduce writes the form; groups),
    /// "dw" (depthwise conv_dw), "maxpool" / "avgpool" (3x3 stride 2), "resize" (nearest 2x), "stem" (conv_cm: 3 input channels, SiLU).
    /// One staging: the first conv's own input (the graph input); none for the other producers.
    /// </summary>
    [Theory]
    [InlineData(64, 20, 64, "one", "conv")]
    [InlineData(64, 20, 24, "one", "conv")]          // 24 outputs: partial tile rows
    [InlineData(512, 7, 512, "one", "conv")]         // split-K: the reduce writes the form
    [InlineData(512, 7, 64, "two", "conv")]
    [InlineData(64, 20, 64, "add", "conv")]
    [InlineData(64, 20, 64, "output", "conv")]
    [InlineData(64, 20, 64, "input", "conv")]
    [InlineData(64, 17, 64, "one", "dw")]
    [InlineData(24, 20, 24, "two", "dw")]            // 24 channels: 8-channel tiles
    [InlineData(64, 17, 64, "one", "maxpool")]
    [InlineData(24, 17, 24, "two", "avgpool")]
    [InlineData(64, 10, 64, "one", "resize")]
    [InlineData(3, 40, 16, "one", "stem")]
    [InlineData(3, 21, 32, "output", "stem")]
    public void InputWrittenOnce(int c, int hw, int o, string readers, string producer)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        int stages = producer == "conv" ? 1 : 0;
        if (readers == "input")
        {
            tg.B.Output("y", Conv(tg, x, c, o, 3, 1, 1, 1, name: "c2"));
            tg.B.Output("z", Conv(tg, x, c, 32, 1, 1, 0, 1, name: "c3"));
        }
        else
        {
            var pool = Attributes.From(("mode", producer == "avgpool" ? "avg" : "max"), ("kernel", new long[] { 3, 3 }), ("strides", new long[] { 2, 2 }),
                ("pads", new long[] { 1, 1, 1, 1 }));
            var resize = Attributes.From(("size", new long[] { 2 * hw, 2 * hw }), ("mode", "nearest"), ("coord", "asymmetric"), ("nearest_mode", "floor"));
            Value Stem()
            {
                var stem = Conv(tg, x, c, o, 3, hw > 30 ? 2 : 1, 1, 1, name: "c1");
                return tg.B.Mul(stem, tg.B.Unary("Sigmoid", stem));
            }

            var y1 = producer switch
            {
                "conv" => tg.B.Unary("Relu", Conv(tg, x, c, o, 3, 1, 1, 1, name: "c1")),
                "dw" => tg.B.Unary("Relu", Conv(tg, x, c, o, 3, 1, 1, c, name: "c1")),
                "resize" => tg.B.Emit1("Resize", [x], resize),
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
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Rnd.F((long)n * c * hw * hw, 150 + i)))).ToArray();
        string? launched = readers switch
        {
            "input" => null,
            "add" or "output" => "+cl out",
            _ => "cl out only",
        };
        Check("Conv.channels-last.shared", tg.B.Build(), steps, 4e-2, 2e-2, $"C={c} {hw}x{hw} O={o} {readers} {producer}", launched,
            readers == "input" ? 1 : stages);
    }

    /// <summary>bf16 operands (devices without f16 matrices): the producer stores bf16 items (<c>YS_BF16</c>), rounded as conv_cl_stage.</summary>
    [Fact]
    public void BFloat16InputWrittenOnce()
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, 64, 20, 20);
        var y1 = tg.B.Unary("Relu", Conv(tg, x, 64, 64, 3, 1, 1, 1, name: "c1"));
        tg.B.Output("y", Conv(tg, y1, 64, 96, 3, 1, 1, 1, name: "c2"));
        Check("Conv.channels-last.shared.bf16", tg.B.Build(), [new Step(1, 0, (x, Rnd.F(64L * 20 * 20, 160)))], 1.6e-1, 8e-2, "bf16", "cl out only", 1, bf16: true);
    }

    /// <summary>
    /// Channel concatenations of producer outputs read by a conv_cl convolution: "c2f" as yolov10n's C2f blocks (a conv's output
    /// sliced into halves that are the first two parts, the second half read by a conv whose residual output is the third part and
    /// by the fourth part's conv); "sppf" a conv and two 5x5 max pools of it; "add" two conv parts, the first also read by an Add;
    /// "output" two conv parts, the second a segment output; "split" a 512-channel 7x7 map (split-K: the reduce writes its range)
    /// and a 64-channel part; "mixed" a conv part, a Sigmoid part (staged into its range) and a depthwise part. Stagings: the graph
    /// input's (one per conv reading it) and the Sigmoid part's.
    /// </summary>
    [Theory]
    [InlineData("c2f", 64, 20)]
    [InlineData("c2f", 32, 17)]
    [InlineData("sppf", 64, 20)]
    [InlineData("add", 64, 20)]
    [InlineData("output", 64, 20)]
    [InlineData("split", 512, 7)]
    [InlineData("mixed", 64, 17)]
    public void ConcatPartsWrittenInPlace(string shape, int c, int hw)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, c, hw, hw);
        Value Silu(Value v) => tg.B.Mul(v, tg.B.Unary("Sigmoid", v));
        Value concat;
        int channels;
        int stages = 1;
        string launched = "cl out only";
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
                launched = "+cl out";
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
                launched = "+cl out";
                break;
            }

            case "add":
            {
                var y1 = Silu(Conv(tg, x, c, 32, 3, 1, 1, 1, name: "c1"));
                concat = tg.B.Concat(1, y1, Silu(Conv(tg, x, c, 32, 1, 1, 0, 1, name: "c2")));
                tg.B.Output("sum", tg.B.Add(y1, tg.B.Unary("Tanh", y1)));
                channels = 64;
                launched = "+cl out";
                break;
            }

            case "output":
            {
                var y2 = Silu(Conv(tg, x, c, 32, 1, 1, 0, 1, name: "c2"));
                concat = tg.B.Concat(1, Silu(Conv(tg, x, c, 32, 3, 1, 1, 1, name: "c1")), y2);
                tg.B.Output("y2", y2);
                channels = 64;
                launched = "+cl out";
                break;
            }

            case "mixed":
                concat = tg.B.Concat(1, Silu(Conv(tg, x, c, 24, 3, 1, 1, 1, name: "c1")), tg.B.Unary("Sigmoid", x),
                    tg.B.Unary("Relu", Conv(tg, x, c, c, 3, 1, 1, c, name: "dw")));
                channels = 24 + 2 * c;
                stages = 2;
                break;
            default:
                concat = tg.B.Concat(1, Silu(Conv(tg, x, c, 512, 3, 1, 1, 1, name: "c1")), Silu(Conv(tg, x, c, 64, 1, 1, 0, 1, name: "c2")));
                channels = 576;
                break;
        }

        tg.B.Output("y", Conv(tg, concat, channels, 64, 3, 1, 1, 1, name: "reader"));
        int[] batches = [1, 2];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Rnd.F((long)n * c * hw * hw, 170 + i)))).ToArray();
        Check("Conv.channels-last.shared.concat", tg.B.Build(), steps, 6e-2, 3e-2, $"{shape} C={c} {hw}x{hw}", launched, stages);
    }
}
