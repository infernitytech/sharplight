using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Channel concatenations of convolutions over a batch (#424): each convolution stores its batch-strided slice of the
/// concatenation directly (conv_cm, conv_cl, conv_gemm and the split-K reduce, conv_dw, conv_narrow, alone and with fused
/// epilogues, a residual one included), so the concatenation needs no launch. Batches 3, 3 (other inputs: the arena is reused)
/// and 1 of a symbolic batch, against the CPU oracle. Slices that convs and pools also read stay in place; one read by an
/// elementwise op is copied.
/// </summary>
public sealed class ConcatSliceConvTests
{
    private static Value Conv(TG tg, Value x, int c, int o, int k, int groups = 1, int stride = 1)
    {
        var w = tg.RandW("w" + tg.Weights.Count, DataType.F32, 0.5f / MathF.Sqrt(c / groups * k * k), o, c / groups, k, k);
        var attrs = Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { k / 2, k / 2, k / 2, k / 2 }),
            ("dilations", new long[] { 1, 1 }), ("groups", (long)groups));
        return tg.B.Emit1("Conv", [x, w, tg.RandW("b" + tg.Weights.Count, DataType.F32, 0.5f, o)], attrs);
    }

    /// <summary>
    /// Two feature levels: a 16x16 map whose concatenation takes a plain conv, two chained ReLU epilogues (the first read by the
    /// second conv, the second by a depthwise conv with SiLU and a max pool), a narrow conv (4 outputs) and a residual epilogue; an 8x8 map of 256 channels whose long-K convs split K (reduce stores the slice).
    /// <paramref name="shared"/> also reads one conv output elsewhere, so that slice is copied.
    /// </summary>
    private static (ComputeGraph Graph, Step[] Steps) Build(bool shared)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, 32, 16, 16);
        var r = tg.InF("r", TG.T, 16, 16, 16);
        var deep = tg.InF("deep", TG.T, 256, 8, 8);
        var plain = Conv(tg, x, 32, 48, 3);
        // An HGNet / DenseNet chain: each slice also feeds the next conv (and a max pool), which read it through its strides.
        var first = tg.B.Unary("Relu", Conv(tg, x, 32, 64, 1));
        var second = tg.B.Unary("Relu", Conv(tg, first, 64, 32, 3));
        var cat = tg.B.Concat(1,
            plain,
            first,
            second,
            tg.B.Unary("Silu", Conv(tg, second, 32, 32, 3, groups: 32)),
            Conv(tg, x, 32, 4, 3),
            tg.B.Add(Conv(tg, x, 32, 16, 3), r));
        tg.B.Output("y", tg.B.Scale(cat, 1.5f, 0.25f));
        var pool = Attributes.From(("mode", "max"), ("kernel", new long[] { 2, 2 }), ("strides", new long[] { 2, 2 }), ("pads", new long[] { 0, 0, 0, 0 }),
            ("dilations", new long[] { 1, 1 }), ("ceil_mode", false), ("count_include_pad", false));
        tg.B.Output("pooled", tg.B.Emit1("Pool", [second], pool));
        if (shared)
        {
            tg.B.Output("plain", tg.B.Mul(plain, plain));
        }

        var deepCat = tg.B.Concat(1, Conv(tg, deep, 256, 64, 3), tg.B.Unary("Relu", Conv(tg, deep, 256, 32, 1)), Conv(tg, deep, 256, 128, 3));
        tg.B.Output("deep_y", tg.B.Scale(deepCat, 2f));
        int[] batches = [3, 3, 1];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Rnd.F((long)n * 32 * 256, 10 + i)), (r, Rnd.F((long)n * 16 * 256, 20 + i)),
            (deep, Rnd.F((long)n * 256 * 64, 30 + i)))).ToArray();
        return (tg.B.Build(), steps);
    }

    private static void Check(string what, bool shared, double tolerance, IReadOnlySet<string>? disabled = null, bool reduced = false)
    {
        var (g, steps) = Build(shared);
        ICompiledSegment? segment = null;
        Diff.Check("Concat.conv-slices", g, steps, atol: tolerance, rtol: tolerance, maxTokens: 3, what: what, disabledFeatures: disabled,
            allowReducedPrecision: reduced, inspect: m =>
            {
                segment = m.Segments[0];
                switch (segment)
                {
                    case VulkanSegment vulkan:
                        vulkan.Profile = true;
                        break;
                    case CudaSegment cuda:
                        cuda.Profile = true;
                        break;
                }
            });
        IReadOnlyCollection<string>? names = segment switch
        {
            VulkanSegment vulkan => vulkan.ProfileData.Keys,
            CudaSegment cuda => cuda.ProfileData.Keys,
            _ => null,
        };
        if (names is not null && DiagnosticSwitchesOn())
        {
            var concats = names.Where(n => n.StartsWith("concat", StringComparison.Ordinal)).ToList();
            Assert.True(shared ? concats.Count > 0 : concats.Count == 0, $"{what}: concat launches [{string.Join("; ", concats)}] among [{string.Join("; ", names)}]");
        }
    }

    /// <summary>True unless SHARPLIGHT_NO_CONCAT_IN_PLACE turns the slices off (then every concatenation copies).</summary>
    private static bool DiagnosticSwitchesOn() => Environment.GetEnvironmentVariable("SHARPLIGHT_NO_CONCAT_IN_PLACE") is null or "" or "0";

    /// <summary>The device's default kernels: conv_cm (split-f16 / bf16 forms) where it has matrix features.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ConvsWrittenIntoChannelConcat(bool shared) => Check(shared ? "shared" : "default", shared, 1e-4);

    /// <summary>Without matrix features: the SIMT conv_gemm, its split-K reduce, conv_dw and conv_narrow.</summary>
    [Fact]
    public void SimtConvsWrittenIntoChannelConcat()
        => Check("simt", shared: false, 1e-4, new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixBF16 });

    /// <summary>Reduced precision: channels-last conv_cl and 16-bit products (tolerance of the operands' f16 rounding).</summary>
    [Fact]
    public void ReducedPrecisionConvsWrittenIntoChannelConcat() => Check("reduced", shared: false, 3e-2, reduced: true);
}
