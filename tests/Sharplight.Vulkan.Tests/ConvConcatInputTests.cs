using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Channel concatenations read only by convolutions (#465): conv_cm reads the input channels from the concatenation's two parts
/// (<c>X2_C0</c>), so the concatenation has no launch. A ConvGRU step as in RAFT (<c>cat([h, x])</c> read by the 1x5 / 5x1 z and r
/// convs, <c>cat([r * h, x])</c> by the q conv, x itself a concatenation shared by both), a second part that is a strided channel
/// slice of a wider tensor, and a total channel count that is no multiple of 8 (per-value tap-major loads). Batches 3, 3 (other
/// inputs) and 1 of a symbolic batch, against the CPU oracle.
/// </summary>
public sealed class ConvConcatInputTests
{
    private static Value Conv(TG tg, Value x, long c, long o, long kh, long kw)
    {
        var w = tg.RandW("w" + tg.Weights.Count, DataType.F32, 0.5f / MathF.Sqrt(c * kh * kw), o, c, kh, kw);
        var attrs = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { kh / 2, kw / 2, kh / 2, kw / 2 }),
            ("dilations", new long[] { 1, 1 }), ("groups", 1L));
        return tg.B.Emit1("Conv", [x, w, tg.RandW("b" + tg.Weights.Count, DataType.F32, 0.5f, o)], attrs);
    }

    private static (ComputeGraph Graph, Step[] Steps) Build()
    {
        var tg = new TG();
        var context = tg.InF("context", TG.T, 32, 12, 20);
        var motion = tg.InF("motion", TG.T, 30, 12, 20);
        var hidden = tg.InF("hidden", TG.T, 32, 12, 20);
        var wide = tg.InF("wide", TG.T, 64, 12, 20);

        // x = cat(relu(context), relu(motion), flow): read by both GRU concatenations.
        var flow = tg.B.Unary("Tanh", Conv(tg, context, 32, 2, 3, 3));
        var x = tg.B.Concat(1, tg.B.Unary("Relu", context), tg.B.Unary("Relu", Conv(tg, motion, 30, 30, 3, 3)), flow);
        var h = tg.B.Unary("Tanh", hidden);
        var hx = tg.B.Concat(1, h, x);
        var z = tg.B.Unary("Sigmoid", Conv(tg, hx, 96, 32, 1, 5));
        var r = tg.B.Unary("Sigmoid", Conv(tg, hx, 96, 32, 1, 5));
        var rhx = tg.B.Concat(1, tg.B.Mul(r, h), x);
        var q = tg.B.Unary("Tanh", Conv(tg, rhx, 96, 32, 1, 5));
        var next = tg.B.Add(tg.B.Mul(tg.B.Sub(tg.B.Scale(z, 0f, 1f), z), h), tg.B.Mul(z, q));
        tg.B.Output("h1", next);

        // The second part a channel slice of a wider tensor (batch stride 64 maps), 5x1 taps.
        var sliced = tg.B.Concat(1, tg.B.Unary("Relu", next), tg.B.Slice(wide, 1, 16, 40));
        tg.B.Output("sliced", Conv(tg, sliced, 72, 24, 5, 1));

        // 32 + 98 = 130 channels: tap-major items step channel by channel across the parts.
        var odd = tg.B.Concat(1, h, tg.B.Unary("Relu", tg.B.Concat(1, wide, tg.B.Slice(motion, 1, 0, 30), tg.B.Slice(context, 1, 0, 4))));
        tg.B.Output("odd", Conv(tg, odd, 130, 40, 3, 3));

        int[] batches = [3, 3, 1];
        var steps = batches.Select((n, i) => new Step(n, 0, (context, Rnd.F((long)n * 32 * 240, 10 + i)), (motion, Rnd.F((long)n * 30 * 240, 20 + i)),
            (hidden, Rnd.F((long)n * 32 * 240, 30 + i)), (wide, Rnd.F((long)n * 64 * 240, 40 + i)))).ToArray();
        return (tg.B.Build(), steps);
    }

    private static void Check(string what, bool elided, IReadOnlySet<string>? disabled = null, MatrixPrecision precision = MatrixPrecision.Strict,
        bool reduced = false, double tolerance = 1e-4, string partsMarker = " cm parts")
    {
        var (g, steps) = Build();
        ICompiledSegment? segment = null;
        Diff.Check("Concat.conv-inputs", g, steps, atol: tolerance, rtol: tolerance, maxTokens: 3, what: what, disabledFeatures: disabled, precision: precision,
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
        IReadOnlyCollection<string>? launches = segment switch
        {
            VulkanSegment vulkan => vulkan.ProfileData.Keys,
            CudaSegment cuda => cuda.ProfileData.Keys,
            _ => null,
        };
        if (launches is null || !SwitchOn())
        {
            return;
        }

        // Conv launches reading the parts carry "cm parts" (conv_cm) or their staging launches "channels-last ... part" (conv_cl); the
        // only concatenation that may still launch is x (a part itself, materialized: its inputs are computed in place where they can be).
        var concats = launches.Where(l => l.StartsWith("concat", StringComparison.Ordinal) && l.EndsWith("T=3", StringComparison.Ordinal)
                                          && !l.Contains("channels-last", StringComparison.Ordinal)).ToList();
        bool parts = launches.Any(l => l.Contains(partsMarker, StringComparison.Ordinal));
        Assert.True(elided ? parts && concats.Count <= 1 : !parts,
            $"{what}: concats [{string.Join("; ", concats)}] among [{string.Join("; ", launches)}]");
    }

    /// <summary>True unless SHARPLIGHT_NO_CONV_CONCAT_INPUTS turns the plan off.</summary>
    private static bool SwitchOn() => Environment.GetEnvironmentVariable("SHARPLIGHT_NO_CONV_CONCAT_INPUTS") is null or "" or "0";

    /// <summary>The device's default kernels: conv_cm reads the parts.</summary>
    [Fact]
    public void ConvsReadConcatParts()
    {
        Gpu.Require();
        bool matrix = Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixF16) || Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixBF16);
        Check("default", elided: matrix);
    }

    /// <summary>
    /// Fast matrix precision (#537): where conv_cl's scaled form is on (CUDA by default) the convs take it, and its staging pass stages
    /// each part into its channel range (with the items' exponent bytes), so the concatenations still have no launch of their own.
    /// </summary>
    [Fact]
    public void FastPrecisionConvsStageConcatParts()
    {
        Gpu.Require();
        bool scaled = ConvChannelsLastScaledTests.Enabled && Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixF16);
        Check("fast", elided: scaled, precision: MatrixPrecision.Fast, tolerance: 2e-3, partsMarker: "stage channels-last scaled part");
    }

    /// <summary>
    /// Reduced precision (#537): the conv_cl convs reading <c>cat([h, x])</c> (two readers, which the channels-last concatenation
    /// planning leaves alone) stage its parts; the single-reader concatenations stay with that planning.
    /// </summary>
    [Fact]
    public void ReducedPrecisionConvsStageConcatParts()
    {
        Gpu.Require();
        bool matrix = Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixF16) || Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixBF16);
        Check("reduced", elided: matrix, reduced: true, tolerance: 2e-2, partsMarker: "stage channels-last part");
    }

    /// <summary>Without matrix features (SIMT conv_gemm) the concatenations are materialized as before.</summary>
    [Fact]
    public void SimtConvsKeepConcats() => Check("simt", elided: false, new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixBF16 });
}
