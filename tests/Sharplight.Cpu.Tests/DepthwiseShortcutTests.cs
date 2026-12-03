using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// YOLOv10 PSA / C2fCIB residuals (#330): an Add after a channels-last depthwise conv's SiLU whose addend is a Split half
/// (strided view of a concat buffer), an Add after a depthwise conv without activation whose addend is an NCHW tensor, and a
/// 1x1 conv's residual Add whose output goes into a concat. All three are conv epilogues (no Binary step), the residual conv
/// writes into its concat, and so does the Split source (#341: the ffn's write over the Split half comes after the half's last
/// reader), so no concat step is left; the results equal the NCHW lowering (channels-last off).
/// </summary>
public class DepthwiseShortcutTests
{
    private const int H = 12;
    private const int W = 20;
    private const int C = 16;

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void DepthwiseAndResidualAddsAreEpilogues(int n)
    {
        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, H, W, C);
        var zin = tg.InF("z", TestGraph.T, C, H, W);
        var pad1 = Attributes.From(("groups", (long)C), ("pads", new long[] { 1, 1, 1, 1 }));
        var cv1 = b.Emit1("Conv", [b.Permute(xin, 0, 3, 1, 2), tg.WF("w1", Kit.Rand(2 * C * C, 62, 0.3f), 2 * C, C, 1, 1)]);
        var s1 = b.Mul(cv1, b.Unary("Sigmoid", cv1));
        var a = b.Slice(s1, 1, 0, C);
        var half = b.Slice(s1, 1, C, C);

        // C2fCIB: half + SiLU(depthwise(half)).
        var dw = b.Emit1("Conv", [half, tg.WF("w2", Kit.Rand(C * 9, 63, 0.3f), C, 1, 3, 3), tg.WF("b2", Kit.Rand(C, 64), C)], pad1);
        var cib = b.Add(half, b.Mul(dw, b.Unary("Sigmoid", dw)));

        // PSA: an NCHW attention output + the positional depthwise conv, then the ffn's 1x1 conv with its residual.
        var pe = b.Emit1("Conv", [cib, tg.WF("w3", Kit.Rand(C * 9, 65, 0.3f), C, 1, 3, 3)], pad1);
        var attn = b.Add(zin, pe);
        var ffn = b.Add(attn, b.Emit1("Conv", [attn, tg.WF("w4", Kit.Rand(C * C, 66, 0.2f), C, C, 1, 1)]));
        var cat = b.Concat(1, a, ffn);
        b.Output("y", b.Emit1("Conv", [cat, tg.WF("w5", Kit.Rand(8 * 2 * C, 67, 0.1f), 8, 2 * C, 1, 1)]));
        var graph = b.Build();

        var x = Kit.Rand(n * H * W * C, 61);
        var z = Kit.Rand(n * C * H * W, 68);
        var p = Kit.P(n);
        (float[] Y, int Adds, int Shortcuts, int CopiedInputs) Run(bool channelsLast)
        {
            using var m = Compile(graph, channelsLast);
            Kit.Set(m, xin, x);
            Kit.Set(m, zin, z);
            m.Run(p);
            var segment = m.Segments.OfType<CpuCompiledSegment>().Single();
            // A concat step copying a single input (the Split view) counts 1, one copying both counts 2.
            int concats = segment.Ops.OfType<ConcatOp>().Sum(o => o.Detail.Split('>')[0].Count(ch => ch == '+') + 1);
            return (Kit.Out(m, "y", p), segment.Ops.OfType<BinaryOp>().Count(),
                segment.Ops.OfType<ChannelsLastDepthwiseOp>().Count(o => o.Name.EndsWith("+Add", StringComparison.Ordinal)), concats);
        }

        var expected = Run(false);
        var actual = Run(true);
        Kit.AssertClose(expected.Y, actual.Y, 1e-4, 1e-4, $"N={n}");
        if (!DiagnosticSwitches.NoFusion && Kit.Device.EnabledFeatures.Contains(DeviceFeatures.ChannelsLast))
        {
            Assert.Equal(0, actual.Adds);
            Assert.Equal(2, actual.Shortcuts);
            Assert.Equal(0, actual.CopiedInputs);
        }
    }

    private static CompiledModel Compile(ComputeGraph g, bool channelsLast)
    {
        var disabled = new HashSet<string> { DeviceFeatures.IntDot };
        if (!channelsLast)
        {
            disabled.Add(DeviceFeatures.ChannelsLast);
        }

        return CompiledModel.Compile(g, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Kit.Device }],
            Compile = new CompileOptions { MaxTokens = 2, ContextLength = 64, DisabledFeatures = disabled },
            DeviceReserveBytes = 0,
        });
    }
}
