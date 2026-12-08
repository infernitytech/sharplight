using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// The dual <c>gemm_sg</c> on Metal tensor operations (#1310, M5 / M6): gate / up pairs run as one launch with the elementwise group in
/// its store and the f16 copy the down projection reads. Its results must equal the separate GEMMs' bit for bit (greedy output must not
/// depend on the fusion); the second graph also outputs the gate product, which keeps its pair on the separate launches. Devices without
/// tensor operations run both graphs on the separate launches.
/// </summary>
public sealed class DualSmallMatrixGemmTests
{
    [Theory]
    [InlineData("q4_k", 512, 2048, 1024, "GeluTanh")]
    [InlineData("q4_k", 300, 1001, 1024, "Silu")]
    [InlineData("q6_k", 200, 1024, 2560, "GeluTanh")]
    [InlineData("q8_0", 160, 2048, 1024, "Silu")]
    [InlineData("q8_0", 77, 640, 1056, "GeluTanh")]
    [InlineData("nvfp4", 512, 2048, 1024, "GeluTanh")]   // NVFP4 tiles staged 16 values at a time (SG_W16, #1369)
    [InlineData("nvfp4_gs", 512, 1000, 1024, "Silu")]
    public void DualMatchesSeparateBitwise(string fmt, int t, int n, int k, string activation)
    {
        var dual = Run(fmt, t, n, k, activation, exposeGate: false, down: false);
        var separate = Run(fmt, t, n, k, activation, exposeGate: true, down: false);
        AssertBitwise(dual, separate, t);
    }

    [Theory]
    [InlineData("q4_k", 600, 2048, 1024)]
    [InlineData("q6_k", 300, 2048, 1024)]
    [InlineData("q8_0", 200, 1024, 2048)]
    [InlineData("nvfp4", 600, 2048, 1024)]
    public void DownProjectionOfDualMatchesSeparateBitwise(string fmt, int t, int n, int k)
    {
        var dual = Run(fmt, t, n, k, "GeluTanh", exposeGate: false, down: true);
        var separate = Run(fmt, t, n, k, "GeluTanh", exposeGate: true, down: true);
        AssertBitwise(dual, separate, t);
    }

    /// <summary>
    /// #2318: where the down projection is the only reader, the dual store keeps no f32 rows but the values reaching 2^15
    /// (<c>DUAL_Y16</c> 2). Rows with such values (every third input row scaled up) are row-ranged from the f16 copy and those f32 values:
    /// the down projection's outputs stay within the f16 activations' error of the separate launches', the other rows bit for bit.
    /// </summary>
    [Theory]
    [InlineData("q4_k", 600, 2048, 1024)]
    [InlineData("q8_0", 200, 1024, 2048)]
    public void DownProjectionOfDualKeepsValuesBeyondHalfRange(string fmt, int t, int n, int k)
    {
        var dual = Run(fmt, t, n, k, "GeluTanh", exposeGate: false, down: true, largeEvery: 3);
        var separate = Run(fmt, t, n, k, "GeluTanh", exposeGate: true, down: true, largeEvery: 3);
        double largest = 0;
        for (int row = 0; row < t; row++)
        {
            double scale = 0;
            for (int i = 0; i < k; i++)
            {
                scale = Math.Max(scale, Math.Abs((double)separate[(long)row * k + i]));
            }

            largest = Math.Max(largest, scale);
            for (int i = 0; i < k; i++)
            {
                float a = dual[(long)row * k + i], b = separate[(long)row * k + i];
                Assert.True(float.IsFinite(a) && Math.Abs(a - b) <= 2e-3 * scale, $"T={t}: row {row} element {i} differs ({a:R} vs {b:R}, row scale {scale})");
                if (row % 3 != 0)
                {
                    Assert.True(BitConverter.SingleToInt32Bits(a) == BitConverter.SingleToInt32Bits(b), $"T={t}: row {row} element {i} differs ({a:R} vs {b:R})");
                }
            }
        }

        // The scaled rows' gate·up values pass 2^15 (else the case tests nothing): products of ~1e3 give values of ~1e6, and the down
        // projection's outputs are of that size.
        Assert.True(largest > 1e5, $"largest output {largest}");
    }

    private static float[] Run(string fmt, int t, int n, int k, string activation, bool exposeGate, bool down, int largeEvery = 0)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.05f, n, k));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.05f, n, k));
        var y = tg.B.Mul(activation == "Silu" ? tg.B.Silu(g) : tg.B.Unary(activation, g), u);
        tg.B.Output("y", down ? tg.B.MatMul(y, tg.RandW("wd", DataType.Get(fmt), 0.05f, k, n)) : y);
        if (exposeGate)
        {
            tg.B.Output("g", g);
        }

        using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = t },
            DeviceReserveBytes = 0,
        });
        var data = Rnd.F((long)t * k, 9);
        for (int row = 0; largeEvery > 0 && row < t; row += largeEvery)
        {
            for (int i = 0; i < k; i++)
            {
                data[(long)row * k + i] *= 1000f;
            }
        }

        m.SetInput(x, MemoryMarshal.AsBytes(data.AsSpan()));
        var p = new RunParameters();
        p.Symbols["T"] = t;
        m.Run(p);
        var result = new float[(long)t * (down ? k : n)];
        m.GetOutput<float>("y", result);
        return result;
    }

    private static void AssertBitwise(float[] dual, float[] separate, int t)
    {
        for (int i = 0; i < dual.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(dual[i]) == BitConverter.SingleToInt32Bits(separate[i]),
                $"T={t}: element {i} differs ({dual[i]:R} vs {separate[i]:R})");
        }
    }
}
