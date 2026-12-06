using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// The f16 copy an unsplit <c>gemm_sg</c> store writes of its epilogue's output (<c>MM_EPI_F16</c>, #1757 / #1708) on Metal 4 tensor
/// operations (#1893): an up projection whose K is no multiple of 64 runs the GEMM from 9 rows, while its reader, a down projection with
/// K % 64 == 0, runs the two-tile <c>matvec_mma</c> on the f32 rows for 9-16 rows (#907). The store may leave out its f32 rows
/// (<c>MM_EPI_F16</c> 2) only from 17 rows on: before the fix every row of a 9-16-row step read unwritten f32 values (GLiNER's tiny
/// DeBERTa backbone, hidden 32, FFN 64, failed on the M6 for prompts of 9-16 tokens). Row counts on both sides of the boundaries run on
/// one compiled model and are compared with a float64 reference over the stored (f16) weights.
/// </summary>
public sealed class SmallMatrixHalfCopyTests(ITestOutputHelper output)
{
    private const int Hidden = 32;
    private const int Ffn = 64;

    [Fact]
    public void DownProjectionOnTheFewRowKernelReadsTheEpilogueOutput()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixTensorOps), "The device has no Metal 4 tensor operations on matrix units.");

        var w1 = Half(Rnd.F((long)Ffn * Hidden, 21));
        var b1 = Rnd.F(Ffn, 22);
        var w2 = Half(Rnd.F((long)Hidden * Ffn, 23));
        var b2 = Rnd.F(Hidden, 24);
        const int maxRows = 64;
        var x = Rnd.F((long)maxRows * Hidden, 25);

        var tg = new TG("metal-epilogue-f16-copy");
        var xv = tg.InF("x", TG.T, Hidden);
        var up = tg.B.Unary("Gelu", tg.B.Add(tg.B.MatMul(xv, tg.W("w1", DataType.F16, new Shape(Ffn, Hidden), Bytes(w1))), tg.WF("b1", b1, Ffn)));
        var down = tg.B.Add(tg.B.MatMul(up, tg.W("w2", DataType.F16, new Shape(Hidden, Ffn), Bytes(w2))), tg.WF("b2", b2, Hidden));
        tg.B.Output("y", down);
        var graph = tg.B.Build();
        using var device = provider.OpenDevice(info);
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = maxRows, ContextLength = 256 },
            DeviceReserveBytes = 0,
        });

        // Large steps first (the store's copy-only form), then the few-row kernel's rows and the boundaries around them.
        foreach (int t in new[] { 40, 12, 9, 16, 17, 33, 10, 4 })
        {
            model.SetInput(graph.Inputs[0], MemoryMarshal.AsBytes(x.AsSpan(0, t * Hidden)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = t;
            model.Run(parameters);
            var actual = new float[t * Hidden];
            model.GetOutput<float>("y", actual);

            double worst = 0, scale = 0;
            for (int r = 0; r < t; r++)
            {
                var hidden = new double[Ffn];
                for (int f = 0; f < Ffn; f++)
                {
                    double sum = b1[f];
                    for (int i = 0; i < Hidden; i++)
                    {
                        sum += (double)x[r * Hidden + i] * w1[f * Hidden + i];
                    }

                    hidden[f] = 0.5 * sum * (1 + Erf(sum / Math.Sqrt(2)));
                }

                for (int c = 0; c < Hidden; c++)
                {
                    double sum = b2[c];
                    for (int f = 0; f < Ffn; f++)
                    {
                        sum += hidden[f] * w2[c * Ffn + f];
                    }

                    Assert.False(float.IsNaN(actual[r * Hidden + c]), $"T={t} row {r} column {c} is NaN");
                    worst = Math.Max(worst, Math.Abs(actual[r * Hidden + c] - sum));
                    scale = Math.Max(scale, Math.Abs(sum));
                }
            }

            output.WriteLine($"T={t}: largest error {worst:E2} (largest value {scale:F3})");
            // f16 copies of x and of the GELU output: errors near 1e-3 of the values; the unwritten rows were off by the values themselves.
            Assert.True(worst <= 1e-2 * Math.Max(1, scale), $"T={t}: largest error {worst:E3} against values up to {scale:F3}");
        }
    }

    /// <summary>The values rounded to f16 (as stored).</summary>
    private static float[] Half(float[] values) => [.. values.Select(v => (float)(System.Half)v)];

    /// <summary>f16 bytes of values already rounded to f16.</summary>
    private static byte[] Bytes(float[] values)
    {
        var bytes = new byte[values.Length * 2];
        var halves = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < values.Length; i++)
        {
            halves[i] = BitConverter.HalfToUInt16Bits((System.Half)values[i]);
        }

        return bytes;
    }

    /// <summary>Abramowitz-Stegun 7.1.26 (|error| below 1.5e-7).</summary>
    private static double Erf(double v)
    {
        double s = Math.Sign(v), a = Math.Abs(v);
        double t = 1 / (1 + 0.3275911 * a);
        double y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.Exp(-a * a);
        return s * y;
    }
}
