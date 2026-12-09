using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// The bf16 residual stream on Metal's tensor operations (#2427, the #1483 option through the residual store of #2318): with
/// <see cref="PerformanceOptions.Bf16ResidualStream"/> true the unsplit <c>gemm_sg</c> residual stores read and write the residual as bf16
/// planes at the row counts every step of which they serve, and the row norms load them so. Three residual sublayers (the first store only
/// writes a plane, the second reads and writes one, the third only reads: its sum is an output), against the f32 stream: steps below the
/// planes' rows are the same bit for bit, the others differ within the bf16 rounding of the stream; without the option nothing changes.
/// </summary>
public sealed class SmallMatrixResidualBf16Tests
{
    private const int Hidden = 512;

    /// <summary>Step sizes: unsplit GEMM tiles on every tensor-operation device (2048, 1536), then split-K, matvec and few-row launches.</summary>
    private static readonly int[] s_steps = [2048, 1, 40, 8, 1536, 12, 65, 17];

    [Theory]
    [InlineData("q4_1_g64", 1024)]
    [InlineData("q8_1_g64", 2048)]
    [InlineData("f16", 2048)]
    [InlineData("bf16", 1024)]
    [InlineData("q4_k", 1024)] // #2701: weights with an int-dot matvec take the store too
    [InlineData("q8_0", 1024)]
    public void StreamRoundsTheResidualOnlyAtUnsplitSteps(string format, int k)
    {
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        Assert.SkipUnless(device.EnabledFeatures.Contains(DeviceFeatures.MatrixTensorOps), "The device has no tensor-operation GEMM.");
        var f32 = Run(device, format, k, null);
        var off = Run(device, format, k, false);
        var bf16 = Run(device, format, k, true);
        for (int s = 0; s < s_steps.Length; s++)
        {
            Assert.True(MemoryMarshal.AsBytes(f32[s].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(off[s].AsSpan())),
                $"{format} step {s} ({s_steps[s]} rows): the default is not the f32 stream");
            bool same = MemoryMarshal.AsBytes(f32[s].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(bf16[s].AsSpan()));
            if (s_steps[s] < 1024)
            {
                Assert.True(same, $"{format} step {s} ({s_steps[s]} rows): a step below the planes' rows changed");
                continue;
            }

            Assert.False(same, $"{format} step {s} ({s_steps[s]} rows): the bf16 stream changed nothing");
            double scale = f32[s].Max(v => Math.Abs((double)v));
            for (int i = 0; i < f32[s].Length; i++)
            {
                Assert.True(float.IsFinite(bf16[s][i]) && Math.Abs(bf16[s][i] - f32[s][i]) <= 0.02 * scale,
                    $"{format} step {s} ({s_steps[s]} rows): [{i}] {bf16[s][i]} vs {f32[s][i]} (largest output {scale})");
            }
        }
    }

    private static List<float[]> Run(IComputeDevice device, string format, int k, bool? stream)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, k);
        var r = tg.InF("r", TG.T, Hidden);
        var type = DataType.Get(format);
        var s1 = b.Add(r, b.MatMul(x, tg.RandW("w1", type, 0.03f, Hidden, k)));
        var n1 = b.RmsNorm(s1, tg.RandW("nw1", DataType.F32, 1f, Hidden), 1e-6f);
        var s2 = b.Add(s1, b.MatMul(n1, tg.RandW("w2", type, 0.03f, Hidden, Hidden)));
        var n2 = b.RmsNorm(s2, tg.RandW("nw2", DataType.F32, 1f, Hidden), 1e-6f);
        var s3 = b.Add(s2, b.MatMul(n2, tg.RandW("w3", type, 0.03f, Hidden, Hidden)));
        b.Output("n3", b.RmsNorm(s3, tg.RandW("nw3", DataType.F32, 1f, Hidden), 1e-6f));
        b.Output("s3", s3);
        int maxTokens = s_steps.Max();
        using var m = CompiledModel.Compile(b.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = maxTokens, Performance = new PerformanceOptions { Bf16ResidualStream = stream } },
            DeviceReserveBytes = 0,
        });
        var results = new List<float[]>();
        for (int s = 0; s < s_steps.Length; s++)
        {
            int t = s_steps[s];
            m.SetInput(x, MemoryMarshal.AsBytes(Rnd.F((long)t * k, 100 * s + 1).AsSpan()));
            m.SetInput(r, MemoryMarshal.AsBytes(Rnd.F((long)t * Hidden, 100 * s + 2).AsSpan()));
            var p = new RunParameters();
            p.Symbols["T"] = t;
            m.Run(p);
            var outputs = new float[2L * t * Hidden];
            m.GetOutput<float>("n3", outputs.AsSpan(0, t * Hidden));
            m.GetOutput<float>("s3", outputs.AsSpan(t * Hidden));
            results.Add(outputs);
        }

        return results;
    }
}
